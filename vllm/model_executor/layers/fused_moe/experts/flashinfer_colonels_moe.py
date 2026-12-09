# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    fi_moe_largest_bucket,
    remap_topk_to_local,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    swap_w13_to_w31,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_colonels_moe
from vllm.utils.func_utils import supports_kw

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts


def _activation(activation: MoEActivation):
    from flashinfer.fused_moe import ReLU2, SwiGLU

    if activation == MoEActivation.RELU2_NO_MUL:
        return ReLU2()
    assert activation == MoEActivation.SILU
    return SwiGLU()


def prepare_colonels_weights(
    activation: MoEActivation,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
):
    from flashinfer.fused_moe import ColonelsBf16Config, ColonelsFp8BlockConfig

    backend = ColonelsBf16Config if w13_scale is None else ColonelsFp8BlockConfig
    options: dict[str, bool | torch.Tensor | None] = {}
    if supports_kw(backend.prepare_weights, "gate_first", allow_var_kwargs=False):
        options["gate_first"] = True
    elif activation.is_gated:
        # Older FlashInfer versions only accept [up, gate].
        w13 = swap_w13_to_w31(w13)
        if w13_scale is not None:
            w13_scale = swap_w13_to_w31(w13_scale)
    if w13_scale is not None:
        options.update(w1_scale=w13_scale, w2_scale=w2_scale)
    e, h, i = w2.shape
    return backend.prepare_weights(
        w13,
        w2,
        num_local_experts=e,
        hidden_size=h,
        intermediate_size=i,
        activation=_activation(activation),
        **options,
    )


class FlashInferColonelsExperts(mk.FusedMoEExpertsModular):
    """Pre-routed, finalized BF16 and block-FP8 experts using FlashInfer MoELayer."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        from flashinfer.fused_moe import (
            BackendOptions,
            ColonelsBf16Config,
            ColonelsFp8BlockConfig,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            MoELayer,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
        )

        super().__init__(moe_config, quant_config)
        fp8 = self.quant_dtype is not None
        backend = ColonelsFp8BlockConfig() if fp8 else ColonelsBf16Config()
        self.backend_key = "colonels_fp8_block" if fp8 else "colonels_bf16"
        self.blocked_weights = current_platform.is_device_capability(103)
        self.layer = MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    moe_config.num_experts, moe_config.experts_per_token
                ),
                quant=QuantConfig(QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8)
                if fp8
                else QuantConfig(),
                experts=ExpertConfig(
                    intermediate_size=moe_config.intermediate_size_per_partition,
                    local_num_experts=moe_config.num_local_experts,
                ),
                activation=_activation(moe_config.activation),
                backend=BackendOptions(candidates=(backend,)),
                execution=ExecutionConfig(
                    tune_max_num_tokens=fi_moe_largest_bucket(moe_config)
                ),
            ),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Keep the tuned FlashInfer runner across FP8 weight reloads.
        previous = getattr(layer, "_colonels_layer", None)
        if (
            previous is not None
            and previous.config == self.layer.config
            and previous.device == self.layer.device
        ):
            self.layer = previous
        else:
            layer._colonels_layer = self.layer

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        view = prepare_colonels_weights(
            layer.moe_config.activation, w13, w2, w13_scale, w2_scale
        )
        return view["w1"], view["w2"], view["w1_scale"], view["w2_scale"]

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda() and (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability(103)
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.RELU2_NO_MUL)

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) in (
            (None, None),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_passthrough_all2all and (
            not moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.use_ag_rs_all2all_kernels
        )

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return False, reason
        if not has_flashinfer_colonels_moe():
            return (
                False,
                "the installed FlashInfer build lacks the Colonels MoE backend",
            )
        if moe_config.in_dtype != torch.bfloat16 or moe_config.has_bias:
            return False, "the kernel requires BF16 inputs and bias-free experts"
        if (
            moe_config.swiglu_limit is not None
            or moe_config.swiglu_alpha not in (None, 1.0)
            or moe_config.swiglu_beta not in (None, 0.0)
        ):
            return False, "the kernel requires default SwiGLU parameters"
        if not 1 <= moe_config.experts_per_token <= min(32, moe_config.num_experts):
            return False, "top_k must be at most 32 and fit the routed expert count"
        if not 1 <= moe_config.num_local_experts <= min(2048, moe_config.num_experts):
            return False, "the local routed expert count must be between 1 and 2048"
        fp8 = weight_key is not None
        if fp8 and not (
            current_platform.is_device_capability(90) and moe_config.is_act_and_mul
        ):
            return False, "block-FP8 requires SM90 and SwiGLU"

        from flashinfer.fused_moe import get_colonels_tactics

        capability = current_platform.get_device_capability()
        assert capability is not None
        # GEMV-only geometries cannot serve prefill batches.
        if not any(
            t.variant != "bf16_gemv"
            and t.supports_shape(
                moe_config.hidden_dim,
                moe_config.intermediate_size_per_partition,
                moe_config.is_act_and_mul,
            )
            for t in get_colonels_tactics(capability.to_int(), fp8=fp8)
        ):
            return False, "no Colonels prefill tactic supports these expert dimensions"
        return True, None

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        from flashinfer.fused_moe import MoEActivationPack, MoEWeightPack

        ids = topk_ids.contiguous()
        if expert_map is not None:
            ids = remap_topk_to_local(ids, expert_map, out_dtype=torch.int32)
        scores = (
            torch.ones_like(topk_weights, dtype=torch.float32)
            if apply_router_weight_on_input
            else topk_weights.float()
        )
        inputs = MoEActivationPack(
            hidden_states.contiguous(),
            a1q_scale.T if a1q_scale is not None else None,
            ids.int(),
            scores.contiguous(),
            output=output,
        )
        # Bind the live parameters, including replacements made by weight offload.
        weights = MoEWeightPack()
        weights.prepare_for(
            self.backend_key,
            {
                "w1": w1,
                "w2": w2,
                "w1_scale": self.w1_scale,
                "w2_scale": self.w2_scale,
                "activation": self.layer.config.activation,
                "blocked_weights": self.blocked_weights,
            },
        )
        # Memory profiling can cache a heuristic before the autotuning pass.
        if self.layer.tuner.is_tuning_mode:
            self.layer.reset_winner()
        result = self.layer(inputs, weights)
        if result is not output:
            output.copy_(result)
