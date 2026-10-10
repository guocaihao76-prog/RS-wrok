"""Reproduce EBSFFormer and ablation parameter counts used by the paper.

This script only instantiates models on CPU. It does not run inference and does
not require the SMM CUDA extension. Counts include every trainable and frozen
``nn.Parameter`` exactly once, matching ``sum(p.numel() for p in model.parameters())``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Type

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from basicsr.archs.efmsr_arch import (
    EFMSR,
    HMEPAEGSFBSR,
    MultiScaleMoEBlock,
)
from basicsr.archs.h_mepa import (
    ContentProgressRouter,
    DirectionalDetailExpert,
    LowRankContextExpert,
    MultiScaleStructureExpert,
)
from basicsr.archs.sfb import MEPAGuidanceController


COMMON: Dict[str, Any] = {
    "upscale": 4,
    "img_size": 64,
    "img_range": 1.0,
    "in_chans": 3,
    "embed_dim": 180,
    "depths": (4, 4, 4, 6, 6, 6),
    "resi_connection": "1conv",
    "upsampler": "pixel_shuffle",
    "window_size": 16,
    "num_heads": (6, 6, 6, 6, 6, 6),
    "num_topk": (
        1024, 1024,
        256, 256,
        128, 128,
        64, 64, 64,
        32, 32, 32,
        16, 16, 16,
    ),
    "mlp_ratio": 2.0,
    "conv_ffn_kernel_size": 7,
    "compress_ratio": 12,
    "squeeze_factor": 30,
}

HETERO: Dict[str, Any] = {
    "h_mepa_expert_width": 22,
    "h_mepa_rank": 8,
    "h_mepa_router_hidden": 22,
}

GUIDANCE: Dict[str, Any] = {
    "mepa_sfb_num_channel_groups": 6,
    "mepa_sfb_guidance_mode": "full",
    "mepa_sfb_detach_guidance": False,
}


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def count_modules(model: nn.Module, module_type: Type[nn.Module]) -> int:
    return sum(
        parameter_count(module)
        for module in model.modules()
        if isinstance(module, module_type)
    )


def build_homogeneous_conv() -> EFMSR:
    return EFMSR(
        **COMMON,
        all_mepa=True,
        all_mepa_group_tail="conv",
        mepa_variant="legacy",
    )


def build_heterogeneous(group_tail: str, router_type: str) -> EFMSR:
    return EFMSR(
        **COMMON,
        **HETERO,
        all_mepa=True,
        all_mepa_group_tail=group_tail,
        mepa_variant="heterogeneous",
        h_mepa_router_type=router_type,
    )


def build_complete(router_type: str) -> HMEPAEGSFBSR:
    return HMEPAEGSFBSR(
        **COMMON,
        **HETERO,
        **GUIDANCE,
        h_mepa_router_type=router_type,
    )


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_state_dict(checkpoint: Any) -> tuple[str, Dict[str, torch.Tensor]]:
    if not isinstance(checkpoint, dict):
        return "root", checkpoint
    for key in ("params_ema", "params", "state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            return key, candidate
    return "root", checkpoint


def verify_checkpoint(path: Path, model: nn.Module) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    key, state_dict = select_state_dict(checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=True)
    return {
        "path": str(path.resolve()),
        "sha256": checkpoint_sha256(path),
        "parameter_key": key,
        "strict_load": not incompatible.missing_keys and not incompatible.unexpected_keys,
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional complete content-progress checkpoint to load strictly.",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    homogeneous = build_homogeneous_conv()
    heterogeneous_conv = build_heterogeneous("conv", "content_progress")
    heterogeneous_sfb = build_heterogeneous("sfb", "content_progress")
    complete = build_complete("content_progress")
    content_gap = build_complete("legacy_gap")

    homogeneous_mixer_parameters = count_modules(homogeneous, MultiScaleMoEBlock)
    homogeneous_gate_parameters = sum(
        parameter_count(module.gate)
        for module in homogeneous.modules()
        if isinstance(module, MultiScaleMoEBlock)
    )
    stripped_backbone = parameter_count(homogeneous) - homogeneous_mixer_parameters

    dde_parameters = count_modules(complete, DirectionalDetailExpert)
    lrce_parameters = count_modules(complete, LowRankContextExpert)
    msse_parameters = count_modules(complete, MultiScaleStructureExpert)
    cpr_parameters = count_modules(complete, ContentProgressRouter)
    homogeneous_with_cpr = (
        parameter_count(homogeneous)
        - homogeneous_gate_parameters
        + cpr_parameters
    )

    controllers = [
        module
        for module in complete.modules()
        if isinstance(module, MEPAGuidanceController)
    ]
    residual_projection = sum(parameter_count(x.residual_projection) for x in controllers)
    expert_projection = sum(parameter_count(x.expert_projection) for x in controllers)
    controller_output = sum(parameter_count(x.output) for x in controllers)

    full = parameter_count(complete)
    static_sfb = parameter_count(heterogeneous_sfb)

    # A same-family content-only CPR retains content LayerNorm/projection and the
    # three-logit head, but physically removes the progress norm/projection.
    per_router = next(
        module for module in complete.modules()
        if isinstance(module, ContentProgressRouter)
    )
    progress_path_per_router = (
        parameter_count(per_router.progress_norm)
        + parameter_count(per_router.progress_projection)
    )
    router_count = sum(
        1 for module in complete.modules()
        if isinstance(module, ContentProgressRouter)
    )
    same_family_content_only = full - progress_path_per_router * router_count

    result: Dict[str, Any] = {
        "counting_rule": "sum(p.numel() for p in model.parameters())",
        "architecture": {
            "embed_dim": COMMON["embed_dim"],
            "depths": list(COMMON["depths"]),
            "number_of_pre_attention_units": sum(COMMON["depths"]),
            "number_of_groups": len(COMMON["depths"]),
            "router_hidden": HETERO["h_mepa_router_hidden"],
            "expert_width": HETERO["h_mepa_expert_width"],
            "expert_rank": HETERO["h_mepa_rank"],
        },
        "paper_main_model": {
            "content_progress_router": full,
            "content_progress_router_million": full / 1e6,
            "legacy_gap_router": parameter_count(content_gap),
            "legacy_gap_router_million": parameter_count(content_gap) / 1e6,
        },
        "table_3": {
            "A_stripped_PFA_ConvFFN_backbone": stripped_backbone,
            "B_homogeneous_MEPA_conv_tail": parameter_count(homogeneous),
            "C_RDEM_CPR_conv_tail": parameter_count(heterogeneous_conv),
            "D_RDEM_CPR_static_SFB": static_sfb,
            "E_RDEM_CPR_EBG": full,
        },
        "table_3_revised_fair_router": {
            "A_stripped_PFA_ConvFFN_backbone": stripped_backbone,
            "B_homogeneous_experts_CPR_conv_tail": homogeneous_with_cpr,
            "C_RDEM_CPR_conv_tail": parameter_count(heterogeneous_conv),
            "D_RDEM_CPR_static_SFB": static_sfb,
            "E_RDEM_CPR_EBG": full,
        },
        "table_4": {
            "without_DDE_fixed_three_logit_CPR": full - dde_parameters,
            "without_LRCE_fixed_three_logit_CPR": full - lrce_parameters,
            "without_MSSE_fixed_three_logit_CPR": full - msse_parameters,
            "complete_RDEM_CPR_EBG": full,
        },
        "table_5": {
            "gate_only": full,
            "rho_only": full,
            "full_detach": full,
            "full": full,
        },
        "table_6": {
            "static_SFB": static_sfb,
            "GEBD_only_pruned_controller": static_sfb + expert_projection + controller_output,
            "group_residual_only_pruned_controller": static_sfb + residual_projection + controller_output,
            "full_EB_SFCB": full,
        },
        "table_7": {
            "content_only_legacy_GAP_implementation": parameter_count(content_gap),
            "content_only_same_family_linear_CPR_derived": same_family_content_only,
            "content_cumulative_change_CPR": full,
        },
        "component_totals": {
            "all_homogeneous_mixers": homogeneous_mixer_parameters,
            "all_homogeneous_GAP_gates": homogeneous_gate_parameters,
            "all_DDE_branches": dde_parameters,
            "all_LRCE_branches": lrce_parameters,
            "all_MSSE_branches": msse_parameters,
            "all_content_progress_routers": cpr_parameters,
            "all_EBGC_residual_projections": residual_projection,
            "all_EBGC_expert_projections": expert_projection,
            "all_EBGC_outputs": controller_output,
        },
        "definitions": {
            "table_4": (
                "Counts remove the selected expert parameters while retaining the "
                "three-logit CPR. A two-logit router would be a different architecture."
            ),
            "table_6": (
                "Single-source counts assume unused input projections are physically "
                "removed. The current controller class always instantiates both inputs."
            ),
            "table_7": (
                "The repository implements legacy_gap and content_progress. The "
                "same-family content-only linear CPR is derived for diagnosis only."
            ),
        },
    }

    if args.checkpoint:
        result["checkpoint"] = verify_checkpoint(args.checkpoint, complete)

    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    print(serialized)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
