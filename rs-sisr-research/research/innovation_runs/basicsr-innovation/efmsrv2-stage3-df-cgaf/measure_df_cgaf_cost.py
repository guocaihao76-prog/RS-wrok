#!/usr/bin/env python3
"""Reproduce EFMSRv2 and proposed DF-CGAF parameter/MAC estimates."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path


def install_optional_import_stubs() -> None:
    fvcore = types.ModuleType("fvcore")
    fvcore_nn = types.ModuleType("fvcore.nn")
    fvcore_nn.parameter_count_table = lambda *args, **kwargs: ""
    fvcore.nn = fvcore_nn
    sys.modules.setdefault("fvcore", fvcore)
    sys.modules.setdefault("fvcore.nn", fvcore_nn)

    thop = types.ModuleType("thop")
    thop.profile = lambda *args, **kwargs: (0, 0)
    thop.clever_format = lambda values, *args, **kwargs: values
    sys.modules.setdefault("thop", thop)
    sys.modules.setdefault("smm_cuda", types.ModuleType("smm_cuda"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[48, 64, 120])
    args = parser.parse_args()

    project = args.project.resolve()
    sys.path.insert(0, str(project))
    install_optional_import_stubs()

    from basicsr.archs.efmsr_arch import EFMSR

    model = EFMSR(
        upscale=4,
        img_size=64,
        img_range=1.0,
        in_chans=3,
        embed_dim=180,
        depths=(4, 4, 4, 6, 6, 6),
        all_mepa=True,
        all_mepa_group_tail="sfb",
        spatial_moe_groups="last3",
        resi_connection="1conv",
        upsampler="pixel_shuffle",
        window_size=16,
        num_heads=(6, 6, 6, 6, 6, 6),
        num_topk=(1024, 1024, 256, 256, 128, 128, 64, 64, 64, 32, 32, 32, 16, 16, 16),
        mlp_ratio=2.0,
        conv_ffn_kernel_size=7,
        compress_ratio=12,
        squeeze_factor=30,
    )

    channels = 180
    hidden = channels // 8
    gate_groups = 6
    components = {
        "reduce_1x1": channels * hidden + hidden,
        "descriptor_layernorm": 2 * (5 * hidden),
        "mlp_110_to_22": (5 * hidden) * hidden + hidden,
        "mlp_22_to_6": hidden * gate_groups + gate_groups,
        "out_1x1": channels * channels + channels,
        "gamma": 1,
    }
    one_aggregator = sum(components.values())
    two_aggregators = 2 * one_aggregator
    uniform_two = 2 * (components["out_1x1"] + components["gamma"])
    late_concat_with_dwt = (
        components["reduce_1x1"]
        + components["descriptor_layernorm"]
        + components["mlp_110_to_22"]
        + components["mlp_22_to_6"]
        + (3 * channels) * channels
        + channels
        + components["gamma"]
    )
    base_params = sum(parameter.numel() for parameter in model.parameters())

    dominant_macs = {}
    for size in args.sizes:
        one_weighted = size * size * (channels * hidden + channels * channels)
        dominant_macs[str(size)] = {
            "one_weighted_aggregator": one_weighted,
            "two_weighted_aggregators": 2 * one_weighted,
            "one_concat_540_to_180": size * size * (3 * channels * channels),
        }

    variants = {
        "late_weighted_one_aggregator": one_aggregator,
        "df_cgaf_two_aggregators": two_aggregators,
        "uniform_two_aggregators": uniform_two,
        "late_concat_with_dwt_gate": late_concat_with_dwt,
    }
    report = {
        "base_params": base_params,
        "component_params_per_df_cgaf": components,
        "variants": {
            name: {
                "added_params": added,
                "total_params": base_params + added,
                "relative_percent": 100.0 * added / base_params,
            }
            for name, added in variants.items()
        },
        "dominant_macs_by_lr_square_size": dominant_macs,
        "mac_note": "Counts the C->C/8 reduction and output projection only; fixed Haar, energy statistics, routing MLP, weighting, and elementwise operations are additional but much smaller.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
