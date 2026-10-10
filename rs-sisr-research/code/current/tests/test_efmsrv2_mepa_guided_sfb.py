import copy
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn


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

from basicsr.archs.efmsr_arch import (  # noqa: E402
    EFMSR,
    FourierDynamicWindowAttention,
    MoEPreAttention,
    MultiScaleMoEBlock,
)
from basicsr.archs.sfb import (  # noqa: E402
    MEPAGuidanceController,
    MEPAGuidedSpatialFrequencyBlock,
    SpatialFrequencyBlock,
    aggregate_mepa_guidance,
)


ALL_MEPA_DEPTHS = (4, 4, 4, 6, 6, 6)
ROOT = Path(__file__).resolve().parents[1]
MG_SFB_CONFIG_CASES = (
    (
        "MGSFB",
        "Train_EFMSRv2_MGSFB_AID_x4_n1b6",
        "Test_EFMSRv2_MGSFB_AID_x4",
        "EFMSRv2_MGSFB_AID_x4.pth",
        "full",
        False,
    ),
    (
        "MGSFB_Detach",
        "Train_EFMSRv2_MGSFB_Detach_AID_x4_n1b6",
        "Test_EFMSRv2_MGSFB_Detach_AID_x4",
        "EFMSRv2_MGSFB_Detach_AID_x4.pth",
        "full",
        True,
    ),
    (
        "MGSFB_GateOnly",
        "Train_EFMSRv2_MGSFB_GateOnly_AID_x4_n1b6",
        "Test_EFMSRv2_MGSFB_GateOnly_AID_x4",
        "EFMSRv2_MGSFB_GateOnly_AID_x4.pth",
        "gate",
        False,
    ),
    (
        "MGSFB_ContributionOnly",
        "Train_EFMSRv2_MGSFB_ContributionOnly_AID_x4_n1b6",
        "Test_EFMSRv2_MGSFB_ContributionOnly_AID_x4",
        "EFMSRv2_MGSFB_ContributionOnly_AID_x4.pth",
        "contribution",
        False,
    ),
)


def _load_yaml(relative_path):
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _normalize_mg_sfb_config(candidate, baseline, *, normalize_checkpoint=False):
    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    network = normalized["network_g"]
    network["all_mepa_group_tail"] = baseline["network_g"]["all_mepa_group_tail"]
    del network["mepa_sfb_num_channel_groups"]
    del network["mepa_sfb_guidance_mode"]
    del network["mepa_sfb_detach_guidance"]
    if normalize_checkpoint:
        normalized["path"]["pretrain_network_g"] = baseline["path"][
            "pretrain_network_g"
        ]
    return normalized


def _assert_mg_sfb_ablation(network, expected_mode, expected_detach):
    assert network["all_mepa_group_tail"] == "mepa_guided_sfb"
    assert network["mepa_sfb_num_channel_groups"] == 6
    assert network["mepa_sfb_guidance_mode"] == expected_mode
    assert network["mepa_sfb_detach_guidance"] is expected_detach


def _small_model(
    *, tail="conv", all_mepa=True, upscale=2, resi_connection="1conv", **kwargs
):
    return EFMSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=ALL_MEPA_DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3, 3, 3, 3, 3, 3),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        resi_connection=resi_connection,
        all_mepa=all_mepa,
        all_mepa_group_tail=tail,
        **kwargs,
    )


def test_moe_guidance_preserves_output_and_normalizes_statistics():
    torch.manual_seed(10)
    module = MultiScaleMoEBlock(dim=12, reduction=3)
    x = torch.randn(2, 12, 9, 11, requires_grad=True)
    plain = module(x)
    guided, stats = module(x, return_guidance=True)
    assert torch.allclose(guided, plain, atol=0, rtol=0)
    assert stats.shape == (2, 6)
    assert torch.isfinite(stats).all()
    assert torch.allclose(stats[:, :3].sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(stats[:, 3:].sum(1), torch.ones(2), atol=1e-5)
    guided.mean().backward()
    assert module.gate[1].weight.grad is not None
    assert module.exp1[0].weight.grad is not None


def test_moe_guidance_does_not_recompute_experts():
    module = MultiScaleMoEBlock(dim=12, reduction=3)
    counts = [0, 0, 0]
    handles = []
    for index, expert in enumerate((module.exp1, module.exp2, module.exp3)):
        handles.append(
            expert.register_forward_hook(
                lambda _m, _i, _o, index=index: counts.__setitem__(
                    index, counts[index] + 1
                )
            )
        )
    module(torch.randn(1, 12, 8, 8), return_guidance=True)
    for handle in handles:
        handle.remove()
    assert counts == [1, 1, 1]


def test_group_guidance_aggregation_has_fixed_shape_for_both_depths():
    for depth in (4, 6):
        stats = torch.randn(2, depth, 6)
        descriptor = aggregate_mepa_guidance(stats)
        assert descriptor.shape == (2, 12)
        assert torch.isfinite(descriptor).all()


@pytest.mark.parametrize("shape", [(2, 12, 16, 16), (1, 12, 15, 17)])
def test_mg_sfb_preserves_shape_and_starts_as_sfb(shape):
    torch.manual_seed(10)
    baseline = SpatialFrequencyBlock(shape[1]).eval()
    candidate = MEPAGuidedSpatialFrequencyBlock(
        shape[1], num_channel_groups=3, reduction=3
    ).eval()
    candidate.load_state_dict(baseline.state_dict(), strict=False)
    x = torch.randn(*shape)
    residual = torch.randn_like(x)
    descriptor = torch.randn(shape[0], 12)
    assert torch.equal(candidate(x, residual, descriptor), baseline(x))


def test_mg_sfb_rejects_invalid_channel_groups_and_mode():
    with pytest.raises(ValueError, match="num_channel_groups"):
        MEPAGuidedSpatialFrequencyBlock(12, num_channel_groups=5)
    with pytest.raises(ValueError, match="guidance_mode"):
        MEPAGuidedSpatialFrequencyBlock(12, guidance_mode="spatial")


def _fresh_pfa_list():
    return [[None, None], [None, None]]


def test_mepa_telemetry_is_opt_in_at_both_public_boundaries():
    torch.manual_seed(10)
    model = _small_model().eval()
    block = model.groups[0].blocks[0]
    x_size = (16, 16)
    x = torch.randn(1, x_size[0] * x_size[1], model.embed_dim)
    params = {
        "attn_mask": model.calculate_mask(x_size),
        "rpi_sa": model.relative_position_index_SA,
    }

    with torch.no_grad():
        mepa_plain = block.mepa_block(x, _fresh_pfa_list(), x_size, params)
        mepa_guided = block.mepa_block(
            x,
            _fresh_pfa_list(),
            x_size,
            params,
            return_moe_guidance=True,
        )
        wrapper_plain = block(x, x_size, params, _fresh_pfa_list())
        wrapper_guided = block(
            x,
            x_size,
            params,
            _fresh_pfa_list(),
            return_moe_guidance=True,
        )

    assert len(mepa_plain) == 2
    assert len(wrapper_plain) == 2
    assert len(mepa_guided) == 3
    assert len(wrapper_guided) == 3
    assert mepa_guided[2].shape == (1, 6)
    assert wrapper_guided[2].shape == (1, 6)


@pytest.mark.parametrize("tail", ["conv", "sfb"])
def test_non_mg_sfb_groups_never_request_moe_telemetry(monkeypatch, tail):
    calls = []
    original_forward = MultiScaleMoEBlock.forward

    def tracking_forward(self, x, return_guidance=False):
        calls.append(return_guidance)
        return original_forward(self, x, return_guidance=return_guidance)

    monkeypatch.setattr(MultiScaleMoEBlock, "forward", tracking_forward)
    model = _small_model(tail=tail).eval()
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))

    assert calls == [False] * sum(ALL_MEPA_DEPTHS)


def test_mg_sfb_tail_has_expected_module_counts_and_x4_shape():
    model = _small_model(tail="mepa_guided_sfb", upscale=4).eval()
    assert (
        sum(
            isinstance(module, MEPAGuidedSpatialFrequencyBlock)
            for module in model.modules()
        )
        == 6
    )
    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 30
    assert (
        sum(
            isinstance(module, FourierDynamicWindowAttention)
            for module in model.modules()
        )
        == 0
    )
    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))
    assert output.shape == (1, 3, 64, 64)


def _guidance_only_gate_gradient(detach_guidance):
    moe = MultiScaleMoEBlock(dim=12, reduction=3)
    _, stats = moe(torch.randn(1, 12, 8, 8), return_guidance=True)
    descriptor = aggregate_mepa_guidance(torch.stack((stats, stats), dim=1))
    controller = MEPAGuidanceController(
        dim=12,
        num_channel_groups=3,
        reduction=3,
        guidance_mode="full",
        detach_guidance=detach_guidance,
    )
    nn.init.constant_(controller.output.weight, 0.1)
    spatial_gain, spectral_gain = controller(
        torch.randn(1, 12, 8, 8), descriptor
    )
    loss = spatial_gain.mean() + spectral_gain.mean()
    return torch.autograd.grad(loss, moe.gate[1].weight, allow_unused=True)[0]


def test_detach_switch_removes_only_guidance_controller_gradient():
    attached = _guidance_only_gate_gradient(False)
    detached = _guidance_only_gate_gradient(True)
    assert attached is not None and attached.abs().sum() > 0
    assert detached is None or torch.equal(detached, torch.zeros_like(detached))


def test_mg_sfb_arguments_reach_all_six_group_controllers():
    model = _small_model(
        tail="mepa_guided_sfb",
        mepa_sfb_num_channel_groups=3,
        mepa_sfb_guidance_mode="gate",
        mepa_sfb_detach_guidance=True,
    )

    controllers = [group.conv.guidance for group in model.groups]
    assert len(controllers) == 6
    assert all(controller.num_channel_groups == 3 for controller in controllers)
    assert all(controller.guidance_mode == "gate" for controller in controllers)
    assert all(controller.detach_guidance for controller in controllers)
    assert all(torch.count_nonzero(controller.output.weight) == 0 for controller in controllers)
    assert all(torch.count_nonzero(controller.output.bias) == 0 for controller in controllers)


def test_formal_mg_sfb_config_keeps_controller_outputs_zero_initialized():
    network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")["network_g"]
    )
    assert network.pop("type") == "EFMSR"
    model = EFMSR(**network)

    controllers = [
        module for module in model.modules() if isinstance(module, MEPAGuidanceController)
    ]
    assert len(controllers) == 6
    assert all(torch.count_nonzero(controller.output.weight) == 0 for controller in controllers)
    assert all(torch.count_nonzero(controller.output.bias) == 0 for controller in controllers)


def test_sfb_checkpoint_loads_into_mg_sfb_with_only_guidance_missing():
    source = _small_model(tail="sfb")
    candidate = _small_model(tail="mepa_guided_sfb")

    incompatible = candidate.load_state_dict(source.state_dict(), strict=False)

    assert incompatible.missing_keys
    assert all(".guidance." in key for key in incompatible.missing_keys)
    assert incompatible.unexpected_keys == []


def test_mg_sfb_tail_requires_all_mepa_and_one_conv_residual_mode():
    with pytest.raises(ValueError, match="all_mepa"):
        _small_model(tail="mepa_guided_sfb", all_mepa=False)
    with pytest.raises(ValueError, match="resi_connection"):
        _small_model(tail="mepa_guided_sfb", resi_connection="3conv")


@pytest.mark.parametrize(
    ("config_stem", "expected_name", "_test_name", "_checkpoint", "mode", "detach"),
    MG_SFB_CONFIG_CASES,
)
def test_mg_sfb_aid_training_config_protocol_and_parity(
    config_stem, expected_name, _test_name, _checkpoint, mode, detach
):
    baseline = _load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml")
    candidate = _load_yaml(f"options/train/train_EFMSRv2_{config_stem}_AID_x4.yml")
    train_dataset = candidate["datasets"]["train"]
    network = candidate["network_g"]

    assert candidate["name"] == expected_name
    assert candidate["scale"] == 4
    assert candidate["manual_seed"] == 10
    assert train_dataset["name"] == "AID"
    assert train_dataset["dataroot_gt"] == (
        "/mnt/sdb/train_val_data_20250212_final/AID/train/HR"
    )
    assert train_dataset["dataroot_lq"] == (
        "/mnt/sdb/train_val_data_20250212_final/AID/train/LR"
    )
    assert train_dataset["gt_size"] == 192
    assert train_dataset["batch_size_per_gpu"] == 6
    assert network["depths"] == list(ALL_MEPA_DEPTHS)
    _assert_mg_sfb_ablation(network, mode, detach)
    assert candidate["train"]["total_iter"] == 420000
    assert candidate["train"]["scheduler"]["milestones"] == [
        250000,
        320000,
        380000,
        400000,
    ]
    assert candidate["train"]["pixel_opt"] == {
        "type": "L1Loss",
        "loss_weight": 1.0,
        "reduction": "mean",
    }
    assert "perceptual_opt" not in candidate["train"]
    assert candidate["train"]["ema_decay"] == 0.999
    assert _normalize_mg_sfb_config(candidate, baseline) == baseline


@pytest.mark.parametrize(
    ("config_stem", "_train_name", "expected_name", "checkpoint", "mode", "detach"),
    MG_SFB_CONFIG_CASES,
)
def test_mg_sfb_aid_test_config_protocol_and_parity(
    config_stem, _train_name, expected_name, checkpoint, mode, detach
):
    baseline = _load_yaml("options/test/test_EFMSRv2_SFB_AID_x4.yml")
    candidate = _load_yaml(f"options/test/test_EFMSRv2_{config_stem}_AID_x4.yml")
    dataset = candidate["datasets"]["test"]
    network = candidate["network_g"]

    assert candidate["name"] == expected_name
    assert candidate["scale"] == 4
    assert candidate["manual_seed"] == 10
    assert dataset["name"] == "AID"
    assert dataset["dataroot_gt"] == (
        "/mnt/sdb/train_val_data_20250212_final/AID/val/HR"
    )
    assert dataset["dataroot_lq"] == (
        "/mnt/sdb/train_val_data_20250212_final/AID/val/LR"
    )
    assert network["depths"] == list(ALL_MEPA_DEPTHS)
    _assert_mg_sfb_ablation(network, mode, detach)
    assert candidate["path"]["pretrain_network_g"] == (
        f"experiments/pretrained_models/{checkpoint}"
    )
    for metric_name in ("psnr", "ssim"):
        metric = candidate["val"]["metrics"][metric_name]
        assert metric["crop_border"] == 4
        assert metric["test_y_channel"] is True
    assert (
        _normalize_mg_sfb_config(candidate, baseline, normalize_checkpoint=True)
        == baseline
    )
