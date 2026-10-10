import copy
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml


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
from basicsr.archs.sfb import SpatialFrequencyBlock  # noqa: E402
from basicsr.archs.spatial_moe import SpatialMoERouter  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
ALL_MEPA_DEPTHS = (4, 4, 4, 6, 6, 6)


def _small_model(*, spatial_moe_groups="none", all_mepa=True, tail="sfb", upscale=2):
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
        all_mepa=all_mepa,
        all_mepa_group_tail=tail,
        spatial_moe_groups=spatial_moe_groups,
    )


def _load_yaml(relative_path):
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.mark.parametrize("height,width", [(16, 16), (15, 17), (5, 7)])
def test_router_logits_and_weights_preserve_spatial_shape(height, width):
    torch.manual_seed(10)
    router = SpatialMoERouter(dim=16)
    input_tensor = torch.randn(2, 16, height, width)

    logits = router(input_tensor)
    weights = logits.softmax(dim=1)

    assert logits.shape == (2, 3, height, width)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    torch.testing.assert_close(
        weights.sum(dim=1),
        torch.ones(2, height, width),
        rtol=1e-6,
        atol=1e-6,
    )


def test_spatial_router_and_alpha_receive_finite_gradients():
    torch.manual_seed(10)
    block = MultiScaleMoEBlock(dim=16, spatial_moe=True)
    assert block.spatial_alpha.detach().item() == 0.0
    with torch.no_grad():
        block.spatial_alpha.fill_(0.1)

    input_tensor = torch.randn(2, 16, 9, 11, requires_grad=True)
    output = block(input_tensor)
    output.square().mean().backward()

    assert input_tensor.grad is not None
    assert torch.isfinite(input_tensor.grad).all()
    assert block.spatial_alpha.grad is not None
    assert torch.isfinite(block.spatial_alpha.grad).all()
    gradients = [parameter.grad for parameter in block.spatial_router.parameters()]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for AMP verification")
def test_spatial_moe_cuda_amp_has_finite_output_and_gradients():
    torch.manual_seed(10)
    block = MultiScaleMoEBlock(dim=16, spatial_moe=True).cuda().train()
    with torch.no_grad():
        block.spatial_alpha.fill_(0.1)
    input_tensor = torch.randn(1, 16, 16, 16, device="cuda", requires_grad=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = block(input_tensor)
        loss = output.float().square().mean()
    loss.backward()

    assert torch.isfinite(output).all()
    assert input_tensor.grad is not None
    assert torch.isfinite(input_tensor.grad).all()
    assert block.spatial_alpha.grad is not None
    assert torch.isfinite(block.spatial_alpha.grad).all()
    gradients = [parameter.grad for parameter in block.spatial_router.parameters()]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_zero_alpha_exactly_matches_global_gate_and_output():
    torch.manual_seed(10)
    global_block = MultiScaleMoEBlock(dim=16, spatial_moe=False).eval()
    spatial_block = MultiScaleMoEBlock(dim=16, spatial_moe=True).eval()
    incompatible = spatial_block.load_state_dict(global_block.state_dict(), strict=False)

    assert incompatible.unexpected_keys == []
    assert set(incompatible.missing_keys) == {
        "spatial_alpha",
        "spatial_router.projection.0.weight",
        "spatial_router.projection.0.bias",
        "spatial_router.native_branch.0.weight",
        "spatial_router.native_branch.0.bias",
        "spatial_router.half_branch.0.weight",
        "spatial_router.half_branch.0.bias",
        "spatial_router.quarter_branch.0.weight",
        "spatial_router.quarter_branch.0.bias",
        "spatial_router.eighth_branch.0.weight",
        "spatial_router.eighth_branch.0.bias",
        "spatial_router.fusion.weight",
        "spatial_router.fusion.bias",
    }
    assert spatial_block.spatial_alpha.detach().item() == 0.0

    input_tensor = torch.randn(2, 16, 9, 11)
    with torch.no_grad():
        global_weights = global_block.routing_weights(input_tensor)
        spatial_weights = spatial_block.routing_weights(input_tensor)
        global_output = global_block(input_tensor)
        spatial_output = spatial_block(input_tensor)

    torch.testing.assert_close(
        spatial_weights,
        global_weights.expand_as(spatial_weights),
        rtol=1e-6,
        atol=1e-7,
    )
    torch.testing.assert_close(spatial_output, global_output, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("mode", "expected_total", "expected_by_group"),
    [
        ("none", 0, [0, 0, 0, 0, 0, 0]),
        ("last3", 18, [0, 0, 0, 6, 6, 6]),
        ("all", 30, [4, 4, 4, 6, 6, 6]),
    ],
)
def test_spatial_moe_scope_matches_group_selection(mode, expected_total, expected_by_group):
    model = _small_model(spatial_moe_groups=mode)

    assert sum(isinstance(module, SpatialMoERouter) for module in model.modules()) == expected_total
    assert [
        sum(isinstance(module, SpatialMoERouter) for module in group.modules())
        for group in model.groups
    ] == expected_by_group


def test_formal_combined_model_preserves_sfb_and_all_mepa_structure():
    model = _small_model(spatial_moe_groups="last3")

    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 30
    assert sum(isinstance(module, SpatialMoERouter) for module in model.modules()) == 18
    assert sum(isinstance(module, SpatialFrequencyBlock) for module in model.modules()) == 6
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 0


@pytest.mark.parametrize("mode", ["last", "late3", "spatial", ""])
def test_unknown_spatial_moe_mode_is_rejected(mode):
    with pytest.raises(ValueError, match="spatial_moe_groups"):
        _small_model(spatial_moe_groups=mode)


def test_spatial_moe_requires_all_mepa():
    with pytest.raises(ValueError, match="all_mepa"):
        _small_model(spatial_moe_groups="last3", all_mepa=False, tail="conv")


def test_default_and_explicit_none_are_state_dict_compatible():
    torch.manual_seed(10)
    implicit = _small_model()
    torch.manual_seed(10)
    explicit = _small_model(spatial_moe_groups="none")

    assert list(implicit.state_dict()) == list(explicit.state_dict())
    for key, value in implicit.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key])


def test_last3_router_parameter_increment_stays_below_budget():
    router = SpatialMoERouter(dim=180)
    parameters = 18 * sum(parameter.numel() for parameter in router.parameters()) + 18

    assert parameters < 120_000


def test_combined_model_x4_forward_shape_and_finite_output():
    torch.manual_seed(10)
    model = _small_model(spatial_moe_groups="last3", upscale=4).eval()
    input_tensor = torch.randn(1, 3, 16, 16)

    with torch.no_grad():
        output = model(input_tensor)

    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()


def test_combined_training_config_differs_from_sfb_only_by_experiment_fields():
    sfb = _load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml")
    combined = _load_yaml("options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml")

    assert combined["name"] == "Train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4_n1b6"
    assert combined["network_g"]["all_mepa_group_tail"] == "sfb"
    assert combined["network_g"]["spatial_moe_groups"] == "last3"
    assert combined["train"]["total_iter"] == 420000
    assert combined["train"]["pixel_opt"] == {
        "type": "L1Loss",
        "loss_weight": 1.0,
        "reduction": "mean",
    }
    assert "perceptual_opt" not in combined["train"]

    normalized = copy.deepcopy(combined)
    normalized["name"] = sfb["name"]
    normalized["network_g"].pop("spatial_moe_groups")
    assert normalized == sfb


def test_combined_test_config_differs_from_sfb_only_by_experiment_fields():
    sfb = _load_yaml("options/test/test_EFMSRv2_SFB_AID_x4.yml")
    combined = _load_yaml("options/test/test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml")

    assert combined["name"] == "Test_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4"
    assert combined["network_g"]["all_mepa_group_tail"] == "sfb"
    assert combined["network_g"]["spatial_moe_groups"] == "last3"
    assert combined["path"]["pretrain_network_g"] == (
        "experiments/pretrained_models/EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.pth"
    )

    normalized = copy.deepcopy(combined)
    normalized["name"] = sfb["name"]
    normalized["network_g"].pop("spatial_moe_groups")
    normalized["path"]["pretrain_network_g"] = sfb["path"]["pretrain_network_g"]
    assert normalized == sfb
