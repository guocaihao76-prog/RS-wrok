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
)
from basicsr.archs.sfb import SpatialFrequencyBlock  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
ALL_MEPA_DEPTHS = (4, 4, 4, 6, 6, 6)


def _small_model(*, tail="conv", all_mepa=True, upscale=2, resi_connection="1conv"):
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
    )


@pytest.mark.parametrize("shape", [(2, 12, 16, 16), (1, 12, 15, 17)])
def test_sfb_preserves_shape_and_finite_gradients(shape):
    torch.manual_seed(10)
    module = SpatialFrequencyBlock(shape[1])
    input_tensor = torch.randn(*shape, requires_grad=True)

    output = module(input_tensor)
    output.square().mean().backward()

    assert output.shape == input_tensor.shape
    assert torch.isfinite(output).all()
    assert input_tensor.grad is not None
    assert torch.isfinite(input_tensor.grad).all()
    gradients = [parameter.grad for parameter in module.parameters()]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for AMP verification")
def test_sfb_cuda_amp_has_finite_output_and_gradients():
    torch.manual_seed(10)
    module = SpatialFrequencyBlock(12).cuda().train()
    input_tensor = torch.randn(1, 12, 16, 32, device="cuda", requires_grad=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = module(input_tensor)
        loss = output.float().square().mean()
    loss.backward()

    assert torch.isfinite(output).all()
    assert input_tensor.grad is not None
    assert torch.isfinite(input_tensor.grad).all()
    gradients = [parameter.grad for parameter in module.parameters()]
    assert gradients and all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_sfb_tail_changes_only_six_all_mepa_group_tails():
    model = _small_model(tail="sfb")

    assert sum(isinstance(module, SpatialFrequencyBlock) for module in model.modules()) == 6
    assert all(isinstance(group.conv, SpatialFrequencyBlock) for group in model.groups)
    assert isinstance(model.conv_after_body, nn.Conv2d)
    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 30
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 0

    blocks = [block for group in model.groups for block in group.blocks]
    assert [block.mepa_block.shift_size for block in blocks] == [0, 8] * 15
    assert [block.mepa_block.layer_id for block in blocks] == [
        layer_id for layer_id in range(15) for _ in range(2)
    ]


def test_default_conv_tail_preserves_state_dict_keys():
    implicit = _small_model()
    explicit = _small_model(tail="conv")

    assert list(implicit.state_dict()) == list(explicit.state_dict())
    assert all(isinstance(group.conv, nn.Conv2d) for group in implicit.groups)
    assert sum(isinstance(module, SpatialFrequencyBlock) for module in implicit.modules()) == 0


@pytest.mark.parametrize("tail", ["frequency", "SFB", ""])
def test_unknown_group_tail_is_rejected(tail):
    with pytest.raises(ValueError, match="all_mepa_group_tail"):
        _small_model(tail=tail)


def test_sfb_tail_requires_all_mepa():
    with pytest.raises(ValueError, match="all_mepa"):
        _small_model(tail="sfb", all_mepa=False)


def test_sfb_tail_requires_one_conv_residual_mode():
    with pytest.raises(ValueError, match="resi_connection"):
        _small_model(tail="sfb", resi_connection="3conv")


def test_sfb_efmsrv2_forward_shape():
    torch.manual_seed(10)
    model = _small_model(tail="sfb", upscale=4).eval()
    input_tensor = torch.randn(1, 3, 16, 16)

    with torch.no_grad():
        output = model(input_tensor)

    assert output.shape == (1, 3, 64, 64)


def _load_yaml(relative_path):
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.mark.parametrize(
    ("relative_path", "expected_name", "expected_tail"),
    [
        ("options/train/train_EFMSRv2_AID_x4.yml", "Train_EFMSRv2_AID_x4_n1b6", "conv"),
        ("options/train/train_EFMSRv2_SFB_AID_x4.yml", "Train_EFMSRv2_SFB_AID_x4_n1b6", "sfb"),
    ],
)
def test_aid_training_protocol(relative_path, expected_name, expected_tail):
    config = _load_yaml(relative_path)
    train_dataset = config["datasets"]["train"]
    val_dataset = config["datasets"]["val"]
    network = config["network_g"]

    assert config["name"] == expected_name
    assert config["scale"] == 4
    assert config["num_gpu"] == 1
    assert config["manual_seed"] == 10
    assert train_dataset["name"] == "AID"
    assert train_dataset["dataroot_gt"] == "/mnt/sdb/train_val_data_20250212_final/AID/train/HR"
    assert train_dataset["dataroot_lq"] == "/mnt/sdb/train_val_data_20250212_final/AID/train/LR"
    assert train_dataset["gt_size"] == 192
    assert train_dataset["num_worker_per_gpu"] == 4
    assert train_dataset["batch_size_per_gpu"] == 6
    assert train_dataset["dataset_enlarge_ratio"] == 1
    assert val_dataset["dataroot_gt"] == "/mnt/sdb/train_val_data_20250212_final/AID/val/HR"
    assert val_dataset["dataroot_lq"] == "/mnt/sdb/train_val_data_20250212_final/AID/val/LR"
    assert network["depths"] == list(ALL_MEPA_DEPTHS)
    assert network["all_mepa"] is True
    assert network["all_mepa_group_tail"] == expected_tail
    assert config["train"]["total_iter"] == 420000
    assert config["train"]["scheduler"]["milestones"] == [250000, 320000, 380000, 400000]
    assert config["train"]["pixel_opt"] == {
        "type": "L1Loss",
        "loss_weight": 1.0,
        "reduction": "mean",
    }
    assert "perceptual_opt" not in config["train"]
    assert config["path"]["pretrain_network_g"] is None
    assert config["path"]["resume_state"] is None


def test_aid_training_configs_differ_only_by_ablation_fields():
    baseline = _load_yaml("options/train/train_EFMSRv2_AID_x4.yml")
    sfb = copy.deepcopy(_load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml"))

    sfb["name"] = baseline["name"]
    sfb["network_g"]["all_mepa_group_tail"] = baseline["network_g"]["all_mepa_group_tail"]

    assert sfb == baseline


@pytest.mark.parametrize(
    ("relative_path", "expected_name", "expected_tail", "expected_checkpoint"),
    [
        (
            "options/test/test_EFMSRv2_AID_x4.yml",
            "Test_EFMSRv2_AID_x4",
            "conv",
            "experiments/pretrained_models/EFMSRv2_AID_x4.pth",
        ),
        (
            "options/test/test_EFMSRv2_SFB_AID_x4.yml",
            "Test_EFMSRv2_SFB_AID_x4",
            "sfb",
            "experiments/pretrained_models/EFMSRv2_SFB_AID_x4.pth",
        ),
    ],
)
def test_aid_test_protocol(relative_path, expected_name, expected_tail, expected_checkpoint):
    config = _load_yaml(relative_path)
    dataset = config["datasets"]["test"]
    network = config["network_g"]

    assert config["name"] == expected_name
    assert config["scale"] == 4
    assert config["manual_seed"] == 10
    assert dataset["name"] == "AID"
    assert dataset["dataroot_gt"] == "/mnt/sdb/train_val_data_20250212_final/AID/val/HR"
    assert dataset["dataroot_lq"] == "/mnt/sdb/train_val_data_20250212_final/AID/val/LR"
    assert network["depths"] == list(ALL_MEPA_DEPTHS)
    assert network["all_mepa"] is True
    assert network["all_mepa_group_tail"] == expected_tail
    assert config["path"]["pretrain_network_g"] == expected_checkpoint
    assert config["val"]["metrics"]["psnr"]["crop_border"] == 4
    assert config["val"]["metrics"]["psnr"]["test_y_channel"] is True
    assert config["val"]["metrics"]["ssim"]["crop_border"] == 4
    assert config["val"]["metrics"]["ssim"]["test_y_channel"] is True


def test_aid_test_configs_differ_only_by_ablation_fields():
    baseline = _load_yaml("options/test/test_EFMSRv2_AID_x4.yml")
    sfb = copy.deepcopy(_load_yaml("options/test/test_EFMSRv2_SFB_AID_x4.yml"))

    sfb["name"] = baseline["name"]
    sfb["network_g"]["all_mepa_group_tail"] = baseline["network_g"]["all_mepa_group_tail"]
    sfb["path"]["pretrain_network_g"] = baseline["path"]["pretrain_network_g"]

    assert sfb == baseline
