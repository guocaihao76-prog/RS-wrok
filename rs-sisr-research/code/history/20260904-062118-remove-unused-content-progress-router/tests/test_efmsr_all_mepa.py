import copy
import sys
import types
from pathlib import Path

import pytest
import torch
import yaml


# The architecture imports optional profiling helpers and the project CUDA SMM
# extension at module import time. They are not needed by these non-sparse tests.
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


ROOT = Path(__file__).resolve().parents[1]
ALL_MEPA_DEPTHS = (4, 4, 4, 6, 6, 6)
ORIGINAL_DEPTHS = (2, 2, 2, 3, 3, 3)


def _small_model(*, depths, all_mepa=False, upscale=2):
    return EFMSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=depths,
        num_feat=8,
        window_size=16,
        num_heads=(3, 3, 3, 3, 3, 3),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        all_mepa=all_mepa,
    )


def test_all_mepa_structure_preserves_attention_pairing():
    model = _small_model(depths=ALL_MEPA_DEPTHS, all_mepa=True)

    assert [len(group.blocks) for group in model.groups] == list(ALL_MEPA_DEPTHS)
    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 30
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 0

    blocks = [block for group in model.groups for block in group.blocks]
    assert [block.mepa_block.shift_size for block in blocks] == [0, 8] * 15
    assert [block.mepa_block.layer_id for block in blocks] == [
        layer_id for layer_id in range(15) for _ in range(2)
    ]
    assert [block.mepa_block.attn_win.topk for block in blocks] == [256] * 30


def test_original_efmsr_path_is_unchanged():
    model = _small_model(depths=ORIGINAL_DEPTHS)

    assert [len(group.blocks) for group in model.groups] == list(ORIGINAL_DEPTHS)
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 15
    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 15


def test_all_mepa_requires_even_group_depths():
    with pytest.raises(ValueError, match="even"):
        _small_model(depths=(3, 4, 4, 6, 6, 6), all_mepa=True)


@pytest.mark.parametrize(
    ("relative_path", "expected_name", "expected_pretrain"),
    [
        (
            "options/train/train_EFMSR_AllMEPA_x4.yml",
            "Train_EFMSR_AllMEPA_x4_n8b4",
            None,
        ),
        (
            "options/test/test_EFMSR_AllMEPA_x4.yml",
            "Test_EFMSR_AllMEPA_x4",
            "experiments/pretrained_models/EFMSR_AllMEPA_x4.pth",
        ),
    ],
)
def test_all_mepa_x4_configs(relative_path, expected_name, expected_pretrain):
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    network = config["network_g"]
    assert config["name"] == expected_name
    assert config["scale"] == 4
    assert network["type"] == "EFMSR"
    assert network["all_mepa"] is True
    assert network["depths"] == list(ALL_MEPA_DEPTHS)
    assert network["embed_dim"] == 180
    assert network["window_size"] == 16
    assert network["num_heads"] == [6, 6, 6, 6, 6, 6]
    assert network["num_topk"] == [
        1024, 1024,
        256, 256,
        128, 128,
        64, 64, 64,
        32, 32, 32,
        16, 16, 16,
    ]
    assert config["path"]["pretrain_network_g"] == expected_pretrain


@pytest.mark.parametrize(
    ("original_path", "all_mepa_path"),
    [
        (
            "options/train/train_EFMSR_x4.yml",
            "options/train/train_EFMSR_AllMEPA_x4.yml",
        ),
        (
            "options/test/test_EFMSR_x4.yml",
            "options/test/test_EFMSR_AllMEPA_x4.yml",
        ),
    ],
)
def test_all_mepa_configs_change_only_ablation_fields(original_path, all_mepa_path):
    with (ROOT / original_path).open("r", encoding="utf-8") as stream:
        original = yaml.safe_load(stream)
    with (ROOT / all_mepa_path).open("r", encoding="utf-8") as stream:
        normalized = copy.deepcopy(yaml.safe_load(stream))

    normalized["name"] = original["name"]
    normalized["network_g"].pop("all_mepa")
    normalized["network_g"]["depths"] = original["network_g"]["depths"]
    normalized["path"]["pretrain_network_g"] = original["path"]["pretrain_network_g"]

    assert normalized == original


def test_all_mepa_forward_shape():
    torch.manual_seed(10)
    model = _small_model(depths=ALL_MEPA_DEPTHS, all_mepa=True, upscale=4).eval()
    input_tensor = torch.randn(1, 3, 16, 16)

    with torch.no_grad():
        output = model(input_tensor)

    assert output.shape == (1, 3, 64, 64)
