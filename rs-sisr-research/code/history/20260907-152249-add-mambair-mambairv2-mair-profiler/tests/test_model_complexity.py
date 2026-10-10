import math
import json
import inspect

import pytest

from scripts.model_complexity import (
    attention_macs_from_shapes,
    atomic_write_json,
    combine_operation_counts,
    extract_state_dict,
    load_yaml,
    real_fft_pair_flops,
    sha256_file,
    profile_latency,
)


def test_dense_attention_macs_are_analytical():
    result = attention_macs_from_shapes(
        batch_windows=16,
        heads=6,
        queries=256,
        head_dim=30,
        qk_keys=256,
        av_keys=256,
    )
    expected_each = 16 * 6 * 256 * 256 * 30
    assert result == {
        "qk_macs": expected_each,
        "av_macs": expected_each,
        "total_macs": 2 * expected_each,
    }


def test_sparse_attention_distinguishes_qk_and_av_widths():
    result = attention_macs_from_shapes(
        batch_windows=16,
        heads=6,
        queries=256,
        head_dim=30,
        qk_keys=64,
        av_keys=32,
    )
    assert result["qk_macs"] == 16 * 6 * 256 * 64 * 30
    assert result["av_macs"] == 16 * 6 * 256 * 32 * 30
    assert result["total_macs"] == result["qk_macs"] + result["av_macs"]


def test_real_fft_pair_formula_matches_six_egsfb_tails():
    per_pair = real_fft_pair_flops(batch=1, channels=90, height=64, width=64)
    expected = 2 * 1 * 90 * 2.5 * (64 * 64) * math.log2(64 * 64)
    assert per_pair == pytest.approx(expected)
    assert 6 * per_pair == pytest.approx(132_710_400.0)


def test_combined_totals_keep_literal_macs_separate_from_fft_equivalent():
    result = combine_operation_counts(
        native_macs=60_812_007_492,
        attention_macs=5_119_672_320,
        fft_flops=132_710_400,
    )
    assert result["macs_excluding_fft"] == pytest.approx(65_931_679_812)
    assert result["estimated_flops"] == pytest.approx(131_996_070_024)
    assert result["mac_equivalent_including_fft"] == pytest.approx(65_998_035_012)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(batch_windows=0, heads=6, queries=256, head_dim=30, qk_keys=256, av_keys=256),
        dict(batch_windows=16, heads=0, queries=256, head_dim=30, qk_keys=256, av_keys=256),
        dict(batch_windows=16, heads=6, queries=-1, head_dim=30, qk_keys=256, av_keys=256),
    ],
)
def test_attention_counter_rejects_nonpositive_dimensions(kwargs):
    with pytest.raises(ValueError, match="positive"):
        attention_macs_from_shapes(**kwargs)


def test_fft_counter_rejects_invalid_spatial_size():
    with pytest.raises(ValueError, match="positive"):
        real_fft_pair_flops(batch=1, channels=90, height=0, width=64)


def test_yaml_loader_and_state_dict_extraction(tmp_path):
    config = tmp_path / "model.yml"
    config.write_text("network_g:\n  type: Example\n", encoding="utf-8")
    assert load_yaml(config)["network_g"]["type"] == "Example"

    state = {"params_ema": {"module.weight": 1, "module.bias": 2}}
    assert extract_state_dict(state, "params_ema") == {"weight": 1, "bias": 2}


def test_atomic_json_and_hash_are_reproducible(tmp_path):
    output = tmp_path / "nested" / "result.json"
    atomic_write_json(output, {"value": 3, "label": "EBSFFormer"})
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "label": "EBSFFormer",
        "value": 3,
    }
    first_hash = sha256_file(output)
    atomic_write_json(output, {"label": "EBSFFormer", "value": 3})
    assert sha256_file(output) == first_hash


def test_latency_uses_synchronized_wall_clock_protocol():
    source = inspect.getsource(profile_latency)
    assert "time.perf_counter()" in source
    assert "torch.cuda.synchronize" in source
    assert "torch.cuda.Event" not in source
