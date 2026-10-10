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

from basicsr.archs.cross_group_aggregation import (  # noqa: E402
    DirectionalFrequencyCrossGroupAggregation,
    FixedHaarDirectionalEnergy,
)
from basicsr.archs.efmsr_arch import EFMSR, MoEPreAttention  # noqa: E402
from basicsr.archs.sfb import SpatialFrequencyBlock  # noqa: E402


ALL_MEPA_DEPTHS = (4, 4, 4, 6, 6, 6)
ROOT = Path(__file__).resolve().parents[1]
REMOVED_ROUTER_CONFIG_KEY = "spatial" + "_moe_" + "groups"
RUNTIME_CONFIG_SUFFIXES = {".py", ".yml", ".yaml", ".json"}
RUNTIME_SOURCE_DIRECTORIES = ("basicsr", "options", "ops_smm")
EXCLUDED_RUNTIME_PATHS = {
    ROOT / ".codex-isolation.json",
    ROOT / "tests" / "test_efmsrv2_cross_group_aggregation.py",
}


def _runtime_and_config_sources():
    sources = {
        path
        for path in ROOT.iterdir()
        if path.is_file()
        and path.suffix.lower() in RUNTIME_CONFIG_SUFFIXES
        and path not in EXCLUDED_RUNTIME_PATHS
    }
    for directory_name in RUNTIME_SOURCE_DIRECTORIES:
        directory = ROOT / directory_name
        if directory.is_dir():
            sources.update(
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in RUNTIME_CONFIG_SUFFIXES
            )
    return sorted(sources)


def _small_model(
    *,
    upscale=2,
    all_mepa=True,
    depths=ALL_MEPA_DEPTHS,
    cross_group_aggregation=None,
    cross_group_gate_type="dwt",
    cross_group_reduction=8,
    cross_group_gate_groups=6,
):
    kwargs = {}
    if cross_group_aggregation is not None:
        kwargs.update(
            cross_group_aggregation=cross_group_aggregation,
            cross_group_gate_type=cross_group_gate_type,
            cross_group_reduction=cross_group_reduction,
            cross_group_gate_groups=cross_group_gate_groups,
        )
    return EFMSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=depths,
        num_feat=8,
        window_size=16,
        num_heads=(3,) * len(depths),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        all_mepa=all_mepa,
        all_mepa_group_tail="sfb" if all_mepa else "conv",
        **kwargs,
    )


@pytest.mark.parametrize("shape", [(2, 8, 8, 10), (1, 8, 7, 9), (1, 8, 1, 1)])
def test_haar_descriptor_shape_dtype_and_finiteness(shape):
    descriptor = FixedHaarDirectionalEnergy()
    output = descriptor(torch.randn(*shape, dtype=torch.float16))
    assert output.shape == (shape[0], 5, shape[1])
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


def test_constant_feature_has_zero_high_frequency_energy():
    descriptor = FixedHaarDirectionalEnergy()
    output = descriptor(torch.ones(1, 4, 7, 9))
    torch.testing.assert_close(output[:, 1:4], torch.zeros_like(output[:, 1:4]), atol=1e-7, rtol=0)
    torch.testing.assert_close(output[:, 4], torch.zeros_like(output[:, 4]), atol=1e-7, rtol=0)


def test_horizontal_and_vertical_patterns_separate_lh_hl_energy():
    descriptor = FixedHaarDirectionalEnergy()
    horizontal = torch.tensor([[0.0, 1.0], [0.0, 1.0]]).view(1, 1, 2, 2)
    vertical = torch.tensor([[0.0, 0.0], [1.0, 1.0]]).view(1, 1, 2, 2)
    horizontal_stats = descriptor(horizontal)
    vertical_stats = descriptor(vertical)
    assert horizontal_stats[0, 1, 0] > horizontal_stats[0, 2, 0]
    assert vertical_stats[0, 2, 0] > vertical_stats[0, 1, 0]


def test_haar_descriptor_matches_hand_calculated_2x2_statistics():
    eps = 1e-6
    descriptor = FixedHaarDirectionalEnergy(eps=eps)
    feature = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).view(1, 1, 2, 2)

    output = descriptor(feature)

    energies_and_ratio = torch.tensor([25.0, 1.0, 4.0, 0.0, 5.0 / (25.0 + eps)])
    expected = torch.log1p(energies_and_ratio).view(1, 5, 1)
    torch.testing.assert_close(output, expected, atol=1e-7, rtol=1e-6)


def test_haar_descriptor_replicate_padding_matches_hand_calculated_odd_shape():
    eps = 1e-6
    descriptor = FixedHaarDirectionalEnergy(eps=eps)
    feature = torch.tensor([1.0, 2.0, 3.0]).view(1, 1, 1, 3)

    output = descriptor(feature)

    energies_and_ratio = torch.tensor([22.5, 0.5, 0.0, 0.0, 0.5 / (22.5 + eps)])
    expected = torch.log1p(energies_and_ratio).view(1, 5, 1)
    torch.testing.assert_close(output, expected, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("gate_type", ["uniform", "channel", "dwt"])
def test_routing_weights_are_normalized(gate_type):
    module = DirectionalFrequencyCrossGroupAggregation(
        dim=12, gate_type=gate_type, reduction=3, gate_groups=3
    )
    residuals = [torch.randn(2, 35, 12) for _ in range(3)]

    weights = module.routing_weights(residuals, (5, 7))

    assert weights.shape == (2, 3, 3)
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2, 3), atol=1e-6, rtol=1e-6)


def test_uniform_weights_are_exact_thirds():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type="uniform", gate_groups=3)
    residuals = [torch.randn(1, 16, 12) for _ in range(3)]

    weights = module.routing_weights(residuals, (4, 4))

    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), atol=0, rtol=0)


@pytest.mark.parametrize("gate_type", ["channel", "dwt"])
def test_adaptive_gate_starts_uniform_and_receives_finite_gradients(gate_type):
    module = DirectionalFrequencyCrossGroupAggregation(
        dim=12, gate_type=gate_type, reduction=3, gate_groups=3
    )
    stage = torch.randn(2, 35, 12, requires_grad=True)
    residuals = [torch.randn(2, 35, 12, requires_grad=True) for _ in range(3)]

    weights = module.routing_weights(residuals, (5, 7))
    torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), atol=1e-7, rtol=0)
    output = module(stage, residuals, (5, 7))
    output.square().mean().backward()

    assert output.shape == stage.shape
    assert stage.grad is not None and torch.isfinite(stage.grad).all()
    assert all(residual.grad is not None and torch.isfinite(residual.grad).all() for residual in residuals)
    assert module.gamma.grad is not None and torch.isfinite(module.gamma.grad).all()
    assert all(parameter.grad is not None for parameter in module.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in module.parameters())


@pytest.mark.parametrize("gate_type", ["invalid", "DWT", ""])
def test_invalid_gate_type_is_rejected(gate_type):
    with pytest.raises(ValueError, match="gate_type"):
        DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type=gate_type, gate_groups=3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dim": 0}, "positive"),
        ({"dim": 12, "reduction": 0}, "positive"),
        ({"dim": 12, "gate_groups": 0}, "positive"),
        ({"dim": 10, "gate_groups": 3}, "divisible"),
    ],
)
def test_invalid_aggregation_dimensions_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DirectionalFrequencyCrossGroupAggregation(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "parameter_name"),
    [
        ({"dim": 12.0}, "dim"),
        ({"dim": True, "gate_groups": 1}, "dim"),
        ({"dim": 12, "reduction": 3.0}, "reduction"),
        ({"dim": 12, "reduction": False}, "reduction"),
        ({"dim": 12, "gate_groups": 3.0}, "gate_groups"),
        ({"dim": 12, "gate_groups": True}, "gate_groups"),
    ],
)
def test_aggregation_rejects_float_and_bool_dimensions(kwargs, parameter_name):
    with pytest.raises(ValueError, match=rf"{parameter_name}.*positive integer"):
        DirectionalFrequencyCrossGroupAggregation(**kwargs)


def test_aggregation_gamma_uses_small_residual_scale_initialization():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    torch.testing.assert_close(module.gamma.detach(), torch.tensor(1e-3), atol=0, rtol=0)


@pytest.mark.parametrize("residual_count", [0, 1, 2, 4])
def test_aggregation_requires_exactly_three_residuals(residual_count):
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    residuals = [torch.randn(2, 35, 12) for _ in range(residual_count)]
    with pytest.raises(ValueError, match="exactly 3"):
        module.routing_weights(residuals, (5, 7))


@pytest.mark.parametrize(
    "residuals",
    [
        [torch.randn(2, 34, 12), torch.randn(2, 34, 12), torch.randn(2, 34, 12)],
        [torch.randn(2, 35, 11), torch.randn(2, 35, 11), torch.randn(2, 35, 11)],
        [torch.randn(2, 35, 12), torch.randn(2, 35, 12), torch.randn(1, 35, 12)],
    ],
)
def test_routing_rejects_token_channel_or_shape_mismatch(residuals):
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    with pytest.raises(ValueError, match="shape"):
        module.routing_weights(residuals, (5, 7))


def test_routing_rejects_residual_dtype_mismatch():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    residuals = [torch.randn(2, 35, 12), torch.randn(2, 35, 12), torch.randn(2, 35, 12).double()]
    with pytest.raises(ValueError, match="dtype"):
        module.routing_weights(residuals, (5, 7))


@pytest.mark.parametrize(
    "stage",
    [torch.randn(2, 34, 12), torch.randn(2, 35, 11), torch.randn(2, 35, 12).double()],
)
def test_aggregation_rejects_stage_shape_channel_or_dtype_mismatch(stage):
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    residuals = [torch.randn(2, 35, 12) for _ in range(3)]
    with pytest.raises(ValueError, match="stage_output"):
        module(stage, residuals, (5, 7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for device mismatch coverage")
def test_aggregation_rejects_device_mismatch():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_groups=3)
    cpu = torch.randn(2, 35, 12)
    residuals = [cpu, cpu.clone(), cpu.cuda()]
    with pytest.raises(ValueError, match="device"):
        module.routing_weights(residuals, (5, 7))


def test_zero_gamma_makes_aggregation_an_exact_identity():
    module = DirectionalFrequencyCrossGroupAggregation(dim=12, gate_type="dwt", reduction=3, gate_groups=3)
    module.gamma.data.zero_()
    stage = torch.randn(2, 35, 12)
    residuals = [torch.randn(2, 35, 12) for _ in range(3)]
    output = module(stage, residuals, (5, 7))
    torch.testing.assert_close(output, stage, atol=0, rtol=0)


@pytest.mark.parametrize("constant", [0.0, 2.0])
def test_channel_statistics_constant_one_by_one_backward_is_finite(constant):
    feature = torch.full((1, 4, 1, 1), constant, requires_grad=True)

    statistics = DirectionalFrequencyCrossGroupAggregation._channel_statistics(feature)

    expected = torch.tensor(
        [constant, 0.0, abs(constant), abs(constant), abs(constant)]
    ).view(1, 5, 1).expand_as(statistics)
    torch.testing.assert_close(statistics, expected, atol=0, rtol=0)
    statistics.sum().backward()
    assert feature.grad is not None
    assert torch.isfinite(feature.grad).all()


def test_channel_gate_zero_one_by_one_residual_backward_is_finite():
    module = DirectionalFrequencyCrossGroupAggregation(
        dim=12, gate_type="channel", reduction=3, gate_groups=3
    )
    stage = torch.randn(2, 1, 12, requires_grad=True)
    residuals = [torch.zeros(2, 1, 12, requires_grad=True) for _ in range(3)]

    weights = module.routing_weights(residuals, (1, 1))
    output = module(stage, residuals, (1, 1))
    (output.square().mean() + weights[:, 0].sum()).backward()

    assert torch.isfinite(weights).all()
    assert torch.isfinite(output).all()
    assert all(residual.grad is not None and torch.isfinite(residual.grad).all() for residual in residuals)
    assert module.descriptor_projection.weight.grad is not None
    assert torch.isfinite(module.descriptor_projection.weight.grad).all()
    assert all(parameter.grad is not None for parameter in module.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in module.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP requires a CUDA device")
@pytest.mark.parametrize("gate_type", ["uniform", "channel", "dwt"])
def test_aggregation_cuda_amp_is_finite(gate_type):
    module = DirectionalFrequencyCrossGroupAggregation(
        dim=12, gate_type=gate_type, reduction=3, gate_groups=3
    ).cuda()
    stage = torch.randn(2, 35, 12, device="cuda", requires_grad=True)
    residuals = [torch.randn(2, 35, 12, device="cuda", requires_grad=True) for _ in range(3)]

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = module(stage, residuals, (5, 7))
        loss = output.square().mean()
    loss.backward()

    assert output.shape == stage.shape
    assert torch.isfinite(output).all()
    assert all(parameter.grad is not None for parameter in module.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in module.parameters())


def test_default_none_preserves_sfb_only_state_dict_and_forward():
    torch.manual_seed(10)
    implicit = _small_model().eval()
    torch.manual_seed(10)
    explicit = _small_model(cross_group_aggregation="none").eval()

    assert list(implicit.state_dict()) == list(explicit.state_dict())
    for key, value in implicit.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key])
    assert not any("cross_group_aggregators" in key for key in implicit.state_dict())

    input_tensor = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        implicit_output = implicit(input_tensor)
        explicit_output = explicit(input_tensor)
    torch.testing.assert_close(implicit_output, explicit_output, atol=0, rtol=0)


def test_df_cgaf_creates_two_independent_aggregators_without_changing_sfb_structure():
    model = _small_model(cross_group_aggregation="df_cgaf", cross_group_gate_type="dwt")

    aggregators = [
        module
        for module in model.modules()
        if isinstance(module, DirectionalFrequencyCrossGroupAggregation)
    ]
    assert len(aggregators) == 2
    assert aggregators[0] is not aggregators[1]
    assert sum(isinstance(module, SpatialFrequencyBlock) for module in model.modules()) == 6
    assert sum(isinstance(module, MoEPreAttention) for module in model.modules()) == 30
    initial_weights = aggregators[0].routing_weights(
        [torch.randn(1, 256, 36) for _ in range(3)], (16, 16)
    )
    torch.testing.assert_close(
        initial_weights, torch.full_like(initial_weights, 1 / 3), atol=1e-7, rtol=0
    )


def test_df_cgaf_x4_forward_shape_and_finite_output():
    model = _small_model(upscale=4, cross_group_aggregation="df_cgaf").eval()

    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))

    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()


def test_group_residuals_are_local_increments_and_group4_consumes_stage1_correction():
    model = _small_model(
        cross_group_aggregation="df_cgaf", cross_group_gate_type="uniform"
    ).eval()
    captured = {"group_inputs": [], "group_outputs": [], "aggregator_inputs": []}

    def capture_group_input(module, args):
        captured["group_inputs"].append(args[0].detach().clone())

    def capture_group_output(module, args, output):
        captured["group_outputs"].append(output[0].detach().clone())

    def capture_aggregator_input(module, args):
        captured["aggregator_inputs"].append(
            (args[0].detach().clone(), [residual.detach().clone() for residual in args[1]])
        )

    handles = []
    for group in model.groups:
        handles.append(group.register_forward_pre_hook(capture_group_input))
        handles.append(group.register_forward_hook(capture_group_output))
    for aggregator in model.cross_group_aggregators:
        handles.append(aggregator.register_forward_pre_hook(capture_aggregator_input))

    try:
        with torch.no_grad():
            model(torch.randn(1, 3, 16, 16))
    finally:
        for handle in handles:
            handle.remove()

    assert len(captured["aggregator_inputs"]) == 2
    stage1_output, stage1_residuals = captured["aggregator_inputs"][0]
    stage2_output, stage2_residuals = captured["aggregator_inputs"][1]
    torch.testing.assert_close(captured["group_inputs"][3], model.cross_group_aggregators[0](
        stage1_output, stage1_residuals, (16, 16)
    ))
    torch.testing.assert_close(stage1_output, captured["group_outputs"][2])
    torch.testing.assert_close(stage2_output, captured["group_outputs"][5])
    for residual, group_input, group_output in zip(
        stage1_residuals, captured["group_inputs"][:3], captured["group_outputs"][:3]
    ):
        torch.testing.assert_close(residual, group_output - group_input)
    for residual, group_input, group_output in zip(
        stage2_residuals, captured["group_inputs"][3:], captured["group_outputs"][3:]
    ):
        torch.testing.assert_close(residual, group_output - group_input)


@pytest.mark.parametrize("aggregation", ["cgaf", "DWT", ""])
def test_invalid_cross_group_aggregation_is_rejected(aggregation):
    with pytest.raises(ValueError, match="cross_group_aggregation"):
        _small_model(cross_group_aggregation=aggregation)


def test_df_cgaf_requires_all_mepa():
    with pytest.raises(ValueError, match="all_mepa"):
        _small_model(all_mepa=False, cross_group_aggregation="df_cgaf")


def test_df_cgaf_requires_exactly_six_groups():
    with pytest.raises(ValueError, match="exactly 6 groups"):
        _small_model(depths=ALL_MEPA_DEPTHS[:-1], cross_group_aggregation="df_cgaf")


def test_illegal_cross_group_gate_is_rejected_at_model_boundary():
    with pytest.raises(ValueError, match="cross_group_gate_type"):
        _small_model(cross_group_aggregation="none", cross_group_gate_type="frequency")


def test_sfb_only_checkpoint_loads_non_strictly_into_df_cgaf():
    baseline = _small_model(cross_group_aggregation="none")
    candidate = _small_model(cross_group_aggregation="df_cgaf")

    incompatibility = candidate.load_state_dict(baseline.state_dict(), strict=False)

    assert incompatibility.unexpected_keys == []
    assert incompatibility.missing_keys
    assert all(key.startswith("cross_group_aggregators.") for key in incompatibility.missing_keys)


def test_df_cgaf_checkpoint_loads_non_strictly_into_sfb_only():
    candidate = _small_model(cross_group_aggregation="df_cgaf")
    baseline = _small_model(cross_group_aggregation="none")

    incompatibility = baseline.load_state_dict(candidate.state_dict(), strict=False)

    assert incompatibility.missing_keys == []
    assert incompatibility.unexpected_keys
    assert all(key.startswith("cross_group_aggregators.") for key in incompatibility.unexpected_keys)


def test_matching_df_cgaf_checkpoint_loads_strictly():
    source = _small_model(cross_group_aggregation="df_cgaf")
    target = _small_model(cross_group_aggregation="df_cgaf")

    incompatibility = target.load_state_dict(source.state_dict(), strict=True)

    assert incompatibility.missing_keys == []
    assert incompatibility.unexpected_keys == []


def test_two_dwt_aggregators_match_parameter_budget():
    module = DirectionalFrequencyCrossGroupAggregation(
        dim=180, gate_type="dwt", reduction=8, gate_groups=6
    )

    assert 2 * sum(parameter.numel() for parameter in module.parameters()) == 78_726


def test_formal_dwt_model_parameter_delta_is_exact_and_below_one_percent():
    baseline_network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml")["network_g"]
    )
    candidate_network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml")["network_g"]
    )
    assert baseline_network.pop("type") == "EFMSR"
    assert candidate_network.pop("type") == "EFMSR"

    baseline = EFMSR(**baseline_network)
    baseline_parameters = sum(parameter.numel() for parameter in baseline.parameters())
    del baseline
    candidate = EFMSR(**candidate_network)
    candidate_parameters = sum(parameter.numel() for parameter in candidate.parameters())

    delta = candidate_parameters - baseline_parameters
    assert baseline_parameters == 14_757_819
    assert candidate_parameters == 14_836_545
    assert delta == 78_726
    assert delta / baseline_parameters < 0.01


def test_runtime_source_enumeration_covers_code_and_configs_but_not_evidence():
    sources = set(_runtime_and_config_sources())

    assert ROOT / "inference.py" in sources
    assert ROOT / "setup.py" in sources
    assert ROOT / "basicsr" / "archs" / "efmsr_arch.py" in sources
    formal_dwt_config = (
        ROOT / "options" / "train" / "train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml"
    )
    assert formal_dwt_config in sources
    assert ROOT / "ops_smm" / "setup.py" in sources
    assert ROOT / ".codex-isolation.json" not in sources
    assert ROOT / "tests" / "test_efmsrv2_cross_group_aggregation.py" not in sources
    assert not any(ROOT / "docs" in path.parents for path in sources)
    assert not any(ROOT / ".git" in path.parents for path in sources)


def test_runtime_and_configs_do_not_reintroduce_spatial_moe():
    forbidden_fragments = ("spatial" + "_moe", "spatial" + "moe" + "router")
    for path in _runtime_and_config_sources():
        source = path.read_text(encoding="utf-8").casefold()
        for fragment in forbidden_fragments:
            assert fragment.casefold() not in source, (
                f"forbidden symbol {fragment!r} found in {path}"
            )


def _load_yaml(relative_path):
    with (ROOT / relative_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.mark.parametrize("gate", ["Uniform", "Channel", "DWT"])
def test_cgaf_train_config_preserves_sfb_protocol(gate):
    baseline = _load_yaml("options/train/train_EFMSRv2_SFB_AID_x4.yml")
    candidate = _load_yaml(
        f"options/train/train_EFMSRv2_SFB_DFCGAF_{gate}_AID_x4.yml"
    )

    assert candidate["name"] == f"Train_EFMSRv2_SFB_DFCGAF_{gate}_AID_x4_n1b6"
    assert candidate["network_g"]["cross_group_aggregation"] == "df_cgaf"
    assert candidate["network_g"]["cross_group_gate_type"] == gate.lower()
    assert candidate["network_g"]["cross_group_reduction"] == 8
    assert candidate["network_g"]["cross_group_gate_groups"] == 6
    assert REMOVED_ROUTER_CONFIG_KEY not in candidate["network_g"]
    assert candidate["train"]["total_iter"] == 420000
    assert candidate["train"]["pixel_opt"] == {
        "type": "L1Loss",
        "loss_weight": 1.0,
        "reduction": "mean",
    }
    assert "perceptual_opt" not in candidate["train"]

    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    for key in (
        "cross_group_aggregation",
        "cross_group_gate_type",
        "cross_group_reduction",
        "cross_group_gate_groups",
    ):
        normalized["network_g"].pop(key)
    assert normalized == baseline


@pytest.mark.parametrize("gate", ["Uniform", "Channel", "DWT"])
def test_cgaf_test_config_preserves_sfb_protocol(gate):
    baseline = _load_yaml("options/test/test_EFMSRv2_SFB_AID_x4.yml")
    candidate = _load_yaml(
        f"options/test/test_EFMSRv2_SFB_DFCGAF_{gate}_AID_x4.yml"
    )
    checkpoint = f"experiments/pretrained_models/EFMSRv2_SFB_DFCGAF_{gate}_AID_x4.pth"

    assert candidate["name"] == f"Test_EFMSRv2_SFB_DFCGAF_{gate}_AID_x4"
    assert candidate["network_g"]["cross_group_aggregation"] == "df_cgaf"
    assert candidate["network_g"]["cross_group_gate_type"] == gate.lower()
    assert candidate["network_g"]["cross_group_reduction"] == 8
    assert candidate["network_g"]["cross_group_gate_groups"] == 6
    assert REMOVED_ROUTER_CONFIG_KEY not in candidate["network_g"]
    assert candidate["path"]["pretrain_network_g"] == checkpoint

    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    normalized["path"]["pretrain_network_g"] = baseline["path"]["pretrain_network_g"]
    for key in (
        "cross_group_aggregation",
        "cross_group_gate_type",
        "cross_group_reduction",
        "cross_group_gate_groups",
    ):
        normalized["network_g"].pop(key)
    assert normalized == baseline
