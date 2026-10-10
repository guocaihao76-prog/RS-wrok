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

from basicsr.archs.h_mepa import (
    DirectionalDetailExpert,
    GlobalContentRouter,
    HeterogeneousExpertMixer,
    LowRankContextExpert,
    MultiScaleStructureExpert,
)
from basicsr.archs.efmsr_arch import (
    EFMSR,
    FourierDynamicWindowAttention,
    HMEPAEGSFBSR,
    HMEPAPreAttention,
    MoEPreAttention,
    MultiScaleMoEBlock,
)
from basicsr.archs.sfb import MEPAGuidedSpatialFrequencyBlock
from scripts.profile_h_mepa import (
    evaluate_inference_health,
    evaluate_training_health,
    measurement_health_failures,
)


DEPTHS = (4, 4, 4, 6, 6, 6)
ROOT = Path(__file__).resolve().parents[1]
CONFIG_CASES = (
    (
        "HMEPAEGSFBSR",
        "Train_HMEPAEGSFBSR_AID_x4_n1b6",
        "Test_HMEPAEGSFBSR_AID_x4",
        "HMEPAEGSFBSR_AID_x4.pth",
    ),
)


def _small_h_mepa_model(upscale=2):
    return HMEPAEGSFBSR(
        upscale=upscale,
        img_size=16,
        embed_dim=36,
        depths=DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3, 3, 3, 3, 3, 3),
        num_topk=(256,) * 15,
        conv_ffn_kernel_size=3,
        h_mepa_expert_width=6,
        h_mepa_rank=3,
        h_mepa_router_hidden=6,
        mepa_sfb_num_channel_groups=6,
        mepa_sfb_guidance_mode="full",
        mepa_sfb_detach_guidance=False,
    )


def _parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def _formal_mixer_parameter_accounting(baseline, candidate):
    baseline_mixers = [
        module
        for module in baseline.modules()
        if isinstance(module, MultiScaleMoEBlock)
    ]
    candidate_mixers = [
        module
        for module in candidate.modules()
        if isinstance(module, HeterogeneousExpertMixer)
    ]
    assert len(baseline_mixers) == 30
    assert len(candidate_mixers) == 30

    baseline_total = _parameter_count(baseline)
    candidate_total = _parameter_count(candidate)
    baseline_mixer_total = sum(_parameter_count(mixer) for mixer in baseline_mixers)
    candidate_mixer_total = sum(_parameter_count(mixer) for mixer in candidate_mixers)
    baseline_non_mixer = baseline_total - baseline_mixer_total
    candidate_non_mixer = candidate_total - candidate_mixer_total

    assert candidate_non_mixer == baseline_non_mixer, (
        "non-mixer parameter count changed: "
        f"baseline={baseline_non_mixer}, candidate={candidate_non_mixer}"
    )
    assert candidate_total - baseline_total == (
        candidate_mixer_total - baseline_mixer_total
    )
    return {
        "baseline_total": baseline_total,
        "candidate_total": candidate_total,
        "baseline_mixer_count": len(baseline_mixers),
        "candidate_mixer_count": len(candidate_mixers),
        "baseline_mixer_total": baseline_mixer_total,
        "candidate_mixer_total": candidate_mixer_total,
        "baseline_non_mixer": baseline_non_mixer,
        "candidate_non_mixer": candidate_non_mixer,
    }


def _load_yaml(path):
    with (ROOT / path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _build_from_train_config(path):
    network = copy.deepcopy(_load_yaml(path)["network_g"])
    network.pop("type")
    return HMEPAEGSFBSR(**network)


def _normalize_h_mepa(candidate, baseline, normalize_checkpoint=False):
    normalized = copy.deepcopy(candidate)
    normalized["name"] = baseline["name"]
    network = normalized["network_g"]
    network["type"] = baseline["network_g"]["type"]
    for key in (
        "h_mepa_expert_width",
        "h_mepa_rank",
        "h_mepa_router_hidden",
    ):
        del network[key]
    for split in normalized["datasets"]:
        for key in ("dataroot_gt", "dataroot_lq"):
            normalized["datasets"][split][key] = baseline["datasets"][split][key]
    if normalize_checkpoint:
        normalized["path"]["pretrain_network_g"] = baseline["path"][
            "pretrain_network_g"
        ]
    return normalized


@pytest.mark.parametrize(
    ("factory", "expected_parameters"),
    [
        (lambda: DirectionalDetailExpert(180, 22), 9464),
        (lambda: LowRankContextExpert(180, 22, 8), 8504),
        (lambda: MultiScaleStructureExpert(180, 22), 10256),
    ],
)
def test_heterogeneous_experts_preserve_shape_parameters_and_gradients(
    factory, expected_parameters
):
    expert = factory()
    x = torch.randn(2, 180, 9, 11, requires_grad=True)
    output = expert(x)
    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert _parameter_count(expert) == expected_parameters
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, parameter in expert.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"{name} did not receive a gradient"
            assert torch.isfinite(parameter.grad).all(), (
                f"{name} has a non-finite gradient"
            )


def test_experts_have_the_declared_operator_roles():
    directional = DirectionalDetailExpert(180, 22)
    context = LowRankContextExpert(180, 22, 8)
    structure = MultiScaleStructureExpert(180, 22)
    assert directional.horizontal.kernel_size == (1, 7)
    assert directional.vertical.kernel_size == (7, 1)
    assert directional.horizontal.groups == 22
    assert context.rank_down.out_channels == 8
    assert context.rank_up.in_channels == 8
    assert [branch.dilation for branch in structure.scales] == [(1, 1), (2, 2), (3, 3)]
    assert all(branch.groups == 22 for branch in structure.scales)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DirectionalDetailExpert(0, 22),
        lambda: LowRankContextExpert(180, 7, 8),
        lambda: MultiScaleStructureExpert(180, 0),
    ],
)
def test_experts_reject_invalid_dimensions(factory):
    with pytest.raises(ValueError):
        factory()


def test_global_content_router_returns_complete_three_way_probabilities():
    mixer = HeterogeneousExpertMixer(
        dim=12,
        expert_width=4,
        rank=2,
        router_hidden=4,
    )
    x = torch.randn(2, 12, 9, 11)
    probabilities = mixer.router(x)
    assert probabilities.shape == (2, 3)
    assert torch.isfinite(probabilities).all()
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(1), torch.ones(2), atol=1e-6)


def test_global_content_router_has_exact_budget_and_checkpoint_layout():
    router = GlobalContentRouter(180, 22)
    assert _parameter_count(router) == 4051
    assert tuple(router.state_dict()) == (
        "gate.1.weight",
        "gate.1.bias",
        "gate.3.weight",
        "gate.3.bias",
    )


def test_dense_mixer_preserves_shape_scale_and_normalized_telemetry():
    mixer = HeterogeneousExpertMixer(12, 4, 2, 4)
    assert torch.equal(mixer.out_scale.detach(), torch.tensor([0.001]))
    x = torch.randn(2, 12, 9, 11, requires_grad=True)
    output, telemetry = mixer(x, return_guidance=True)
    assert output.shape == x.shape
    assert telemetry.shape == (2, 6)
    assert torch.allclose(telemetry[:, :3].sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(telemetry[:, 3:].sum(1), torch.ones(2), atol=1e-6)
    output.mean().backward()
    assert mixer.router.gate[1].weight.grad is not None
    assert mixer.router.gate[3].weight.grad is not None
    assert all(expert.input_projection.weight.grad is not None for expert in mixer.experts)


def test_zero_energy_telemetry_falls_back_to_router_distribution():
    class ZeroExpert(nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    mixer = HeterogeneousExpertMixer(12, 4, 2, 4)
    mixer.experts = nn.ModuleList([ZeroExpert(), ZeroExpert(), ZeroExpert()])
    x = torch.randn(2, 12, 8, 8)
    probabilities = mixer.router(x)
    output, telemetry = mixer(x, return_guidance=True)
    assert torch.equal(output, x)
    assert torch.allclose(telemetry[:, 3:], probabilities, atol=1e-6)


def test_dense_mixer_evaluates_every_expert_exactly_once():
    mixer = HeterogeneousExpertMixer(12, 4, 2, 4)
    calls = [0, 0, 0]
    handles = [
        expert.register_forward_hook(
            lambda _m, _i, _o, index=index: calls.__setitem__(index, calls[index] + 1)
        )
        for index, expert in enumerate(mixer.experts)
    ]
    mixer(torch.randn(1, 12, 8, 8), return_guidance=True)
    for handle in handles:
        handle.remove()
    assert calls == [1, 1, 1]


def test_dense_mixer_only_stacks_per_expert_energies(monkeypatch):
    mixer = HeterogeneousExpertMixer(12, 4, 2, 4)
    stacked_ranks = []
    original_stack = torch.stack

    def checked_stack(tensors, *args, **kwargs):
        tensors = tuple(tensors)
        stacked_ranks.append([tensor.ndim for tensor in tensors])
        return original_stack(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", checked_stack)
    mixer(
        torch.randn(2, 12, 8, 8),
        return_guidance=True,
    )
    assert stacked_ranks == [[1, 1, 1]]


def test_formal_mixer_has_no_forbidden_routing_mechanisms():
    mixer = HeterogeneousExpertMixer(180, 22, 8, 22)
    names = " ".join(type(module).__name__.lower() for module in mixer.modules())
    assert "haar" not in names
    assert "topk" not in names
    assert "sharedexpert" not in names
    assert not hasattr(mixer, "temperature")
    assert _parameter_count(mixer) == 32276


def test_h_mepa_network_has_exact_macro_structure_and_x4_shape():
    model = _small_h_mepa_model(upscale=4).eval()
    assert sum(isinstance(module, HMEPAPreAttention) for module in model.modules()) == 30
    assert sum(isinstance(module, MEPAGuidedSpatialFrequencyBlock) for module in model.modules()) == 6
    assert sum(isinstance(module, FourierDynamicWindowAttention) for module in model.modules()) == 0
    with torch.no_grad():
        output = model(torch.randn(1, 3, 16, 16))
    assert output.shape == (1, 3, 64, 64)


def test_h_mepa_executes_before_pfa_attention():
    model = _small_h_mepa_model().eval()
    block = model.groups[0].blocks[0].mepa_block
    events = []
    h1 = block.moe.register_forward_hook(lambda *_: events.append("h_mepa"))
    h2 = block.attn_win.register_forward_hook(lambda *_: events.append("pfa"))
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))
    h1.remove()
    h2.remove()
    assert events[:2] == ["h_mepa", "pfa"]


def test_h_mepa_runtime_contains_no_progress_or_group_anchor_state():
    model = _small_h_mepa_model()
    names = tuple(name for name, _ in model.named_parameters())
    assert not any("progress" in name for name in names)
    assert not any("content_projection" in name for name in names)
    assert all(not hasattr(module, "requires_group_anchor") for module in model.modules()
               if isinstance(module, HMEPAPreAttention))


def test_formal_model_has_expected_parameters_and_global_content_routers():
    model = _build_from_train_config(
        "options/train/train_HMEPAEGSFBSR_AID_x4.yml"
    )
    assert _parameter_count(model) == 14800503
    mixers = [
        module
        for module in model.modules()
        if isinstance(module, HeterogeneousExpertMixer)
    ]
    routers = [
        module for module in model.modules() if isinstance(module, GlobalContentRouter)
    ]
    assert len(mixers) == 30 and len(routers) == 30
    assert all(tuple(router.state_dict()) == (
        "gate.1.weight", "gate.1.bias", "gate.3.weight", "gate.3.bias"
    ) for router in routers)


def test_formal_parameter_delta_is_exactly_the_30_block_replacement():
    baseline_network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")["network_g"]
    )
    baseline_network.pop("type")
    baseline = EFMSR(**baseline_network)
    candidate = _build_from_train_config(
        "options/train/train_HMEPAEGSFBSR_AID_x4.yml"
    )
    accounting = _formal_mixer_parameter_accounting(baseline, candidate)
    assert accounting == {
        "baseline_total": 14785083,
        "candidate_total": 14800503,
        "baseline_mixer_count": 30,
        "candidate_mixer_count": 30,
        "baseline_mixer_total": 952860,
        "candidate_mixer_total": 968280,
        "baseline_non_mixer": 13832223,
        "candidate_non_mixer": 13832223,
    }
    assert accounting["candidate_total"] - accounting["baseline_total"] == 15420
    assert (
        accounting["candidate_mixer_total"]
        - accounting["baseline_mixer_total"]
        == 15420
    )


def test_formal_mixer_accounting_rejects_non_mixer_growth():
    baseline_network = copy.deepcopy(
        _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")["network_g"]
    )
    baseline_network.pop("type")
    baseline = EFMSR(**baseline_network)
    candidate = _build_from_train_config(
        "options/train/train_HMEPAEGSFBSR_AID_x4.yml"
    )
    candidate.non_mixer_drift_probe = nn.Parameter(torch.zeros(1))
    with pytest.raises(AssertionError, match="non-mixer parameter count changed"):
        _formal_mixer_parameter_accounting(baseline, candidate)


def test_profiler_health_rejects_nan_and_missing_gradients():
    probe = nn.Module()
    probe.used = nn.Parameter(torch.ones(1))
    probe.missing = nn.Parameter(torch.ones(1))
    probe.used.grad = torch.tensor([float("nan")])

    inference = evaluate_inference_health(torch.tensor([float("nan")]))
    assert inference == {"status": "FAIL", "finite_output": False}

    training = evaluate_training_health(
        probe,
        torch.tensor([float("nan")]),
        torch.tensor(float("nan")),
    )
    assert training["status"] == "FAIL"
    assert training["finite_output"] is False
    assert training["finite_loss"] is False
    assert training["finite_gradients"] is False
    assert training["all_required_gradients_present"] is False
    assert training["missing_gradient_names"] == ["missing"]
    assert training["nonfinite_gradient_names"] == ["used"]

    probe.used.grad = torch.zeros(1)
    probe.missing.grad = torch.zeros(1)
    healthy = evaluate_training_health(
        probe,
        torch.zeros(1),
        torch.tensor(0.0),
    )
    assert healthy["status"] == "PASS"
    assert healthy["missing_gradient_names"] == []
    assert healthy["nonfinite_gradient_names"] == []


def test_profiler_health_failures_force_a_nonempty_failure_list():
    measurement = {
        "results": [
            {
                "label": "candidate",
                "finite_output": True,
                "finite_loss": True,
                "finite_gradients": True,
                "all_required_gradients_present": False,
                "missing_gradient_names": ["unused.weight"],
                "nonfinite_gradient_names": [],
            }
        ]
    }
    assert measurement_health_failures(measurement) == [
        "candidate: all_required_gradients_present, missing_gradient_names"
    ]
    measurement["results"][0]["all_required_gradients_present"] = True
    measurement["results"][0]["missing_gradient_names"] = []
    assert measurement_health_failures(measurement) == []


def test_registered_candidate_rejects_architecture_drift():
    with pytest.raises(ValueError, match="all_mepa"):
        HMEPAEGSFBSR(all_mepa=False)
    with pytest.raises(ValueError, match="mepa_guided_sfb"):
        HMEPAEGSFBSR(all_mepa_group_tail="sfb")


def test_efmsr_rejects_unused_heterogeneous_variant():
    with pytest.raises(ValueError, match="all_mepa=True"):
        EFMSR(all_mepa=False, mepa_variant="heterogeneous")


def test_h_mepa_state_dict_contains_no_legacy_expert_parameters():
    keys = tuple(_small_h_mepa_model().state_dict())
    forbidden = (".moe.gate.", ".moe.exp1.", ".moe.exp2.", ".moe.exp3.")
    assert not any(marker in key for marker in forbidden for key in keys)


def test_h_mepa_construction_never_builds_a_legacy_mixer(monkeypatch):
    def reject_legacy_construction(*args, **kwargs):
        raise AssertionError("H-MEPA constructed a legacy MultiScaleMoEBlock")

    monkeypatch.setattr(MultiScaleMoEBlock, "__init__", reject_legacy_construction)
    model = _small_h_mepa_model()
    assert sum(isinstance(module, HMEPAPreAttention) for module in model.modules()) == 30


def test_h_mepa_does_not_receive_group_anchor(monkeypatch):
    model = _small_h_mepa_model().eval()
    block = model.groups[0].blocks[0]
    forwarded_kwargs = []
    original_forward = block.mepa_block.forward

    def capture_kwargs(*args, **kwargs):
        forwarded_kwargs.append(kwargs)
        return original_forward(*args, **kwargs)

    block.mepa_block.forward = capture_kwargs
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16))
    assert forwarded_kwargs
    assert "group_anchor" not in forwarded_kwargs[0]


def test_legacy_all_mepa_remains_unchanged():
    legacy = EFMSR(
        img_size=16,
        embed_dim=36,
        depths=DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3,) * 6,
        num_topk=(256,) * 15,
        all_mepa=True,
        all_mepa_group_tail="mepa_guided_sfb",
    )
    assert sum(isinstance(module, HMEPAPreAttention) for module in legacy.modules()) == 0
    assert sum(isinstance(module, MoEPreAttention) for module in legacy.modules()) == 30


def test_default_efmsr_still_uses_legacy_mepa():
    legacy = EFMSR(
        img_size=16,
        embed_dim=36,
        depths=DEPTHS,
        num_feat=8,
        window_size=16,
        num_heads=(3,) * 6,
        num_topk=(256,) * 15,
        all_mepa=True,
    )
    assert sum(isinstance(module, HMEPAPreAttention) for module in legacy.modules()) == 0
    assert sum(isinstance(module, MoEPreAttention) for module in legacy.modules()) == 30


@pytest.mark.parametrize(
    ("stem", "train_name", "_test_name", "_checkpoint"),
    CONFIG_CASES,
)
def test_h_mepa_train_configs_match_the_420k_l1_protocol(
    stem, train_name, _test_name, _checkpoint
):
    baseline = _load_yaml("options/train/train_EFMSRv2_MGSFB_AID_x4.yml")
    candidate = _load_yaml(f"options/train/train_{stem}_AID_x4.yml")
    network = candidate["network_g"]
    assert candidate["name"] == train_name
    assert candidate["scale"] == 4 and candidate["manual_seed"] == 10
    assert candidate["datasets"]["train"]["gt_size"] == 192
    assert candidate["datasets"]["train"]["batch_size_per_gpu"] == 6
    assert candidate["train"]["total_iter"] == 420000
    assert candidate["train"]["pixel_opt"] == {
        "type": "L1Loss", "loss_weight": 1.0, "reduction": "mean"
    }
    assert "perceptual_opt" not in candidate["train"]
    assert network["type"] == "HMEPAEGSFBSR"
    assert network["depths"] == list(DEPTHS)
    assert network["all_mepa"] is True
    assert network["all_mepa_group_tail"] == "mepa_guided_sfb"
    assert network["h_mepa_expert_width"] == 22
    assert network["h_mepa_rank"] == 8
    assert network["h_mepa_router_hidden"] == 22
    assert "h_mepa_router_type" not in network
    assert network["mepa_sfb_guidance_mode"] == "full"
    assert network["mepa_sfb_detach_guidance"] is False
    assert _normalize_h_mepa(candidate, baseline) == baseline


@pytest.mark.parametrize(
    ("stem", "_train_name", "test_name", "checkpoint"),
    CONFIG_CASES,
)
def test_h_mepa_test_configs_match_evaluation_and_checkpoint_contract(
    stem, _train_name, test_name, checkpoint
):
    baseline = _load_yaml("options/test/test_EFMSRv2_MGSFB_AID_x4.yml")
    candidate = _load_yaml(f"options/test/test_{stem}_AID_x4.yml")
    network = candidate["network_g"]
    assert candidate["name"] == test_name
    assert network["type"] == "HMEPAEGSFBSR"
    assert network["all_mepa"] is True
    assert network["all_mepa_group_tail"] == "mepa_guided_sfb"
    assert network["mepa_sfb_guidance_mode"] == "full"
    assert network["mepa_sfb_detach_guidance"] is False
    assert "h_mepa_router_type" not in network
    assert candidate["path"]["pretrain_network_g"] == (
        f"experiments/pretrained_models/{checkpoint}"
    )
    for metric in ("psnr", "ssim"):
        assert candidate["val"]["metrics"][metric]["crop_border"] == 4
        assert candidate["val"]["metrics"][metric]["test_y_channel"] is True
    assert _normalize_h_mepa(candidate, baseline, True) == baseline
