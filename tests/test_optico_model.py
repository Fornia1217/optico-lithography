"""OptiCo phase formulas, model families and actual LithoSim gradients."""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.evaluator import postprocess_mask
from src.evaluation.lithosim_wrapper import LithoSim
from src.models.baselines import build_model, trainable_parameters
from src.models.op_kernel import OPComplexConv2d, create_Q_kernel, gamma_discrete
from src.models.optico_net import capture_bottleneck
from src.project_config import load_config
from src.training.losses import PhysicsLoss, TVLoss
from src.training.trainer import _epoch


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kind", ["fresnel", "greens", "helmholtz", "none"])
def test_phase_formulas_symmetry_and_units(kind):
    wave, spacing, distance = 193.0, 64.0, 265.0
    k = 2 * math.pi / wave
    x = (torch.arange(11, dtype=torch.float64) - 5) * spacing
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    r = torch.sqrt(xx.square() + yy.square() + distance**2)
    exact = {
        "fresnel": torch.exp(1j * k * (xx.square() + yy.square()) / (2 * distance)),
        "greens": (distance / r).square() * torch.exp(1j * k * (r - distance)),
        "helmholtz": (distance / r).square() * torch.exp(1j * k * (r - distance)) * (1 + 1j / (k * r)),
        "none": torch.ones_like(r),
    }[kind].to(torch.complex64)
    result = create_Q_kernel(kernel=kind)
    torch.testing.assert_close(result, exact, rtol=2e-6, atol=2e-6)
    assert torch.equal(result, create_Q_kernel(11, 0.193, 0.064, 0.265, kernel=kind, unit="um"))
    torch.testing.assert_close(result, result.flip(0))
    torch.testing.assert_close(result, result.flip(1))
    assert result[5, 5].real.item() == 1
    expected_imag = 1 / (k * distance) if kind == "helmholtz" else 0
    assert result[5, 5].imag.item() == pytest.approx(expected_imag)


def test_mc_discrete_area_and_units():
    from cmath import exp

    result = gamma_discrete()
    expected = 64.0**2 * exp(1j * 2 * math.pi * 265.0 / 193.0) / (1j * 193.0 * 265.0)
    assert result.item() == pytest.approx(expected, rel=2e-6)
    assert torch.equal(result, gamma_discrete(0.193, 0.064, 0.265, unit="um"))


@pytest.mark.parametrize("mode", ["standard_depthwise", "strict_scalar"])
def test_real_convolution_and_amp_match_complex_reference(mode):
    torch.manual_seed(2)
    operator = OPComplexConv2d(3, kernel_size=5, weight_mode=mode)
    real, imag = (torch.randn((2, 3, 16, 16)) for _ in range(2))
    q = create_Q_kernel(5, propagation_distance_nm=operator.propagation_distance())[:, None]
    if mode == "standard_depthwise":
        weights = q * torch.complex(operator.weight_real, operator.weight_imag)
        assert operator.wavefront_offset.shape == (3,)
        assert (operator.propagation_distance() > 0).all()
    else:
        weights = (q * operator.weight_scale).expand(3, -1, -1, -1)
        assert operator.wavefront_offset is None
    expected = F.conv2d(torch.complex(real, imag), weights, padding=2, groups=3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = operator((real, imag))
        modulated = operator.multiply_constants(output)
    assert all(value.dtype == torch.float32 for value in (*output, *modulated))
    torch.testing.assert_close(torch.complex(*output), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(torch.complex(*modulated), expected * gamma_discrete(),
                               rtol=1e-4, atol=1e-5)


@pytest.fixture(scope="module")
def simulator():
    return LithoSim(device="cpu")


@pytest.mark.parametrize("experiment", ["E0", "E1", "E2", "E3", "E4"])
def test_forward_and_stage2_gradient(experiment, simulator):
    torch.manual_seed(42)
    config = load_config()
    model = build_model(config, experiment)
    layout = torch.rand((2, 1, 256, 256))
    target = (layout > 0.55).float()
    with capture_bottleneck(model) as values:
        prediction = model(layout)
    assert prediction.shape == layout.shape
    assert torch.isfinite(prediction).all()
    assert (prediction >= 0).all() and (prediction <= 1).all()
    assert len(values) == (1 if experiment == "E0" else 4)
    assert values[-1][0].shape[-2:] == (32, 32)
    # Exercise the exact nominal simulator and its upstream custom backward.
    criterion = PhysicsLoss(simulator, (128, 128), 0.001 if experiment in ("E3", "E4") else 0.0)
    loss, _, _ = criterion(prediction, target)
    loss.backward()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad).item() > 0, name


def test_e0_supports_1024():
    config = load_config()
    config["data"]["input_size"] = [1024, 1024]
    model = build_model(config, "E0").eval()
    with torch.inference_mode():
        prediction = model(torch.zeros((1, 1, 1024, 1024)))
    assert prediction.shape == (1, 1, 1024, 1024)
    assert torch.isfinite(prediction).all()


def test_ablation_flags_and_matching():
    config = load_config()
    e1, e3 = (build_model(config, experiment) for experiment in ("E1", "E3"))
    assert abs(trainable_parameters(e1) - trainable_parameters(e3)) / trainable_parameters(e3) < 0.01
    assert len(e1.encoder) == len(e3.encoder) == 3
    assert e1.first_op is None and e3.first_op is not None
    config["model"]["op"]["enabled"] = False
    config["model"]["mc_enabled"] = False
    cc_only = build_model(config).blocks[0]
    assert cc_only.cc is not None and cc_only.op is None and not cc_only.mc_enabled
    config["model"]["op"]["enabled"] = True
    config["model"]["cc_enabled"] = False
    config["model"]["mc_enabled"] = True
    op_mc = build_model(config).blocks[0]
    features = torch.rand((1, 128, 8, 8)), torch.zeros((1, 128, 8, 8))
    assert op_mc.cc is None and op_mc.mc_enabled
    with torch.no_grad():
        assert torch.count_nonzero(op_mc(features)[1]).item() > 0


def test_tv_and_native_morphology():
    mask = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]], requires_grad=True)
    result = TVLoss()(mask)
    assert result.item() == 1.0
    result.backward()
    assert torch.count_nonzero(mask.grad) == 4
    binary = torch.zeros((16, 16))
    binary[3:13, 3:13] = 1
    binary[8, 8] = 0
    binary[0, 0] = 1
    clean = postprocess_mask(binary, 3)
    assert clean[0, 0].item() == 0 and clean[8, 8].item() == 1


def test_partial_accumulation_matches_sample_weighted_batches():
    values = torch.arange(1.0, 6.0).view(-1, 1)
    labels = values / 4
    data = TensorDataset(values, labels, labels)
    left = nn.Linear(1, 1, bias=False)
    right = nn.Linear(1, 1, bias=False)
    right.load_state_dict(left.state_dict())
    device = torch.device("cpu")
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for model, micro, grad_accum in ((left, 2, 2), (right, 4, 1)):
        loader = DataLoader(data, batch_size=micro)
        result = _epoch(model, loader, device, 1, None, optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                        scaler=scaler, accumulation=grad_accum)
        assert result["updates"] == 2
    torch.testing.assert_close(left.weight, right.weight)


def test_cloud_batch_profiles_and_loader_overrides():
    from src.project_config import colab_batch_profile, loader_settings
    from src.training.trainer import make_loaders

    settings = load_config()["training"]
    assert loader_settings(settings) == {"micro_batch_size": 1, "grad_accum_steps": 8, "num_workers": 0}
    for gib, expected in ((40, (8, 1, 4)), (36, (8, 1, 4)), (24, (4, 2, 4)),
                          (20, (4, 2, 4)), (16, (2, 4, 4))):
        assert colab_batch_profile(gib * 1024**3) == expected
    with pytest.raises(ValueError, match="must equal"):
        loader_settings(settings, micro_batch_size=4)
    with pytest.raises(ValueError, match="num_workers"):
        loader_settings(settings, num_workers=-1)

    dataset = TensorDataset(torch.arange(10))
    profile = loader_settings(settings, micro_batch_size=4, grad_accum_steps=2, num_workers=4)
    train, val, _ = make_loaders(dataset, dataset, torch.device("cuda"), profile, 42)
    assert train.pin_memory and val.pin_memory
    assert train.persistent_workers and val.persistent_workers
    cpu, _, _ = make_loaders(dataset, dataset, torch.device("cpu"), profile, 42)
    assert not cpu.pin_memory and not cpu.persistent_workers
    assert settings["micro_batch_size"] == 1


def test_resume_shuffle_matches_legacy_training_order():
    from src.project_config import loader_settings
    from src.training.trainer import make_loaders

    settings = loader_settings(load_config()["training"])
    dataset = TensorDataset(torch.arange(10))
    loader, _, rng = make_loaders(dataset, dataset, torch.device("cpu"), settings, 42)
    for seed in (100043, 200044):
        old = DataLoader(dataset, batch_size=1, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
        rng.manual_seed(seed)
        torch.empty((), dtype=torch.int64).random_(generator=rng)
        assert [x.item() for (x,) in loader] == [x.item() for (x,) in old]


def test_chunked_native_simulation_matches_batch_loss_and_gradient(simulator):
    torch.manual_seed(77)
    base = torch.rand((3, 1, 64, 64))
    target = (base > 0.6).to(torch.uint8)
    value, gradients = [], []
    for chunk in (None, 2, 1):
        mask = base.clone().requires_grad_()
        loss = PhysicsLoss(simulator, (64, 64), 0.001, simulation_batch_size=chunk)(mask, target)[0]
        loss.backward()
        value.append(loss.detach())
        gradients.append(mask.grad)
    for loss, gradient in zip(value[1:], gradients[1:]):
        torch.testing.assert_close(loss, value[0])
        torch.testing.assert_close(gradient, gradients[0])


def test_evaluation_resume_starts_from_committed_rows(tmp_path):
    from src.evaluation.evaluator import EvaluationProgress

    first = EvaluationProgress(tmp_path, "checkpoint-key", True)
    for index in range(17):
        first.append({"sample_id": str(index), "l2": index})
    resumed = EvaluationProgress(tmp_path, "checkpoint-key", True)
    assert len(resumed.rows) == 16
    resumed.append({"sample_id": "16", "l2": 16})
    resumed.flush()
    assert len(EvaluationProgress(tmp_path, "checkpoint-key", True).rows) == 17
    assert EvaluationProgress(tmp_path, "different-checkpoint", True).rows == {}
