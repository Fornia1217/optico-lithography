"""Phase 1 smoke tests on the published LithoBench optical kernels."""

import pytest
import torch

from src.evaluation import lithosim_wrapper as litho


@pytest.fixture(scope="module")
def simulator():
    return litho.LithoSim()


def _continuous_probe(device):
    mask = torch.full((1, 1, 128, 128), 0.15, device=device)
    mask[..., 24:104, 44:84] = 0.75
    return mask.requires_grad_()


def test_lithosim_forward_and_gradient(simulator):
    mask = _continuous_probe(simulator.device)
    nominal, maximum, minimum = simulator(mask)
    for printed in (nominal, maximum, minimum):
        assert printed.shape == mask.shape
        assert printed.device == mask.device
        assert torch.isfinite(printed).all()
        assert (printed >= 0).all() and (printed <= 1).all()
        assert (printed.max() - printed.min()).item() > 0
    assert not torch.equal(nominal, maximum)
    assert not torch.equal(nominal, minimum)
    target = (mask.detach() > 0.5).float()
    (nominal - target).square().mean().backward()
    assert mask.grad is not None
    assert torch.isfinite(mask.grad).all()
    assert torch.count_nonzero(mask.grad).item() > 0


def test_mps_fft_probe_and_fallback(simulator):
    expected_type = ("cuda" if torch.cuda.is_available()
                     else "mps" if torch.backends.mps.is_available() else "cpu")
    assert simulator.device.type == expected_type
    if expected_type == "mps":
        expected = "mps" if simulator.fft_probe.supported else "cpu"
        assert simulator.compute_device.type == expected
        assert simulator.cpu_fallback == (expected == "cpu")
    else:
        assert simulator.compute_device.type == expected_type
        assert simulator.fft_probe.supported


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="No MPS device")
def test_explicit_mps_cpu_fallback_keeps_autograd(monkeypatch):
    monkeypatch.setattr(litho, "probe_fft", lambda device: litho.FFTProbe(str(device), True, False, False))
    simulator = litho.LithoSim(device="mps")
    assert simulator.cpu_fallback
    mask = _continuous_probe("mps")
    nominal, _, _ = simulator(mask)
    assert nominal.device.type == "mps"
    nominal.mean().backward()
    assert torch.isfinite(mask.grad).all()
    assert torch.count_nonzero(mask.grad).item() > 0


def test_evaluation_mask_threshold_and_shot_proxy():
    source = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    mask = litho.binary_mask(source, size=(3, 3))
    assert mask.tolist() == [[0.0, 0.0, 1.0]] * 3
    result = litho._shots(mask, native_backend=False)
    assert result["shot_count"] is None
    assert result["shot_count_proxy"] == 1
