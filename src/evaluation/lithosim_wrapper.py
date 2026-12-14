"""Device-aware LithoBench simulation and evaluation for a single mask."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.project_config import load_config, resolve_paths


@dataclass(frozen=True)
class FFTProbe:
    device: str
    complex64: bool
    fft2: bool
    backward: bool
    error: str | None = None

    @property
    def supported(self):
        return self.complex64 and self.fft2 and self.backward


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def probe_fft(device):
    device = torch.device(device)
    complex64 = fft2 = backward = False
    try:
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch reports MPS unavailable")
        with torch.enable_grad():
            real = torch.ones((8, 8), dtype=torch.float32, device=device, requires_grad=True)
            complex_tensor = torch.complex(real, real)
            complex64 = complex_tensor.dtype == torch.complex64
            result = torch.fft.ifft2(torch.fft.fft2(complex_tensor)).real
            fft2 = torch.allclose(result, real)
            gradient, = torch.autograd.grad(result.square().sum(), real)
            backward = torch.allclose(gradient, 2 * real)
    except (RuntimeError, NotImplementedError) as exc:
        return FFTProbe(str(device), complex64, fft2, backward, str(exc))
    return FFTProbe(str(device), complex64, fft2, backward)


def upstream_module(repo, name):
    """Load a module from the configured checkout independently of the CWD."""
    repo = Path(repo).resolve()
    if not (repo / "pylitho" / "exact.py").is_file():
        raise FileNotFoundError(f"LithoBench checkout not found at {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    module = import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(repo):
        raise ImportError(f"{name} was loaded from a different LithoBench checkout")
    return module


class LithoSim(nn.Module):
    """Wrap upstream pylitho.exact.LithoSim without detaching its output."""

    def __init__(self, config=None, *, device=None):
        super().__init__()
        config = load_config() if config is None else config
        self.repo = resolve_paths(config)["lithobench_root"]
        self.device = select_device() if device is None else torch.device(device)
        self.fft_probe = probe_fft(self.device)
        self.cpu_fallback = self.device.type == "mps" and not self.fft_probe.supported
        self.compute_device = torch.device("cpu") if self.cpu_fallback else self.device
        if not self.fft_probe.supported and not self.cpu_fallback:
            raise RuntimeError(f"complex64 FFT unavailable on {self.device}: {self.fft_probe.error}")

        exact = upstream_module(self.repo, "pylitho.exact")
        upstream_config = config["training"]["stage2"]["lithosim_config"]
        settings = exact.common.parseConfig(str(self.repo / upstream_config))
        settings["KernelDir"] = str((self.repo / settings["KernelDir"]).resolve())
        self.simulator = exact.LithoSim(settings)
        self._exact_apply = exact._LithoSim.apply
        # Kernel is an upstream plain class, so nn.Module.to() cannot move it.
        for kernel in self.simulator._kernels.values():
            kernel._kernels = kernel.kernels.to(self.compute_device)
            kernel._scales = kernel.scales.to(self.compute_device)
        self.minimum_size = self.simulator._kernels["focus"].kernels.shape[-2:]

    def _continuous_mask(self, mask):
        if mask.ndim not in (2, 3, 4) or (mask.ndim == 4 and mask.shape[1] != 1):
            raise ValueError("Expected [H,W], [B,H,W] or [B,1,H,W] mask.")
        if not mask.is_floating_point():
            raise TypeError("LithoSim expects a floating-point mask.")
        if any(length < minimum for length, minimum in zip(mask.shape[-2:], self.minimum_size)):
            raise ValueError(f"LithoSim grid must be at least {tuple(self.minimum_size)}.")
        continuous = mask.squeeze(1) if mask.ndim == 4 else mask
        return continuous.to(device=self.compute_device, dtype=torch.float32)

    @staticmethod
    def _restore(image, mask):
        return (image.unsqueeze(1) if mask.ndim == 4 else image).to(mask.device)

    def forward(self, mask):
        with torch.autocast(self.compute_device.type, enabled=False):
            printed = self.simulator(self._continuous_mask(mask))
        return tuple(self._restore(image, mask) for image in printed)

    def nominal(self, mask):
        """Only evaluate the nominal corner using the upstream custom backward."""
        with torch.autocast(self.compute_device.type, enabled=False):
            settings = self.simulator._config
            focus = self.simulator._kernels["focus"]
            conjugate = self.simulator._kernels["CT focus"]
            count = settings["KernelNum"]
            aerial = self._exact_apply(
                self._continuous_mask(mask), settings["DoseNom"], focus.kernels, focus.scales, count,
                conjugate.kernels, conjugate.scales, count, focus.kernels, focus.scales, count,
            )
            printed = torch.sigmoid(settings["PrintSteepness"] * (aerial - settings["TargetDensity"]))
        return self._restore(printed, mask)


def binary_mask(mask, size=(2048, 2048)):
    if mask.ndim != 2:
        raise ValueError("Expected a single 2-D mask for evaluation.")
    enlarged = F.interpolate(mask[None, None].float(), size=size, mode="bilinear", align_corners=False)
    return (enlarged[0, 0] > 0.5).float()


def _epe_counts(nominal, target):
    """Apply LithoBench's 15 px tolerance and 40 px edge sampling on CPU."""
    # The foreground boundary is the 8-neighbor morphological perimeter.
    eroded = cv2.erode(target.astype(np.uint8), np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
    boundary = target & (eroded == 0)
    inner = outer = 0
    # Scan edges along rows, then repeat for the transposed image.
    for edges, desired, printed in ((boundary, target, nominal),
                                    (boundary.T, target.T, nominal.T)):
        # Padding gives boundary-touching targets the same exterior background.
        framed, design, resist = (np.pad(image, 15) for image in (edges, desired, printed))
        edges = framed & ~(np.roll(framed, 1, axis=1) & np.roll(framed, -1, axis=1))
        cols, rows = np.nonzero(edges.T)
        if not rows.size:
            continue
        # Preserve upstream ordering and its contiguous row-run detection.
        cuts = np.flatnonzero(np.diff(rows) != 1) + 1
        starts = np.r_[0, cuts]
        stops = np.r_[cuts - 1, rows.size - 1]
        for start, stop in zip(starts, stops):
            row_begin, row_end = rows[start], rows[stop]
            center = (row_begin + row_end) // 2
            col = (cols[start] + cols[stop]) // 2
            samples = [center]
            if row_end - row_begin > 80:
                col = cols[start]
                samples = np.union1d(np.arange(row_begin + 40, center + 1, 40),
                                     np.arange(row_end - 40, center, -40))
            if design[samples[0], col + 1] == design[samples[0], col - 1]:
                continue
            direction = 15 if design[samples[0], col + 1] else -15
            inner += int(np.count_nonzero(~resist[samples, col + direction]))
            outer += int(np.count_nonzero(resist[samples, col - direction]))
    return inner, outer


def _rectangle_proxy(mask):
    """Count maximal vertical runs of identical contiguous row intervals."""
    previous = set()
    rectangles = 0
    for row in mask:
        edges = np.flatnonzero(np.diff(np.r_[False, row != 0, False]))
        current = set(zip(edges[::2], edges[1::2]))
        rectangles += len(current - previous)
        previous = current
    return rectangles


def _native_shots(image):
    from adabox import proc

    count, labels, _, _ = cv2.connectedComponentsWithStats(image)
    shots = 0
    for label in range(1, count):
        points = np.argwhere(labels == label)
        if (np.ptp(points, axis=0) == 0).any():
            shots += 1
        else:
            rectangles, _ = proc.decompose(
                np.column_stack((points, np.zeros(len(points), dtype=int))), 4
            )
            shots += len(rectangles)
    return shots


def _shots(mask, native_backend=True, shot_seed=None):
    # Upstream shots() takes the same 2048 mask then samples to 256 nearest.
    size = (256, 256)
    shot_grid = F.interpolate(mask[None, None], size=size, mode="nearest")[0, 0]
    image = shot_grid.cpu().numpy().astype(np.uint8)
    result = {"shot_count": None, "shot_count_proxy": None, "shot_grid_size": size}
    if native_backend:
        rng = np.random.get_state()
        try:
            if shot_seed is not None:
                np.random.seed(shot_seed)
            result["shot_count"] = _native_shots(image)
        except (ImportError, OSError, IndexError) as exc:
            # Legacy adaptive-boxes can raise IndexError with scipy.stats.mode.
            result["shot_backend_error"] = f"{type(exc).__name__}: {exc}"
        else:
            return result | {"shot_method": "adaptive-boxes"}
        finally:
            np.random.set_state(rng)
    return result | {
        "shot_count_proxy": _rectangle_proxy(image),
        "shot_method": "python_rectangle_proxy",
    }


@torch.no_grad()
def eval_raw(mask, target, simulator, *, count_shots=False, native_shots=True,
             prepared_binary=False, return_images=False, shot_seed=None):
    """Evaluate one pair at 2048 px, with optional 256 px Shot Count."""
    if tuple(target.shape) != (2048, 2048):
        raise ValueError("Evaluation target must use the native 2048×2048 grid.")
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("Evaluation target must be binary.")
    if prepared_binary:
        if mask.shape != target.shape or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Prepared mask must be binary and use the native evaluation grid.")
        prepared = mask.to(simulator.device, dtype=torch.float32)
    else:
        prepared = binary_mask(mask.to(simulator.device))
    nominal, maximum, minimum = (image >= 0.5 for image in simulator(prepared))
    target = target.to(nominal.device, dtype=torch.bool)
    l2 = torch.count_nonzero(nominal != target).item()
    pvb = torch.count_nonzero(maximum != minimum).item()
    epe_in, epe_out = _epe_counts(nominal.cpu().numpy(), target.cpu().numpy())
    metrics = {"l2": l2, "pvb": pvb, "epe_in": epe_in, "epe_out": epe_out, "epe": epe_in + epe_out}
    if count_shots:
        metrics.update(_shots(prepared, native_shots, shot_seed))
    if return_images:
        return metrics, prepared, nominal
    return metrics
