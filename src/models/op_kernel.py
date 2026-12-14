"""Discrete Rayleigh–Sommerfeld kernels and FP32 complex depthwise convolution."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _lengths(wavelength, spacing, distance, unit):
    scale = {"nm": 1.0, "um": 1000.0, "µm": 1000.0}[unit]
    # Convert Python values before rounding to FP32 to give identical nm/um grids.
    distance = torch.as_tensor(distance * scale, dtype=torch.float32)
    wavelength = torch.as_tensor(wavelength * scale, dtype=torch.float32, device=distance.device)
    spacing = torch.as_tensor(spacing * scale, dtype=torch.float32, device=distance.device)
    return wavelength, spacing, distance


def _phase_components(size, wavelength, spacing, distance, kernel):
    if size < 1 or size % 2 == 0:
        raise ValueError("OP kernel size must be positive and odd")
    axis = (torch.arange(size, dtype=torch.float32, device=distance.device) - (size - 1) / 2) * spacing
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    squared_radius = x.square() + y.square()
    distance = distance[..., None, None]
    k = 2 * math.pi / wavelength
    if kernel == "fresnel":
        phase = (k / (2 * distance)) * squared_radius
        return phase.cos(), phase.sin()
    if kernel == "none":
        ideal = distance * 0 + torch.ones_like(squared_radius)
        return ideal, torch.zeros_like(ideal)
    if kernel not in ("greens", "helmholtz"):
        raise ValueError(f"Unsupported OP kernel: {kernel}")
    radius = torch.sqrt(squared_radius + distance.square())
    # Factoring out exp(ikz) and 1/z leaves the common Fresnel MC.
    phase = k * squared_radius / (radius + distance)
    amplitude = (distance / radius).square()
    real, imag = amplitude * phase.cos(), amplitude * phase.sin()
    if kernel == "helmholtz":
        correction = 1 / (k * radius)
        real, imag = real - correction * imag, imag + correction * real
    return real, imag


def create_Q_kernel(N=11, wavelength_nm=193.0, kernel_grid_spacing_nm=64.0,
                    propagation_distance_nm=265.0, *, kernel="fresnel", unit="nm"):
    """Return complex64 Q on the device of z (scalar or per-channel tensor)."""
    lengths = _lengths(wavelength_nm, kernel_grid_spacing_nm, propagation_distance_nm, unit)
    with torch.autocast(lengths[-1].device.type, enabled=False):
        real, imag = _phase_components(N, *lengths, kernel)
        return torch.complex(real, imag)


def _mc_components(wavelength, spacing, distance):
    phase = 2 * math.pi * distance / wavelength
    amplitude = spacing.square() / (wavelength * distance)
    return amplitude * phase.sin(), -amplitude * phase.cos()


def gamma_discrete(wavelength_nm=193.0, kernel_grid_spacing_nm=64.0,
                   propagation_distance_nm=265.0, *, unit="nm"):
    """Return dx² exp(ikz)/(iλz), a dimensionless complex64 factor."""
    lengths = _lengths(wavelength_nm, kernel_grid_spacing_nm, propagation_distance_nm, unit)
    with torch.autocast(lengths[-1].device.type, enabled=False):
        return torch.complex(*_mc_components(*lengths))


def complex_multiply(left, right):
    a, b = left
    c, d = right
    return a * c - b * d, a * d + b * c


class OPComplexConv2d(nn.Module):
    def __init__(self, channels, *, kernel_size=11, wavelength_nm=193.0,
                 kernel_grid_spacing_nm=64.0, propagation_distance_nm=265.0,
                 kernel="fresnel", weight_mode="standard_depthwise",
                 wavefront="learnable_per_channel"):
        super().__init__()
        self.channels, self.kernel_size = channels, kernel_size
        self.kernel, self.weight_mode = kernel, weight_mode
        physical = (wavelength_nm, kernel_grid_spacing_nm, propagation_distance_nm)
        if any(not math.isfinite(x) or x <= 0 for x in physical):
            raise ValueError("Optical lengths must be positive and finite.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("OP kernel size must be positive and odd.")
        if wavefront not in ("fixed", "learnable_per_layer", "learnable_per_channel"):
            raise ValueError(f"Unsupported wavefront: {wavefront}")
        self.register_buffer("wavelength", torch.tensor(wavelength_nm, dtype=torch.float32))
        self.register_buffer("spacing", torch.tensor(kernel_grid_spacing_nm, dtype=torch.float32))
        self.register_buffer("initial_z", torch.tensor(propagation_distance_nm, dtype=torch.float32))
        width = channels if wavefront == "learnable_per_channel" else 1
        if weight_mode == "standard_depthwise":
            scale = 1 / (math.sqrt(2) * kernel_size)
            self.weight_real = nn.Parameter(torch.empty(channels, 1, kernel_size, kernel_size))
            self.weight_imag = nn.Parameter(torch.empty_like(self.weight_real))
            nn.init.uniform_(self.weight_real, -scale, scale)
            nn.init.uniform_(self.weight_imag, -scale, scale)
        elif weight_mode == "strict_scalar":
            self.weight_scale = nn.Parameter(torch.tensor(1 / kernel_size))
        else:
            raise ValueError(f"Unsupported OP weight mode: {weight_mode}")
        if (weight_mode == "strict_scalar" or wavefront == "fixed" or kernel == "none"):
            self.register_parameter("wavefront_offset", None)
        else:
            self.wavefront_offset = nn.Parameter(torch.zeros(width))

    def propagation_distance(self):
        if self.wavefront_offset is None:
            return self.initial_z.float().unsqueeze(0)
        return self.initial_z.float() * torch.exp(self.wavefront_offset.float().clamp(-6, 6))

    def kernel_components(self):
        return _phase_components(self.kernel_size, self.wavelength.float(), self.spacing.float(),
                                 self.propagation_distance(), self.kernel)

    def multiply_constants(self, values):
        with torch.autocast(values[0].device.type, enabled=False):
            gamma = _mc_components(self.wavelength.float(), self.spacing.float(),
                                   self.propagation_distance())
            return complex_multiply(tuple(value.float() for value in values),
                                    tuple(part[None, :, None, None] for part in gamma))

    def forward(self, values):
        real, imag = values
        with torch.autocast(real.device.type, enabled=False):
            q_real, q_imag = (part[:, None] for part in self.kernel_components())
            if self.weight_mode == "standard_depthwise":
                a, b = complex_multiply((q_real, q_imag), (self.weight_real.float(), self.weight_imag.float()))
            else:
                a = (q_real * self.weight_scale.float()).expand(self.channels, -1, -1, -1)
                b = (q_imag * self.weight_scale.float()).expand_as(a)
            kwargs = {"padding": self.kernel_size // 2, "groups": self.channels}
            real, imag = real.float(), imag.float()
            return (F.conv2d(real, a, **kwargs) - F.conv2d(imag, b, **kwargs),
                    F.conv2d(real, b, **kwargs) + F.conv2d(imag, a, **kwargs))


def save_phase_kernel(operator, path, channels=(0, 1, 2)):
    """Export wrapped phase images for the selected channels."""
    import matplotlib.pyplot as plt

    with torch.no_grad():
        real, imag = operator.kernel_components()
        phase = torch.atan2(imag, real).cpu()
    indices = [index for index in channels if index < phase.shape[0]] or [0]
    fig, axes = plt.subplots(1, len(indices), squeeze=False, figsize=(3 * len(indices), 3.1))
    for axis, index in zip(axes[0], indices):
        artist = axis.imshow(phase[index], cmap="twilight", vmin=-math.pi, vmax=math.pi,
                             interpolation="bilinear")
        axis.set_title(f"Channel {index}")
        axis.set_axis_off()
    fig.colorbar(artist, ax=axes.ravel().tolist(), label="Phase (rad)", shrink=0.7)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
