"""Shared encoder–decoder and real/complex MetaNeXt bottlenecks."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from src.models.op_kernel import OPComplexConv2d, complex_multiply, gamma_discrete


class MetaNeXtBlock(nn.Module):
    def __init__(self, channels, hidden, kernel_size, norm):
        super().__init__()
        if norm == "batch_norm":
            self.norm = nn.BatchNorm2d(channels)
        elif norm == "layer_norm":
            self.norm = nn.LayerNorm(channels)
        else:
            raise ValueError(f"Unsupported backbone normalization: {norm}")
        self.w1 = nn.Conv2d(channels, hidden, 1)
        self.w2 = nn.Conv2d(channels, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, kernel_size, groups=hidden, padding=kernel_size // 2)
        self.w3 = nn.Conv2d(hidden, channels, 1)

    def forward(self, real):
        normalized = (self.norm(real.movedim(1, -1)).movedim(-1, 1)
                      if isinstance(self.norm, nn.LayerNorm) else self.norm(real))
        gated = self.depthwise(self.w1(normalized)) * F.gelu(self.w2(normalized))
        return self.w3(gated) + real


class ComplexConv1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.real = nn.Conv2d(channels, channels, 1)
        self.imag = nn.Conv2d(channels, channels, 1)

    def forward(self, real):
        with torch.autocast(real.device.type, enabled=False):
            return self.real(real.float()), self.imag(real.float())


class OptiCoBlock(nn.Module):
    def __init__(self, channels, hidden, backbone, op_options, *, op_enabled, cc_enabled,
                 mc_enabled, imaginary_residual=False):
        super().__init__()
        self.backbone = MetaNeXtBlock(channels, hidden, backbone["depthwise_kernel_size"], backbone["norm"])
        self.cc = ComplexConv1D(channels) if cc_enabled else None
        self.op = OPComplexConv2d(channels, **op_options) if op_enabled else None
        self.mc_enabled = mc_enabled
        self.imaginary_residual = imaginary_residual
        fixed_mc = None
        if mc_enabled and not op_enabled and cc_enabled:
            lengths = {key: op_options[key] for key in (
                "wavelength_nm", "kernel_grid_spacing_nm", "propagation_distance_nm"
            )}
            fixed_mc = torch.view_as_real(gamma_discrete(**lengths))
        self.register_buffer("fixed_mc", fixed_mc)


    def forward(self, features):
        real, imaginary = features
        back = self.backbone(real)
        if self.op is None and self.cc is None:
            return back, imaginary if self.imaginary_residual else torch.zeros_like(back)
        with torch.autocast(back.device.type, enabled=False):
            if self.op is None:
                phase = self.cc(back)
            elif self.cc is None:
                phase = self.op(features)
            else:
                phase = complex_multiply(self.cc(back), self.op(features))
            if self.mc_enabled:
                phase = (self.op.multiply_constants(phase) if self.op is not None
                         else complex_multiply(phase, tuple(self.fixed_mc.float().unbind())))
            return back.float() + phase[0], imaginary.float() + phase[1] if self.imaginary_residual else phase[1]


def _conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                         nn.BatchNorm2d(out_channels), nn.GELU())


class OptiCoNet(nn.Module):
    def __init__(self, settings, experiment):
        super().__init__()
        first, second, third = settings["encoder_channels"]
        backbone = settings["backbone"]
        hidden = int(third * backbone["expansion_ratio"])
        op_options = {key: value for key, value in settings["op"].items() if key != "enabled"}
        op_enabled = settings["op"]["enabled"]
        cc_enabled, mc_enabled = settings["cc_enabled"], settings["mc_enabled"]
        if experiment == "E1":
            # Match the corresponding fully enabled block by adding active MLP channels.
            with torch.random.fork_rng(devices=[]):
                phase_params = sum(p.numel() for p in OPComplexConv2d(third, **op_options).parameters())
            phase_params += 2 * third * (third + 1)
            hidden += round(phase_params / (3 * third + backbone["depthwise_kernel_size"] ** 2 + 3))
            op_enabled = cc_enabled = mc_enabled = False
        elif experiment == "E4":
            override = settings.get("e4", {"kernel": "greens"})
            op_options = op_options | override
        self.hidden_channels = hidden
        self.encoder = nn.Sequential(_conv(1, first, 2), _conv(first, second, 2), _conv(second, third, 2))
        stages = [(third, second), (second, first), (first, first)]
        self.decoder = nn.Sequential(*[
            nn.Sequential(nn.ConvTranspose2d(a, b, 4, stride=2, padding=1),
                          nn.BatchNorm2d(b), nn.GELU(), _conv(b, b)) for a, b in stages
        ], nn.Conv2d(first, 1, 3, padding=1), nn.Sigmoid())
        self.blocks = nn.ModuleList([
            OptiCoBlock(third, hidden, backbone, op_options, op_enabled=op_enabled, cc_enabled=cc_enabled,
                        mc_enabled=mc_enabled, imaginary_residual=settings["imaginary_residual"])
            for _ in range(settings["bottleneck_blocks"])
        ])
        if settings["decoder_projection"] not in ("real", "magnitude"):
            raise ValueError("decoder_projection must be real or magnitude.")
        self.projection = settings["decoder_projection"]

    def forward(self, target):
        if target.ndim != 4 or target.shape[1] != 1 or any(length % 8 for length in target.shape[-2:]):
            raise ValueError("OptiCo input must be [B,1,H,W] with H and W divisible by 8.")
        real = self.encoder(target)
        features = real, torch.zeros_like(real)
        for block in self.blocks:
            features = block(features)
        encoded = features[0]
        if self.projection == "magnitude":
            encoded = torch.linalg.vector_norm(torch.stack(features), dim=0)
        return self.decoder(encoded)

    @property
    def first_op(self):
        return next((block.op for block in self.blocks if block.op is not None), None)


@contextmanager
def capture_bottleneck(model):
    """Yield a layer-indexed list of detached real/imaginary bottleneck activations."""
    captured = []

    def collect(_module, _inputs, output):
        values = output if isinstance(output, tuple) else (output,)
        captured.append(tuple(value.detach().float().cpu() for value in values))

    handles = [block.register_forward_hook(collect) for block in model.blocks]
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()
