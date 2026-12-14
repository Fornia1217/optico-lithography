"""Mask-domain and differentiable lithography objectives."""

import torch
from torch import nn
from torch.nn import functional as F


def _directional_tv(mask, reduction, weights=None):
    if reduction == "mean":
        total = mask.sum() * 0
    elif reduction == "none":
        total = mask.flatten(1).sum(dim=1) * 0
    else:
        raise ValueError(f"Unknown TV reduction: {reduction!r}")

    if mask.shape[-2] > 1:
        vertical = (mask[..., 1:, :] - mask[..., :-1, :]).abs()
        if weights is not None:
            vertical = vertical * (0.5 * (weights[..., 1:, :] + weights[..., :-1, :]))
        total = total + (vertical.mean() if reduction == "mean" else vertical.flatten(1).mean(dim=1))
    if mask.shape[-1] > 1:
        horizontal = (mask[..., :, 1:] - mask[..., :, :-1]).abs()
        if weights is not None:
            horizontal = horizontal * (0.5 * (weights[..., :, 1:] + weights[..., :, :-1]))
        total = total + (horizontal.mean() if reduction == "mean" else horizontal.flatten(1).mean(dim=1))
    return total


class TVLoss(nn.Module):
    """Anisotropic total variation with a pixel mean per direction."""

    def forward(self, mask, *, reduction="mean"):
        return _directional_tv(mask, reduction)


@torch.no_grad()
def build_edge_tv_weight_map(
    guide, *, threshold=0.5, flat_weight=1.10, edge_weight=0.30, corner_weight=0.10,
    edge_radius=2, corner_radius=3,
):
    if guide.ndim != 4 or guide.shape[1] != 1:
        raise ValueError("The EdgeTV guide must have shape [B, 1, H, W].")
    if any(type(radius) is not int or radius < 0 for radius in (edge_radius, corner_radius)):
        raise ValueError("EdgeTV radii must be nonnegative integers.")
    binary = (guide.float() > threshold).float()
    dilated = F.max_pool2d(binary, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-binary, 3, stride=1, padding=1)
    edges = (dilated - eroded > 0.5).float()

    padded = F.pad(binary, (1, 1, 1, 1))
    a, b = padded[..., :-1, :-1], padded[..., :-1, 1:]
    c, d = padded[..., 1:, :-1], padded[..., 1:, 1:]
    population = a + b + c + d
    diagonal = ((a * d + b * c) > 0) & (population == 2)
    vertices = ((population == 1) | (population == 3) | diagonal).float()
    corners = F.max_pool2d(vertices, 2, stride=1)

    edge_band = F.max_pool2d(edges, 2 * edge_radius + 1, stride=1, padding=edge_radius).bool()
    corner_band = F.max_pool2d(corners, 2 * corner_radius + 1, stride=1, padding=corner_radius).bool()
    return torch.where(corner_band, corner_weight, torch.where(edge_band, edge_weight, flat_weight))


class EdgeTVLoss(nn.Module):
    """Anisotropic TV with fixed target-derived weights at difference midpoints."""

    def __init__(self, **edge_tv_kwargs):
        super().__init__()
        self.edge_tv_kwargs = edge_tv_kwargs

    def forward(self, mask, guide, *, reduction="mean"):
        if guide is None or mask.shape != guide.shape or mask.device != guide.device:
            raise ValueError("EdgeTV requires a guide matching the mask shape and device.")
        weights = build_edge_tv_weight_map(guide, **self.edge_tv_kwargs).to(mask.dtype)
        return _directional_tv(mask, reduction, weights)


def resize(tensor, size, mode):
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(tensor, size=size, mode=mode, **kwargs)


class PhysicsLoss(nn.Module):
    def __init__(
        self, simulator, grid_size, tv_weight, *, simulation_batch_size=None,
        tv_mode="uniform", edge_tv_kwargs=None,
    ):
        super().__init__()
        self.simulator = simulator
        self.grid_size = tuple(grid_size)
        self.tv_weight = tv_weight
        self.simulation_batch_size = simulation_batch_size
        self.tv_mode = tv_mode
        if tv_mode == "uniform":
            self.tv = TVLoss()
        elif tv_mode == "edge_adaptive":
            self.tv = EdgeTVLoss(**(edge_tv_kwargs or {}))
        else:
            raise ValueError(f"Unknown TV mode: {tv_mode!r}")

    def forward(self, mask, target, *, guide=None, sample_weights=None):
        with torch.autocast(mask.device.type, enabled=False):
            mask = mask.float()
            chunk_size = self.simulation_batch_size or len(mask)
            if sample_weights is not None:
                if sample_weights.shape != (len(mask),) or sample_weights.is_complex():
                    raise ValueError("Sample weights must have shape [B] and be real.")
                sample_weights = sample_weights.to(mask)
                if not (torch.isfinite(sample_weights) & (sample_weights > 0)).all().item():
                    raise ValueError("Sample weights must be positive and finite.")
            pairs = (
                (self.simulator.nominal(resize(part, self.grid_size, "bilinear")),
                 resize(goal.float(), self.grid_size, "nearest"), len(part))
                for part, goal in zip(mask.split(chunk_size), target.split(chunk_size))
            )
            if self.tv_mode == "uniform" and sample_weights is None:
                # Preserve the original floating-point reduction order for E0–E4.
                image_loss = sum(F.mse_loss(pred, goal) * (size / len(mask)) for pred, goal, size in pairs)
                variation = self.tv(mask) if self.tv_weight else torch.zeros_like(image_loss)
                return image_loss + self.tv_weight * variation, image_loss, variation

            parts = []
            for pred, goal, size in pairs:
                # Reduce all non-batch dimensions, retaining one loss per layout.
                pixel_loss = F.mse_loss(pred, goal, reduction="none")
                parts.append(pixel_loss.reshape(size, -1).mean(dim=1))
            image = torch.cat(parts)
            if not self.tv_weight:
                variation = torch.zeros_like(image)
            elif self.tv_mode == "edge_adaptive":
                variation = self.tv(mask, guide, reduction="none")
            else:
                variation = self.tv(mask, reduction="none")
            total = image + self.tv_weight * variation
            if sample_weights is not None:
                total = total * sample_weights
            return total.mean(), image.mean(), variation.mean()
