"""Model construction and the official LithoBench CFNONet adapter."""

import torch

from src.models._lithobench_cfno import CFNONet
from src.models.optico_net import OptiCoNet
from src.evaluation.lithosim_wrapper import probe_fft
from src.project_config import BASE_EXPERIMENTS, INNOVATION_EXPERIMENTS


class CFNOBaseline(CFNONet):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = tuple(input_size)
        if self.input_size not in ((256, 256), (1024, 1024)):
            raise ValueError("CFNONet supports 256×256 and 1024×1024 inputs.")
        self.spectral_blocks = (self.cfno0, self.cfno1, self.cfno2)
        for block in self.spectral_blocks:
            block.size = tuple(length // 8 for length in self.input_size)
        self._fft_supported = {}

    @property
    def blocks(self):
        return (self.branch,)

    @property
    def first_op(self):
        return None

    def forward(self, x):
        if tuple(x.shape[-2:]) != self.input_size:
            raise ValueError(f"Expected CFNONet input size {self.input_size}.")
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            if x.device.type != "mps":
                return super().forward(x)
            if x.device not in self._fft_supported:
                self._fft_supported[x.device] = probe_fft(x.device).supported
            if self._fft_supported[x.device]:
                return super().forward(x)
            branches = []
            for block in self.spectral_blocks:
                state = {name: value.to("cpu") for name, value in
                         (*block.named_parameters(), *block.named_buffers())}
                branches.append(torch.func.functional_call(block, state, (x.to("cpu"),)).to(x.device))
                if self.training:
                    with torch.no_grad():
                        for name, buffer in block.named_buffers():
                            buffer.copy_(state[name])
            return self.tail(torch.cat([*branches, self.branch(x)], dim=1))


def build_model(config, experiment=None):
    experiment = experiment or config["experiment"]
    if experiment == "E0":
        return CFNOBaseline(config["data"]["input_size"])
    if experiment in INNOVATION_EXPERIMENTS:
        experiment = "E2"
    if experiment in BASE_EXPERIMENTS:
        return OptiCoNet(config["model"], experiment)
    raise ValueError(f"Unknown experiment {experiment!r}.")


def trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
