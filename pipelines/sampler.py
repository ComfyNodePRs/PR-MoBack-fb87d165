"""Deterministic four-step LightX2V flow sampler.

Protocol: ModelTC/LightX2V lightx2v/models/schedulers/wan/step_distill/scheduler.py.
The published [1000,750,500,250] are indices BEFORE shift, not model timesteps.
"""

import torch


class LightX2VFourStep:
    def __init__(self, device, shift=5.0):
        grid = torch.linspace(1, 0, 1001)[:-1]
        grid = shift * grid / (1 + (shift - 1) * grid)
        self.sigmas = grid[torch.tensor([0, 250, 500, 750])]
        self.timesteps = (self.sigmas * 1000).to(device)
        self.index = 0

    def step(self, velocity, timestep, sample, return_dict=False):
        if return_dict:
            raise ValueError("This evaluation sampler returns a tuple")
        i = self.index
        if i >= 4 or float(timestep) != float(self.timesteps[i]):
            raise ValueError("Four-step sampler called out of order")
        clean = sample.float() - self.sigmas[i].item() * velocity.float()
        result = clean + self.sigmas[i + 1].item() * velocity.float() if i < 3 else clean
        self.index += 1
        return (result.to(sample.dtype),)
