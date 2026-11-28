"""The player network: sees 4 stacked 84x84 frames and its own hands (the move it made last,
how long it has held A), and picks one of the button combinations.

A small actor-critic CNN (the classic Atari layout) with the hands joined in after the
pictures: the "actor" head scores each action, the "critic" head guesses how much reward is
still to come.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .preprocess import ACTIONS, HELD_SIZE, SIZE, STACK

# Bumped whenever the network's shape changes; an older checkpoint can't be loaded into it.
MODEL_VERSION = 2


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")  # the Mac's GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _init(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, n_actions: int = len(ACTIONS)):
        super().__init__()
        self.eyes = nn.Sequential(
            _init(nn.Conv2d(STACK, 32, 8, stride=4)),
            nn.ReLU(),
            _init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            _init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.body = nn.Sequential(_init(nn.Linear(64 * 7 * 7 + HELD_SIZE, 512)), nn.ReLU())
        self.actor = _init(nn.Linear(512, n_actions), gain=0.01)
        self.critic = _init(nn.Linear(512, 1), gain=1.0)
        assert SIZE == 84  # the 7x7 above follows from 84x84 input

    def forward(self, frames: torch.Tensor, held: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen = self.eyes(frames.float() / 255.0)
        h = self.body(torch.cat([seen, held.float()], dim=1))
        return self.actor(h), self.critic(h).squeeze(-1)

    def act(self, frames: torch.Tensor, held: torch.Tensor):
        logits, value = self(frames, held)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, frames: torch.Tensor, held: torch.Tensor, actions: torch.Tensor):
        logits, value = self(frames, held)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value
