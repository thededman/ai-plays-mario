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

from .preprocess import ACTIONS, HELD_SIZE, SIZE, STACK, V2_ACTIONS, V3_ACTIONS

# Bumped whenever the network's shape changes; an older checkpoint can't be loaded into it.
MODEL_VERSION = 4  # 4: thirteen moves (+ fireball, #78); 3: twelve (back up, jump left, duck, climb); 2: seven
MOVES_IN = {2: V2_ACTIONS, 3: V3_ACTIONS}  # older versions: how many moves they had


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


# Each move added since v2 starts as a copy of an older one: jump-left, run-left and
# run-jump-left from LEFT; DOWN, UP and the fireball from NOOP.
STARTS_AS = {7: 6, 8: 6, 9: 6, 10: 0, 11: 0, 12: 0}


def grow(old: dict, old_moves: int) -> dict:
    """Turn a network with `old_moves` moves into today's (len(ACTIONS)) without losing what it
    learnt.

    Everything it knew keeps its weights. Two parts change shape:
    - its hands input (the last move, one-hot, then how long A is held) grows: the old columns
      keep their places, the new moves' columns start at zero;
    - its move scores grow: each new move starts as a copy of an older one (STARTS_AS), a little
      less likely than the one it copies, so it gets tried without upsetting what already works."""
    new = ActorCritic().state_dict()
    out = {k: v.clone() for k, v in old.items() if k in new and v.shape == new[k].shape}

    w_old = old["body.0.weight"]  # (512, 3136 + old_moves + 1)
    n_eyes = w_old.shape[1] - (old_moves + 1)
    w = torch.zeros_like(new["body.0.weight"])
    w[:, :n_eyes] = w_old[:, :n_eyes]
    w[:, n_eyes : n_eyes + old_moves] = w_old[:, n_eyes : n_eyes + old_moves]
    w[:, -1] = w_old[:, -1]  # how long A is held
    out["body.0.weight"] = w
    out["body.0.bias"] = old["body.0.bias"].clone()

    aw, ab = old["actor.weight"], old["actor.bias"]
    w = torch.zeros_like(new["actor.weight"])
    b = torch.zeros_like(new["actor.bias"])
    w[:old_moves], b[:old_moves] = aw, ab
    for new_i in range(old_moves, len(ACTIONS)):
        src = STARTS_AS[new_i]
        w[new_i] = aw[src]
        b[new_i] = ab[src] - 1.5  # about a fifth as likely as the move it copies, to begin with
    out["actor.weight"], out["actor.bias"] = w, b
    return out


def grow_v2(old: dict) -> dict:
    """A v2 network (7 moves) grown to today's."""
    return grow(old, V2_ACTIONS)
