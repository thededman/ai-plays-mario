"""The player network: sees 4 stacked 84x84 frames, its own hands (the move it made last,
how long it has held A) and the nearest enemies (where they are, how they move: #93), and picks
one of the button combinations.

A small actor-critic CNN (the classic Atari layout) with the hands and the danger joined in
after the pictures: the "actor" head scores each action, the "critic" head guesses how much reward is
still to come, and the "curious" head how much curiosity (#112): new screens still to see.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .preprocess import ACTIONS, SENSES_SIZE, SIZE, STACK, V2_ACTIONS, V3_ACTIONS

# Bumped whenever the network's shape changes; an older checkpoint can't be loaded into it.
# 6: + the curiosity value (#112); 5: + the danger sense (#93); 4: thirteen moves (+ fireball, #78); 3: twelve (back up, jump left,
# duck, climb); 2: seven.
MODEL_VERSION = 6
MOVES_IN = {2: V2_ACTIONS, 3: V3_ACTIONS, 4: len(ACTIONS), 5: len(ACTIONS)}  # older versions: how many moves they had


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
        self.body = nn.Sequential(_init(nn.Linear(64 * 7 * 7 + SENSES_SIZE, 512)), nn.ReLU())
        self.actor = _init(nn.Linear(512, n_actions), gain=0.01)
        self.critic = _init(nn.Linear(512, 1), gain=1.0)
        # Curiosity's own value (#112), apart from the game's: it doesn't end when a try does. It
        # starts at zero, so a grown network plays and values the game exactly as before.
        self.curious = nn.Linear(512, 1)
        nn.init.zeros_(self.curious.weight)
        nn.init.zeros_(self.curious.bias)
        assert SIZE == 84  # the 7x7 above follows from 84x84 input

    def _body(self, frames: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
        seen = self.eyes(frames.float() / 255.0)
        return self.body(torch.cat([seen, held.float()], dim=1))

    def forward(self, frames: torch.Tensor, held: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._body(frames, held)
        return self.actor(h), self.critic(h).squeeze(-1)

    def forward_all(self, frames: torch.Tensor, held: torch.Tensor):
        """Move scores, the game's value, and curiosity's value (#112)."""
        h = self._body(frames, held)
        return self.actor(h), self.critic(h).squeeze(-1), self.curious(h).squeeze(-1)

    def act(self, frames: torch.Tensor, held: torch.Tensor):
        logits, value = self(frames, held)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, frames: torch.Tensor, held: torch.Tensor, actions: torch.Tensor):
        logits, value, curious = self.forward_all(frames, held)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value, curious


# Each move added since v2 starts as a copy of an older one: jump-left, run-left and
# run-jump-left from LEFT; DOWN, UP and the fireball from NOOP.
STARTS_AS = {7: 6, 8: 6, 9: 6, 10: 0, 11: 0, 12: 0}


def grow(old: dict, old_moves: int) -> dict:
    """Turn a network with `old_moves` moves and no danger sense (v4 and before) into today's
    without losing what it learnt.

    Everything it knew keeps its weights. Two parts change shape:
    - its inputs after the pictures (the last move, one-hot, then how long A is held, then the
      danger sense) grow: the old columns keep their meaning, the new moves' columns and the
      danger's start at zero, so it plays exactly as before until it learns to use them (#93);
    - its move scores grow: each new move starts as a copy of an older one (STARTS_AS), a little
      less likely than the one it copies, so it gets tried without upsetting what already works."""
    new = ActorCritic().state_dict()
    out = {k: v.clone() for k, v in old.items() if k in new and v.shape == new[k].shape}

    w_old = old["body.0.weight"]  # (512, 3136 + old_moves + 1)
    n_eyes = w_old.shape[1] - (old_moves + 1)
    w = torch.zeros_like(new["body.0.weight"])
    w[:, :n_eyes] = w_old[:, :n_eyes]
    w[:, n_eyes : n_eyes + old_moves] = w_old[:, n_eyes : n_eyes + old_moves]
    w[:, n_eyes + len(ACTIONS)] = w_old[:, n_eyes + old_moves]  # how long A is held
    # (the danger's columns, after it, start at zero)
    out["body.0.weight"] = w
    out["body.0.bias"] = old["body.0.bias"].clone()

    aw, ab = old["actor.weight"], old["actor.bias"]
    w = torch.zeros_like(new["actor.weight"])
    b = torch.zeros_like(new["actor.bias"])
    w[:old_moves], b[:old_moves] = aw, ab
    for new_i in range(old_moves, len(ACTIONS)):  # (none from v4: it had them all)
        src = STARTS_AS[new_i]
        w[new_i] = aw[src]
        b[new_i] = ab[src] - 1.5  # about a fifth as likely as the move it copies, to begin with
    out["actor.weight"], out["actor.bias"] = w, b
    return add_curious(out)


def keep_optimizer(old: dict | None, model: nn.Module) -> dict | None:
    """A v5 optimizer's memory, carried over to the v6 network (#112). Curiosity's head comes last
    in the network's parameters, so every older part keeps its place and its memory, and the new
    head starts with none. (Started from scratch, the optimizer's first steps are big and rough:
    in a 45-minute test that alone may have cost 2-2 several points.)"""
    if not old or len(old.get("param_groups", [])) != 1:
        return None
    names = [n for n, _ in model.named_parameters()]
    if names[-2:] != ["curious.weight", "curious.bias"]:
        return None
    out = {"state": dict(old["state"]), "param_groups": [dict(old["param_groups"][0])]}
    if len(out["param_groups"][0]["params"]) != len(names) - 2:
        return None
    out["param_groups"][0]["params"] = list(range(len(names)))
    return out


def add_curious(old: dict) -> dict:
    """A v5 network (or one grown to v5's layout) with curiosity's value added, at zero (#112):
    everything else is kept as it is."""
    new = ActorCritic().state_dict()
    out = {k: v.clone() for k, v in old.items()}
    for k in ("curious.weight", "curious.bias"):
        out.setdefault(k, torch.zeros_like(new[k]))
    return out


def grow_v2(old: dict) -> dict:
    """A v2 network (7 moves) grown to today's."""
    return grow(old, V2_ACTIONS)
