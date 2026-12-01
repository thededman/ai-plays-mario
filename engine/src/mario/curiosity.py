"""Curiosity (#112): a small reward for seeing a screen training hasn't seen before.

Random network distillation (Burda et al., 2018, "Exploration by Random Network Distillation"):

- a **target** network, random and never trained, turns each picture into 512 numbers;
- a **predictor** network learns to give the same 512 numbers for the pictures training sees;
- where the predictor is still wrong, the picture is new. How wrong it is pays a little.

The more often a screen is seen, the better the predictor knows it and the less it pays, so the
bonus fades by itself where the level is known and pulls tries towards the screens they haven't
been to: deeper water, the far side of a pipe. (The depth bonus, #90, does this only near the walls
practice has found, by x and y; exploration, #86, makes every move a little random everywhere.)

It pays only where the trainer says (the level being learned, and the hard spots of the others), so
world 1, already learned, isn't pulled off its route. How wrong the predictor is counts as a
z-score against the errors it has been making lately (up to one spread above average pays nothing), times the weight the
coach may turn up or down, and a try earns at most TRY_CAP: less than a death costs, so it never
pays to die looking.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .preprocess import SIZE

CURIOSITY_WEIGHT = 0.05  # per decision and point of newness, in the trainer's reward units (everything / scale: a death is -2.5)
CURIOSITY_LIMITS = (0.0, 0.1)  # what the coach may set it to
USUAL = 1.0  # a screen pays only for how far its z-score is above this: ordinary screens pay nothing
STEP_MAX = 4.0  # ...and at most this much above it (a decision earns at most weight x STEP_MAX)
TRY_CAP = 2.0  # most curiosity one try can earn (a death costs 2.5)
GAMMA = 0.99  # curiosity looks further ahead than the game's reward (0.95), as in the paper
SPOT_LEAD = 192  # px before a hard spot where curiosity pays (on a level other than the one being learned)
SPOT_PAST = 96  # ...and after it
LEARN_SHARE = 0.25  # share of each generation's screens the predictor learns from (the paper's)
OBS_CLIP = 5.0
ERROR_DECAY = 0.1  # each generation's errors count this much in "lately" (about the last 10)


def _eyes() -> list[nn.Module]:
    return [
        nn.Conv2d(1, 32, 8, stride=4), nn.LeakyReLU(),
        nn.Conv2d(32, 64, 4, stride=2), nn.LeakyReLU(),
        nn.Conv2d(64, 64, 3, stride=1), nn.LeakyReLU(),
        nn.Flatten(),
    ]


def _init(net: nn.Module) -> nn.Module:
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    return net


class RunningStats:
    """Mean and variance, merged batch by batch: of everything seen so far, or with `decay`, of
    lately (each batch counts `decay`, the past the rest), for numbers that drift."""

    def __init__(self, shape: tuple = (), decay: float | None = None):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4
        self.decay = decay

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.merge(x.mean(axis=0), x.var(axis=0), x.shape[0])

    def merge(self, b_mean, b_var, b_n: int) -> None:
        """Take in a batch's mean and variance (of b_n samples)."""
        if self.decay is not None:
            d = 1.0 if self.count < 1 else self.decay
            mean = (1 - d) * self.mean + d * b_mean
            self.var = (1 - d) * (self.var + (self.mean - mean) ** 2) + d * (b_var + (b_mean - mean) ** 2)
            self.mean, self.count = mean, self.count + b_n
            return
        delta = b_mean - self.mean
        total = self.count + b_n
        self.mean = self.mean + delta * b_n / total
        self.var = (self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / total) / total
        self.count = total

    def state(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, s: dict) -> None:
        self.mean, self.var, self.count = np.asarray(s["mean"]), np.asarray(s["var"]), float(s["count"])


class Curiosity:
    def __init__(self, device: torch.device | str = "cpu", weight: float = CURIOSITY_WEIGHT, lr: float = 1e-4, seed: int = 112):
        self.device = torch.device(device)
        self.weight = weight
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.target = _init(nn.Sequential(*_eyes(), nn.Linear(64 * 7 * 7, 512))).to(self.device)
            self.predictor = _init(nn.Sequential(
                *_eyes(), nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512),
            )).to(self.device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.pixels = RunningStats((SIZE, SIZE))  # each pixel's mean and spread, to whiten the picture
        # The predictor's errors lately (their logs), per level where curiosity pays, for the
        # z-score. Lately, not since the start: the errors keep falling as the predictor learns,
        # and against an old, higher average every screen looked familiar (in the first test it
        # paid about 1/50th of what it should).
        self.errors: dict[str, RunningStats] = {}
        self.last_paying = 0.0  # share of the decisions where it pays that were new enough to pay
        assert SIZE == 84

    # --- the pictures ---------------------------------------------------------------------

    def _prep(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 84, 84) uint8 -> (B, 1, 84, 84) whitened, clipped."""
        mean = torch.as_tensor(self.pixels.mean, dtype=torch.float32, device=self.device)
        std = torch.as_tensor(np.sqrt(self.pixels.var) + 1e-8, dtype=torch.float32, device=self.device)
        x = (frames.to(self.device).float() - mean) / std
        return x.clamp(-OBS_CLIP, OBS_CLIP).unsqueeze(1)

    def see(self, frames: torch.Tensor) -> None:
        """Take in a batch of new pictures for the whitening (before scoring them)."""
        x = frames.float()
        self.pixels.merge(x.mean(0).cpu().numpy().astype(np.float64), x.var(0, unbiased=False).cpu().numpy().astype(np.float64), len(x))

    @torch.no_grad()
    def error(self, frames: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """How wrong the predictor is on each picture: (B,) mean squared error."""
        out = []
        for k in range(0, len(frames), chunk):
            x = self._prep(frames[k : k + chunk])
            out.append((self.predictor(x) - self.target(x)).pow(2).mean(1))
        return torch.cat(out) if out else torch.zeros(0, device=self.device)

    # --- the bonus --------------------------------------------------------------------------

    def bonus(self, frames: torch.Tensor, levels: np.ndarray, dones: np.ndarray, paid: np.ndarray) -> np.ndarray:
        """The curiosity each decision earns.

        frames: (T, n, 84, 84) uint8, the picture each decision led to; levels: (T, n) str, the
        level where curiosity pays for that picture, "" where it doesn't; dones: (T, n) bool, the
        try ended at that decision; paid: (n,) what each worker's current try has earned so far
        (updated in place, carried between generations). Returns (T, n) float32."""
        T, n = levels.shape
        err = self.error(frames.reshape(T * n, *frames.shape[2:])).cpu().numpy().astype(np.float64)
        # "Newer than usual" is judged per level, against that level's own screens: training
        # plays the level being learned most, so its screens are the predictor's best known, and
        # against all levels' errors (1-2's underground, 1-4's castle) no 2-2 screen stood out.
        # And on a log scale: a few screens unlike any other (the dry land after 2-2's pipe) have
        # errors 10-50 times the usual, which made the spread so wide nothing else stood out.
        logs = np.log(err + 1e-6)
        flat = levels.reshape(-1)
        z = np.full(T * n, -np.inf)
        for lv in set(flat.tolist()) - {""}:
            here = flat == lv
            stats = self.errors.setdefault(lv, RunningStats(decay=ERROR_DECAY))
            if here.sum() >= 2:
                stats.update(logs[here])
            z[here] = (logs[here] - stats.mean) / (np.sqrt(stats.var) + 1e-8)
        pays = flat != ""
        self.last_paying = float((z[pays] > USUAL).mean()) if pays.any() else 0.0
        r = (self.weight * np.clip(z - USUAL, 0.0, STEP_MAX)).reshape(T, n)
        out = np.zeros((T, n), dtype=np.float32)
        for t in range(T):
            give = np.minimum(r[t], np.maximum(TRY_CAP - paid, 0.0))
            out[t] = give
            paid += give
            paid[dones[t]] = 0.0  # a new try starts with nothing earned
        return out

    def learn(self, frames: torch.Tensor, minibatches: int = 8, share: float = LEARN_SHARE) -> float:
        """Teach the predictor this generation's pictures (a share of them, as in the paper), so
        they pay less next time. Returns the average loss."""
        idx = torch.randperm(len(frames), device=frames.device)
        idx = idx[: max(1, int(len(frames) * share))]
        mb = max(1, len(idx) // minibatches)
        total, steps = 0.0, 0
        self.predictor.train()
        for k in range(0, len(idx), mb):
            x = self._prep(frames[idx[k : k + mb]])
            loss = (self.predictor(x) - self.target(x)).pow(2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total, steps = total + loss.item(), steps + 1
        self.predictor.eval()
        return total / max(1, steps)

    # --- saving -------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "target": self.target.state_dict(),
            "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "pixels": self.pixels.state(),
            "errors": {lv: st.state() for lv, st in self.errors.items()},
        }

    def load_state_dict(self, s: dict) -> None:
        self.target.load_state_dict(s["target"])
        self.predictor.load_state_dict(s["predictor"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.pixels.load(s["pixels"])
        self.errors = {}
        for lv, st in (s.get("errors") or {}).items():
            if isinstance(st, dict) and "mean" in st:
                self.errors[lv] = RunningStats(decay=ERROR_DECAY)
                self.errors[lv].load(st)


def where_curious(level: str | None, x: int, curious: dict | None) -> bool:
    """Does curiosity pay here? `curious` (set by the trainer): {level: None} pays everywhere on
    that level (the one being learned); {level: [x, ...]} pays near those hard spots."""
    if not curious or level not in curious:
        return False
    spots = curious[level]
    if spots is None:
        return True
    return any(s - SPOT_LEAD <= x <= s + SPOT_PAST for s in spots)


def intrinsic_advantages(rewards: torch.Tensor, values: torch.Tensor, next_value: torch.Tensor,
                         gamma: float = GAMMA, lam: float = 0.95) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE for curiosity. Not cut at the end of a try (as in the paper): a dangerous new screen
    shouldn't look worthless just because the try ended there; the game's own reward already
    says that dying costs. Returns (advantages, returns), each (T, n)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values
