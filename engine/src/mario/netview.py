"""A look inside the network as it decides: for the viewer's EYES overlay and NETWORK panel.

Chrispresso's SuperMarioBros-AI draws every neuron and line of its 789-weight network. Ours
has about 1.7 million weights, so this draws the same picture from what matters right now:

- what it sees: the 4 small gray frames it was given;
- where it looked: which pixels moved its choice most (the gradient of the chosen move's score
  with respect to the picture: a saliency map);
- its eyes at work: the 8 most active filter maps in each of its 3 picture layers;
- its thinking: the 16 of its 512 nodes that pushed hardest for or against the chosen move;
- its answer: how likely each of the 12 moves was, and how much reward it expects;
- the strongest links between those, signed: + helped, - held back.

Links between picture layers are estimates (a filter map's average strength times the sum of
the weights joining it to the next map); links into the nodes and moves are exact.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from .preprocess import ACTIONS

SHOW_MAPS = 8  # filter maps shown per picture layer
SHOW_NODES = 16  # of the 512
HEAT = 42  # the saliency map's size (84 / 2)
SYMBOLS = {"LEFT": "◀", "RIGHT": "▶", "UP": "▲", "DOWN": "▼"}


def move_label(buttons: frozenset[str]) -> str:
    """A move as the pad would show it: ▶+B+A, ◀, ▼, or · for nothing."""
    order = ("LEFT", "RIGHT", "UP", "DOWN", "B", "A")
    parts = [SYMBOLS.get(b, b) for b in order if b in buttons]
    return "+".join(parts) if parts else "·"


MOVE_LABELS = [move_label(a) for a in ACTIONS]


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def _to_byte(a: np.ndarray, top: float | None = None) -> np.ndarray:
    top = float(top if top is not None else a.max())
    return np.clip(a / top * 255 if top > 0 else a * 0, 0, 255).astype(np.uint8)


def _strongest_maps(act: torch.Tensor, n: int = SHOW_MAPS) -> list[int]:
    return [int(i) for i in torch.argsort(act.mean(dim=(1, 2)), descending=True)[:n]]


def _map_links(weight: torch.Tensor, mean_in: torch.Tensor, src: list[int], dst: list[int]) -> list[list[float]]:
    """Estimated pull of each shown map on each shown map in the next layer: [dst][src]."""
    w = weight[dst][:, src].sum(dim=(2, 3))  # (dst, src)
    return (w * mean_in[src].unsqueeze(0)).tolist()


def _round(rows) -> list:
    return [[round(v, 4) for v in r] for r in rows]


def inspect(model, frames: np.ndarray, held: np.ndarray, action: int) -> dict:
    """Run the network once more on the inputs it just decided from, and keep the insides."""
    e = model.eyes
    x = torch.as_tensor(frames, dtype=torch.float32).unsqueeze(0) / 255.0
    x.requires_grad_(True)
    a1 = e[1](e[0](x))
    a2 = e[3](e[2](a1))
    a3 = e[5](e[4](a2))
    h = model.body(torch.cat([e[6](a3), torch.as_tensor(held, dtype=torch.float32).unsqueeze(0)], dim=1))
    logits = model.actor(h)[0]
    value = float(model.critic(h)[0, 0].detach())
    curious = float(model.curious(h)[0, 0].detach())  # new screens it expects ahead (#112)
    (grad,) = torch.autograd.grad(logits[action], x)

    with torch.no_grad():
        probs = torch.softmax(logits, dim=0)
        # where it looked: how much each pixel (in any of the 4 frames) moved the chosen move's
        # score, pooled 2x2 and smoothed 3x3 so it shows places rather than single pixels, then
        # scaled so the strongest 1% are full strength
        sal = grad[0].abs().amax(dim=0)[None, None]
        sal = torch.nn.functional.avg_pool2d(sal, 2)
        sal = torch.nn.functional.avg_pool2d(sal, 3, stride=1, padding=1, count_include_pad=False)[0, 0].numpy()
        heat = _to_byte(sal, np.percentile(sal, 99) if sal.max() > 0 else None)

        a1, a2, a3, h = a1[0], a2[0], a3[0], h[0]
        s1, s2, s3 = _strongest_maps(a1), _strongest_maps(a2), _strongest_maps(a3)
        maps = []
        for act, ids in ((a1, s1), (a2, s2), (a3, s3)):
            chosen = act[ids].numpy()
            maps.append({"size": int(chosen.shape[-1]), "ids": ids, "data": _b64(_to_byte(chosen, chosen.max()))})

        w_out = model.actor.weight  # (12, 512)
        pull = h * w_out[action]  # each node's push for (+) or against (-) the chosen move
        nodes = [int(i) for i in torch.argsort(pull.abs(), descending=True)[:SHOW_NODES]]
        node_act = h[nodes]
        body_out = (h[nodes].unsqueeze(1) * w_out[:, nodes].T).tolist()  # [node][move]

        # conv3 map -> node: the map's whole 7x7 through the weights joining it to the node
        w_body = model.body[0].weight[:, : 64 * 49].reshape(-1, 64, 49)  # (512, 64, 49)
        c3_body = torch.einsum("mp,nmp->nm", a3[s3].reshape(len(s3), -1), w_body[nodes][:, s3]).tolist()  # [node][map]

        links = {
            "c1_c2": _round(_map_links(e[2].weight, a1.mean(dim=(1, 2)), s1, s2)),
            "c2_c3": _round(_map_links(e[4].weight, a2.mean(dim=(1, 2)), s2, s3)),
            "c3_nodes": _round(c3_body),
            "nodes_moves": _round(body_out),
        }

    seen = Image.fromarray(np.concatenate(list(frames), axis=1))  # oldest to newest, side by side
    buf = io.BytesIO()
    seen.save(buf, format="PNG", optimize=False)
    return {
        "type": "net",
        "available": True,
        "action": int(action),
        "moves": MOVE_LABELS,
        "probs": [round(float(p), 4) for p in probs],
        "value": round(value, 2),
        "curious": round(curious, 2),
        "seen": base64.b64encode(buf.getvalue()).decode(),
        "heat": {"size": HEAT, "data": _b64(heat)},
        "maps": maps,
        "nodes": {"ids": nodes, "act": [round(float(v), 3) for v in node_act]},
        "links": links,
    }
