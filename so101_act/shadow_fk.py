"""Local implementation of the training notebook's FK tokens. Never import ZIP code."""

import math
import torch
from torch import nn


class Physical(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.variant = p["variant"]
        assert self.variant in ("B", "C")
        for k in ("mean", "std", "scale", "offset", "translation", "rotation", "tips"):
            self.register_buffer(
                k, torch.tensor(p[k], dtype=torch.float32), persistent=False
            )
        self.register_buffer(
            "omega",
            2 * math.pi / torch.logspace(math.log10(2), math.log10(2000), 256),
            persistent=False,
        )
        self.point = nn.Embedding(7, 512)
        self.axis = nn.Embedding(3, 512)

    def xyz(self, state):
        x = state.float() * (self.std + 1e-8) + self.mean
        q = x * self.scale + self.offset
        c, s = q.cos(), q.sin()
        z = torch.zeros_like(c)
        rz = torch.stack([c, -s, z, s, c, z, z, z, z + 1], -1).reshape(-1, 6, 3, 3)
        R = torch.eye(3, device=x.device).expand(len(x), 3, 3)
        pos = x.new_zeros(len(x), 3)
        anchors, ends = [], []
        for i in range(6):
            pos = pos + R @ self.translation[i]
            R = R @ self.rotation[i] @ rz[:, i]
            if i:
                anchors.append(pos)
            if i >= 4:
                ends.append(pos + R @ self.tips[i - 4])
        return torch.stack(anchors + ends, 1)

    def forward(self, tokens, pos, state):
        with torch.autocast(device_type=state.device.type, enabled=False):
            phase = self.xyz(state).reshape(-1, 21, 1) * self.omega
            wave = (
                torch.stack([phase.sin(), phase.cos()], -1).flatten(2).transpose(0, 1)
            )
        identity = (
            (self.point.weight[:, None] + self.axis.weight[None])
            .reshape(21, 1, 512)
            .expand_as(wave)
        )
        content, pe = (
            (identity, wave)
            if self.variant == "B"
            else (identity + wave, torch.zeros_like(wave))
        )
        return (
            torch.cat([tokens, content.to(tokens)]),
            torch.cat([pos.expand(-1, len(state), -1), pe.to(pos)]),
        )


def attach(net, profile):
    """Extend this inference instance only. Decoder must see the same position tensor."""
    net.physical = Physical(profile)
    state = {}

    def remember(module, args):
        state.clear()
        state["q"] = args[0]["observation.state"]

    def extend(module, args, kwargs):
        x, pos = net.physical(args[0], kwargs["pos_embed"], state.pop("q"))
        state["pos"] = pos
        return (x,), dict(kwargs, pos_embed=pos)

    def positions(module, args, kwargs):
        return args, dict(kwargs, encoder_pos_embed=state.pop("pos"))

    net.register_forward_pre_hook(remember)
    net.encoder.register_forward_pre_hook(extend, with_kwargs=True)
    net.decoder.register_forward_pre_hook(positions, with_kwargs=True)
