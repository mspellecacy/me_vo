"""Low-rank updates to talker attention with ordinary merged checkpoint export."""
import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.dropout = nn.Dropout(.05)

    def forward(self, x):
        y = self.base(x)
        with torch.autocast(x.device.type, enabled=False):
            delta = self.up(self.down(self.dropout(x.float())))
        return y + (2 * delta).to(y.dtype)


def install(model, rank):
    model.requires_grad_(False)
    count = 0
    for layer in model.talker.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            linear = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, Adapter(linear, rank))
            count += 1
    return count


@torch.no_grad()
def checkpoint_state(model):
    state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()
             if not k.startswith("speaker_encoder")}
    for name, module in model.named_modules():
        if isinstance(module, Adapter):
            base = state.pop(name + ".base.weight")
            delta = state.pop(name + ".up.weight") @ state.pop(name + ".down.weight")
            state[name + ".weight"] = (base.float() + 2 * delta).to(base.dtype)
            if module.base.bias is not None:
                state[name + ".bias"] = state.pop(name + ".base.bias")
    return state
