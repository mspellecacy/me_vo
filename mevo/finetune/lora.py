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
def checkpoint_state(model, log=print):
    """State dict with adapters merged. Adapted projections are merged and saved in fp32: casting the merged
    weight back to a bf16 base rounds small per-element updates away. A bf16 load (GPU inference) rounds the
    same way, so for a bf16 base this reports how much of the update such a load keeps."""
    state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()
             if not k.startswith("speaker_encoder")}
    error, energy, dtype = 0., 0., None
    for name, module in model.named_modules():
        if isinstance(module, Adapter):
            base = state.pop(name + ".base.weight")
            delta = 2 * (state.pop(name + ".up.weight").float() @ state.pop(name + ".down.weight").float())
            merged = base.float() + delta
            state[name + ".weight"] = merged
            if base.dtype != torch.float32:
                dtype = base.dtype
                error += float(((merged.to(base.dtype).float() - base.float() - delta) ** 2).sum())
                energy += float((delta * delta).sum())
            if module.base.bias is not None:
                state[name + ".bias"] = state.pop(name + ".base.bias")
    if energy:
        share = (error / energy) ** .5
        log(f"LoRA: merged weights saved in fp32. Loaded in {str(dtype).removeprefix('torch.')} (the GPU default), "
            f"rounding changes the update by about {share:.0%}" + ("" if share < .25 else
            "; WARNING: much of it is lost there. Compare renders with --device cpu (fp32)") + ".")
    return state
