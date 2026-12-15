"""Teacher signal for distilling a lightning indexer from a frozen model.

extract_rows runs one full causal pass (fused SDPA attention) and returns, per layer, the attention input
(the normalised hidden states the q/k projections consume, which is what the indexer reads) and, for a few
sampled query rows only, the head-summed attention distribution (sparse_decode.capture_targets).
The full T x T attention is never materialised.
"""
from __future__ import annotations

import torch

from . import sparse_decode as sd


def _layers(model):
    return model.model.layers


def extract_rows(model, ids, rows, hidden_device=None, chunk=None):
    """ids [1, T], rows [r] (query positions) -> [dict(layer, rows, hidden [T, hidden], target [r, T])].
    hidden_device (e.g. "cpu"): move each layer's hidden states there as soon as they are captured, so a long
    window's states (13 GB for 28 layers at 64K) never sit on the GPU together.
    chunk: run the window through the model `chunk` tokens at a time with a KV cache (bounded activation memory:
    a one-pass 128K window needs ~14 GB of MLP activations per layer); each chunk's rows attend to every earlier
    token through the cache, so the targets equal a one-pass extraction's."""
    from transformers import DynamicCache

    t = ids.shape[1]
    rows = rows.cpu()
    hidden, filled = {}, {}

    def keep(i, h):                         # h [q, hidden]: copy straight into layer i's [t, hidden] buffer
        if i not in hidden:
            hidden[i] = torch.empty(t, h.shape[-1], dtype=h.dtype, device=hidden_device or h.device)
            filled[i] = 0
        hidden[i][filled[i]: filled[i] + h.shape[0]].copy_(h)
        filled[i] += h.shape[0]

    hooks = [layer.input_layernorm.register_forward_hook(lambda mod, args, out, i=i: keep(i, out[0].detach()))
             for i, layer in enumerate(_layers(model))]
    sd.CTL.reset()
    targets = {}
    step = chunk or t
    cache = DynamicCache() if chunk else None
    try:
        with torch.no_grad():
            for s in range(0, t, step):
                e = min(t, s + step)
                here = rows[(rows >= s) & (rows < e)]
                sd.CTL.capture_rows = here.to(ids.device) if len(here) else None
                sd.CTL.capture_offset, sd.CTL.captured = s, {}
                if chunk:
                    model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
                else:
                    model(input_ids=ids, use_cache=False, logits_to_keep=1)
                for i, tg in sd.CTL.captured.items():                   # [r_chunk, e] -> [r_chunk, t]
                    targets.setdefault(i, []).append(torch.nn.functional.pad(tg, (0, t - tg.shape[-1])))
    finally:
        for h in hooks:
            h.remove()
        sd.CTL.capture_rows, sd.CTL.captured, sd.CTL.capture_offset = None, {}, 0
    return [dict(layer=i, rows=rows, hidden=hidden[i], target=torch.cat(targets[i], 0)) for i in sorted(targets)]
