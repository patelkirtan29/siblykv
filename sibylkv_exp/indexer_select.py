"""Select prefix tokens with a trained lightning indexer instead of the oracle (Phase B, Task 7).

IndexerSelector attaches to a Hugging Face decoder model with forward hooks and plugs into sparse_decode through
CTL.selector:

  * while the shared prefix is prefilled (CTL.prefix_kv is None), each layer's indexer keys are computed from
    that layer's attention input (input_layernorm output) at the tokens' true positions, chunk by chunk, and
    kept once per layer: keys[layer] [P, Di];
  * during shared-prefix decoding, each layer's attention input and positions are kept for the current call,
    and select() scores the prefix for the newest token of every sibling: [b, 1, P].

The oracle scores passed to select() are ignored (they are still computed, since sparse_decode needs the full
attention for its statistics); selection is the indexer's top-k.
"""
from __future__ import annotations

import torch

from . import sparse_decode as sd


class IndexerSelector:
    def __init__(self, stack):
        self.stack = stack
        self.handles = []
        self.keys, self.last_hidden, self.last_positions, self.last_scores = {}, {}, {}, {}

    def reset(self):
        """Forget the prefix keys (call before prefilling a new shared prefix)."""
        self.keys, self.last_hidden, self.last_positions, self.last_scores = {}, {}, {}, {}

    def attach(self, model):
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.register_forward_pre_hook(
                lambda mod, args, kwargs, i=i: self._positions(i, args, kwargs), with_kwargs=True))
            self.handles.append(layer.input_layernorm.register_forward_hook(
                lambda mod, args, out, i=i: self._hidden(i, out)))
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _positions(self, i, args, kwargs):
        pos = kwargs.get("position_ids")
        self.last_positions[i] = None if pos is None else pos.detach()

    def _hidden(self, i, out):
        h = out.detach()                                                      # [b, q, hidden]
        idx = self.stack[i]
        if sd.CTL.prefix_kv is None:                                          # prefilling the shared prefix
            q = h.shape[1]
            pos = self.last_positions.get(i)
            start = self.keys[i].shape[0] if i in self.keys else 0
            pos = (torch.arange(start, start + q, device=h.device) if pos is None else pos[0].to(h.device))
            dev = idx.wq.weight.device
            with torch.no_grad():
                k = idx.rotated_keys(h[0].to(dev), pos.to(dev))
            self.keys[i] = k if i not in self.keys else torch.cat([self.keys[i], k])
        else:
            self.last_hidden[i] = h

    def select(self, layer, oracle):
        """oracle [b, 1, P] (ignored) -> indexer scores [b, 1, P] for each sibling's newest token."""
        h = self.last_hidden[layer][:, -1]                                     # [b, hidden]
        pos = self.last_positions.get(layer)
        if pos is None:
            raise RuntimeError("IndexerSelector needs explicit position_ids during shared-prefix decoding")
        idx = self.stack[layer]
        dev = idx.wq.weight.device
        keys = self.keys[layer]
        if keys.shape[0] != oracle.shape[-1]:
            raise RuntimeError(f"layer {layer}: {keys.shape[0]} indexer keys for a {oracle.shape[-1]}-token prefix")
        with torch.no_grad():
            s = idx.scores_from_keys(h.to(dev), pos[:, -1].to(dev), keys)
        s = s[:, None, :].to(oracle.device)
        self.last_scores[layer] = s
        return s
