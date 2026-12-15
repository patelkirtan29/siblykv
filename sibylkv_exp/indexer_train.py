"""Distil a lightning indexer per layer from a frozen model's attention (Phase B, Task 6).

Each layer gets a RopeIndexer: DeepSeek's lightning indexer (sibylkv.indexer.LightningIndexer, score
sum_j w_j * ReLU(q_j . k)) with rotary position applied to the first `rope_dim` dimensions of its queries and
keys, and a learned log-scale on the scores. It reads the same normalised hidden states the attention's q/k
projections read (teacher.extract_rows).

Training target: the frozen model's head-summed attention distribution at sampled query rows, over the causal
support (teacher.capture_targets). Loss: KL(target || softmax(indexer scores)), averaged over rows and layers.
At inference only the ranking matters (top-k), so the scale just makes the KL trainable.
"""
from __future__ import annotations

import pathlib

import torch
from torch import nn
from torch.nn import functional as F

from sibylkv.indexer import LightningIndexer, indexer_scores


def _rotate(x, pos, inv_freq, rope_dim):
    """Rotary embedding (rotate-half) on the first rope_dim dims of x [..., L, D], positions pos [L]."""
    if rope_dim == 0:
        return x
    ang = pos.to(inv_freq.dtype)[:, None] * inv_freq[None, :]                # [L, rope_dim/2]
    cos, sin = torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)
    r, rest = x[..., :rope_dim], x[..., rope_dim:]
    half = rope_dim // 2
    rot = torch.cat([-r[..., half:], r[..., :half]], -1)
    return torch.cat([r * cos + rot * sin, rest], -1)


class RopeIndexer(LightningIndexer):
    """negative_slope > 0 replaces the ReLU with a leaky ReLU and qk_norm LayerNorms the indexer queries and keys
    (DeepSeek's indexer normalises its keys): with neither, deep layers of Qwen2.5-7B-1M went dead in training
    (every q.k < 0, all scores 0, no gradient; scripts/diag_indexer.py on layers 19-27)."""

    def __init__(self, hidden, n_heads=8, head_dim=64, rope_dim=None, rope_theta=10000.0, negative_slope=0.01,
                 qk_norm=True):
        super().__init__(hidden, n_heads, head_dim)
        self.negative_slope = negative_slope
        self.q_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.rope_dim = head_dim // 2 if rope_dim is None else rope_dim
        assert self.rope_dim % 2 == 0 and self.rope_dim <= head_dim
        inv = 1.0 / rope_theta ** (torch.arange(0, self.rope_dim, 2).float() / max(self.rope_dim, 1))
        self.register_buffer("inv_freq", inv, persistent=False)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def rotated_keys(self, hk, pos_k):
        """Key hidden states hk [L, hidden] at positions pos_k [L] -> indexer keys [L, Di] (fp32), computed once
        per prefix at inference."""
        return _rotate(self.k_norm(self.keys(hk.float())), pos_k.to(hk.device), self.inv_freq, self.rope_dim)

    def scores_from_keys(self, hq, pos_q, ki):
        """Query hidden states hq [n, hidden] at positions pos_q [n] against rotated keys ki [L, Di] -> [n, L]."""
        qi, w = self.queries(hq.float())                                     # [n, Hi, Di], [n, Hi]
        qi = _rotate(self.q_norm(qi).transpose(0, 1), pos_q.to(hq.device), self.inv_freq,
                     self.rope_dim).transpose(0, 1)
        if self.negative_slope == 0:
            s = indexer_scores(qi, w, ki)
        else:
            s = torch.einsum("nh,nhl->nl", w, F.leaky_relu(torch.einsum("nhd,ld->nhl", qi, ki), self.negative_slope))
        return s * self.log_scale.exp()

    def scores(self, hq, pos_q, hk, pos_k):
        """Query hidden states hq [n, hidden] at positions pos_q [n], key hidden states hk [L, hidden] at
        pos_k [L] -> scores [n, L] (fp32)."""
        return self.scores_from_keys(hq, pos_q, self.rotated_keys(hk, pos_k))


class IndexerStack(nn.ModuleList):
    """One RopeIndexer per layer of the frozen model."""

    def __init__(self, hidden, layers, n_heads=8, head_dim=64, rope_dim=None, rope_theta=10000.0,
                 negative_slope=0.01, qk_norm=True):
        super().__init__([RopeIndexer(hidden, n_heads, head_dim, rope_dim, rope_theta, negative_slope, qk_norm)
                          for _ in range(layers)])
        self.config = dict(hidden=hidden, layers=layers, n_heads=n_heads, head_dim=head_dim, rope_dim=rope_dim,
                           rope_theta=rope_theta, negative_slope=negative_slope, qk_norm=qk_norm)


def log_probs(idx, hidden, rows):
    """hidden [T, hidden] of one window, query rows [r] -> log-softmax of the indexer scores over each row's
    causal support [r, T] (-inf after the row)."""
    dev = idx.wq.weight.device
    hidden, rows = hidden.to(dev), rows.to(dev)
    t = hidden.shape[0]
    s = idx.scores(hidden[rows], rows, hidden, torch.arange(t, device=dev))
    s = s.masked_fill(torch.arange(t, device=dev)[None, :] > rows[:, None], float("-inf"))
    return F.log_softmax(s, -1)


def _kl(target, logp):
    """KL(target || p) per row, target [r, T] (zeros allowed), logp [r, T] (-inf where target is 0)."""
    target = target.to(logp.device).float()
    lp = logp.masked_fill(target == 0, 0.0)
    return (torch.xlogy(target, target) - target * lp).sum(-1)


def distill_loss(stack, examples):
    """Mean KL over the rows of every example; examples are teacher.extract_rows dicts (any subset of layers)."""
    return torch.stack([_kl(e["target"], log_probs(stack[e["layer"]], e["hidden"], e["rows"])).mean()
                        for e in examples]).mean()


def distill_step(stack, examples, opt):
    """One optimizer step on these examples; returns the loss (float)."""
    opt.zero_grad(set_to_none=True)
    loss = distill_loss(stack, examples)
    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def topk_mass_recall(stack, examples, k, scores_fn=None):
    """Per example: mean attention mass (under the teacher's target) on the indexer's top-k positions, the same
    for the target's own top-k (the oracle), and their ratio. k is clamped to each row's causal support."""
    out = []
    for e in examples:
        target = e["target"].float()
        logp = (scores_fn(e["layer"], e) if scores_fn else log_probs(stack[e["layer"]], e["hidden"], e["rows"]))
        logp = logp.to(target.device).float()
        support = e["rows"].to(target.device) + 1
        idx_mass, ora_mass, flat = [], [], 0
        for i in range(target.shape[0]):
            kk = int(min(k, support[i]))
            row = logp[i, :support[i]]
            flat += int(support[i] > 1 and bool((row == row[0]).all()))
            idx_mass.append(target[i, row.topk(kk).indices].sum())
            ora_mass.append(target[i, :support[i]].topk(kk).values.sum())
        im, om = torch.stack(idx_mass).mean().item(), torch.stack(ora_mass).mean().item()
        out.append(dict(layer=e["layer"], indexer_mass=im, oracle_mass=om, recall=im / max(om, 1e-12),
                        flat_rows=flat / target.shape[0]))
    return out


def parse_mix(spec):
    """"8192:1,65536:2" -> [(8192, 1.0), (65536, 2.0)]: window lengths and their relative sampling weights."""
    out = []
    for part in spec.split(","):
        n, w = part.split(":")
        out.append((int(n), float(w)))
    return out


def mixed_windows(docs, mix, gen):
    """Endless windows [1, L] of token ids: each draws a length L from mix (by weight), a document at least L long
    (by its number of possible starts) and a uniform start in it. docs: lists of token ids."""
    lengths = torch.tensor([float(w) for _, w in mix])
    while True:
        L = mix[int(torch.multinomial(lengths, 1, generator=gen))][0]
        fits = [d for d in docs if len(d) >= L]
        if not fits:
            raise ValueError(f"no training document has {L} tokens")
        starts = torch.tensor([float(len(d) - L + 1) for d in fits])
        d = fits[int(torch.multinomial(starts, 1, generator=gen))]
        s = int(torch.randint(len(d) - L + 1, (1,), generator=gen))
        yield torch.tensor([d[s: s + L]])


def sample_rows(window, n_rows, min_row, gen):
    """n_rows sorted decode-like query rows in [min_row, window)."""
    return torch.randperm(window - min_row, generator=gen)[:n_rows].sort().values + min_row


def train(teacher, windows, held, stack, opt, *, rows=64, min_row=1024, steps_per_window=1, k_list=(128, 256),
          eval_every=50, max_seconds=None, log=print, gen=None, extract=None):
    """Stream teacher examples window by window and train every layer's indexer on them.

    windows: iterable of token-id tensors [1, T]; held: list of held-out extract_rows outputs (each a list of
    per-layer dicts) for evaluation. Returns the list of log records (also passed to `log`)."""
    import time

    from .teacher import extract_rows
    extract = extract or extract_rows
    gen = gen or torch.Generator().manual_seed(0)
    records, t0 = [], time.time()

    def evaluate(step):
        rec = dict(kind="eval", window=step, seconds=round(time.time() - t0, 1))
        with torch.no_grad():
            rec["heldout_kl"] = round(sum(distill_loss(stack, ex).item() for ex in held) / max(len(held), 1), 5)
        for k in k_list:
            per = [r for ex in held for r in topk_mass_recall(stack, ex, k)]
            layers = sorted({r["layer"] for r in per})
            rec[f"recall@{k}"] = [round(sum(r["recall"] for r in per if r["layer"] == l)
                                        / sum(1 for r in per if r["layer"] == l), 4) for l in layers]
            rec[f"mean_recall@{k}"] = round(sum(rec[f"recall@{k}"]) / len(layers), 4)
        records.append(rec)
        log(rec)

    evaluate(0)
    w = 0
    for w, ids in enumerate(windows, 1):
        t = ids.shape[-1]
        ex = extract(teacher, ids, sample_rows(t, rows, min(min_row, t // 2), gen))
        losses = [distill_step(stack, [e], opt) for _ in range(steps_per_window) for e in ex]
        rec = dict(kind="train", window=w, loss=round(sum(losses) / len(losses), 5),
                   seconds=round(time.time() - t0, 1))
        records.append(rec)
        log(rec)
        del ex
        if eval_every and w % eval_every == 0:
            evaluate(w)
        if max_seconds and time.time() - t0 > max_seconds:
            records.append(dict(kind="stop", reason="time budget", window=w))
            log(records[-1])
            break
    if not records or records[-1].get("kind") != "eval":
        evaluate(w)
    return records


def save_stack(stack, path, meta=None):
    """fp32 weights plus the config (bf16 rounding reorders close scores, and the ranking is what top-k uses)."""
    sd = {k: v.float().cpu() for k, v in stack.state_dict().items()}
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=stack.config, state_dict=sd, meta=meta or {}), path)


def load_stack(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    stack = IndexerStack(**ck["config"]).to(device)
    stack.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    return stack, ck["meta"]
