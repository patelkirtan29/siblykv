"""Decode a Hugging Face model with SibylKV-style sparse attention over a shared prefix stored ONCE.

Registers an attention implementation, "sibyl_sparse". Usage (see scripts/eval_sparse_decode.py):

  1. prefill the shared prefix with batch size 1 into a DynamicCache   (memory-efficient SDPA)
  2. share_prefix(cache): keep that prefix K/V once per layer in CTL
  3. decode the n siblings with a NEW cache that holds only their own tokens (suffix + generated),
     passing explicit position_ids (prefix_len + offset). Every layer then attends over
     [shared prefix K/V] + [own K/V]; nothing is copied per sibling.

With CTL.active set, each DECODE query (one new token per sibling) attends over the shared prefix
according to CTL.mode; multi-token calls (each sibling's question suffix) always see the whole prefix,
so only decode steps are sparse, as in measure_overlap.py:

  dense      the whole prefix                                          (reference)
  topk_tok   its own top-k prefix tokens                               (= per-request sparse = SibylKV
                                                                         union gather: same output)
  topk_blk   every token in the blocks holding its top-k               (paged gather, own blocks)
  union_blk  every token in the blocks ANY sibling picked              (the blocks SibylKV loads anyway)

plus, always, its own tokens (causal). Selection is the oracle used by measure_overlap.py: attention
probabilities (normalised over prefix + own tokens) summed over heads, top-k per query row. Siblings
are the batch rows, so union_blk needs the whole group in one batch; siblings marked finished
(CTL.row_valid False) still decode but neither add to the union nor to the logged statistics.

Without a shared prefix (CTL.prefix_kv is None) the function is plain SDPA attention.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

MODES = ("dense", "topk_tok", "topk_blk", "union_blk", "shared_blk")
ROW_BUDGET_BYTES = 1 << 30   # per chunk of query rows: bounds the [b, Hq, rows, P] fp32 buffers


@dataclass
class SparseControl:
    active: bool = False      # False: prefix tokens are never restricted (dense)
    mode: str = "dense"
    prefix_len: int = 0       # P: the shared prefix length
    topk: int = 512
    block_size: int = 64
    bonus: float = 0.0        # shared_blk: weight of "other siblings picked this page" in each sibling's page score
    prefix_kv: list = None    # per layer (K, V), each [1, Hkv, P, D]; None = plain SDPA attention
    row_valid: torch.Tensor = None   # bool [b]: siblings still decoding (None = all)
    save_pages: bool = False      # keep every restricted call's own top-k pages (CTL.pages, see collect_pages)
    pages: list = field(default_factory=list)
    capture_rows: torch.Tensor = None  # teacher extraction: query rows whose head-summed attention to keep
    captured: dict = field(default_factory=dict)  # layer -> target [r, T] (see capture_targets)
    capture_offset: int = 0   # absolute position of the current chunk's first query (chunked extraction)
    log: list = field(default_factory=list)   # per restricted call: see _record
    selector: object = None   # None = oracle; else .select(layer, oracle_scores [b, 1, P]) -> scores [b, 1, P]
                              # (indexer_select.IndexerSelector). Kept across reset(): it is attached to a model.

    def configure(self, mode, topk, block_size, bonus=0.0):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}; choose from {MODES}")
        self.mode, self.topk, self.block_size, self.log, self.pages = mode, topk, block_size, [], []
        self.bonus = bonus

    def reset(self, mode="dense", prefix_len=0, topk=512, block_size=64):
        self.configure(mode, topk, block_size)
        self.active, self.prefix_len, self.prefix_kv, self.row_valid = False, prefix_len, None, None
        self.save_pages = False


CTL = SparseControl()


def share_prefix(cache, precision: str = "bf16", skip_layers=(), keep_keys: bool = False, store: bool = False):
    """Move a batch-1 prefill cache's K/V into CTL as the group's shared prefix (one copy per layer).

    Any other precision in sibylkv.quant.PRECISIONS stores each layer's K and V quantize-dequantized with
    sibylkv.quant.fake_quant_kv ("fp8"/"int4" along head_dim, "fp8_tensor" one scale per tensor, "int4_kc"
    keys per channel / values per token), to measure accuracy under a reduced-precision prefix. "bf16"
    stores the cache tensors untouched (bit-identical to the unquantized path).

    store=False (fake quant): the quantized values are kept in the cache dtype, so no memory is saved.
    store=True (real storage): each quantized layer's K/V become QuantKV objects (fp8 or packed int4 data plus
    fp32 scales, see QuantKV) and the cache's own copies are released (the cache must not be reused);
    attention dequantizes one layer at a time, to exactly fake_quant_kv's values.

    skip_layers: layer indices kept in full precision (Qwen2.5-7B-1M's layers 0, 1 and 27 have key channels of
    magnitude 70-420 that make their attention collapse under 2.5% rounding, scripts/diag_kv_quant.py).
    keep_keys: quantize only the values (keys stay full precision)."""
    from sibylkv.quant import PRECISIONS, fake_quant_kv

    if precision not in PRECISIONS:
        raise ValueError(f"unknown KV precision {precision!r}; expected one of {PRECISIONS}")
    if isinstance(cache, QuantPrefillCache):
        return _share_quantized(cache, precision, skip_layers, keep_keys, store)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    if precision != "bf16":
        skip = set(skip_layers)
        for i, layer in enumerate(cache.layers):   # layer by layer, replacing the originals (never held twice)
            if i in skip:
                continue
            k, v = kv[i]
            if store:
                kv[i] = (k if keep_keys else QuantKV.quantize(k, precision, "key"), QuantKV.quantize(v, precision, "value"))
                if not keep_keys:                  # release the cache's full-precision copies
                    layer.keys = k.new_empty(*k.shape[:2], 0, k.shape[3])
                layer.values = v.new_empty(*v.shape[:2], 0, v.shape[3])
            else:
                kq, vq = fake_quant_kv(k, v, precision)
                kv[i] = layer.keys, layer.values = (k if keep_keys else kq), vq
            del k, v
    CTL.prefix_kv = kv
    CTL.prefix_len = CTL.prefix_kv[0][0].shape[2]
    return CTL.prefix_len


TOKEN_CHUNK = 8192   # tokens per quantize / dequantize chunk (a multiple of the int4_kc key group): bounds temporaries


def _pack4(q):
    """int values in [-8, 7] [..., D] -> uint8 [..., D/2]: channel 2j in the low nibble, 2j+1 in the high."""
    u = (q + 8).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _unpack4(p):
    """uint8 [..., D/2] -> float32 [..., D] values in [-8, 7] (inverse of _pack4)."""
    return torch.stack(((p & 15), (p >> 4)), -1).flatten(-2).float().sub_(8)


@dataclass
class QuantKV:
    """One layer's prefix K or V, [1, Hkv, P, D], stored at reduced precision (share_prefix(store=True)).

    kind     data                                   scale (fp32)
    fp8      float8_e4m3fn [1, Hkv, P, D]           [1, Hkv, P, 1]     one per token per KV head (fake_quant "fp8")
    fp8_t    float8_e4m3fn [1, Hkv, P, D]           [1, 1, 1, 1]       one per tensor ("fp8_tensor")
    int4_d   uint8 [1, Hkv, P, D/2], 2 values/byte  [1, Hkv, P, D/g]   per token per g channels ("int4", int4_kc values)
    int4_t   uint8 [1, Hkv, P, D/2], 2 values/byte  [1, Hkv, ceil(P/g), D]  per channel per g tokens (int4_kc keys)

    Scales are fp32 because fake_quant computes them in fp32 (fp16 scales would not reproduce its values).
    dequantize() returns (q * scale) rounded to the original dtype then widened to fp32, which is exactly
    fake_quant_kv(...).float()."""
    kind: str
    data: torch.Tensor
    scale: torch.Tensor
    dtype: torch.dtype
    group: int = 0

    @property
    def shape(self):
        s = self.data.shape
        return (*s[:-1], s[-1] * 2) if self.kind.startswith("int4") else tuple(s)

    @property
    def device(self):
        return self.data.device

    @property
    def nbytes(self):
        return self.data.nbytes + self.scale.nbytes

    @staticmethod
    def quantize(x, precision, role):
        """x [1, Hkv, P, D] -> QuantKV (role "key" or "value": int4_kc quantizes them differently)."""
        from sibylkv.quant import INT4_KC_KEY_GROUP, INT4_KC_VALUE_GROUP

        if precision == "fp8":
            kind, group = "fp8", 0
        elif precision == "fp8_tensor":
            kind, group = "fp8_t", 0
        elif precision == "int4" or (precision == "int4_kc" and role == "value"):
            kind, group = "int4_d", 32 if precision == "int4" else INT4_KC_VALUE_GROUP
            if x.shape[-1] % group:
                raise ValueError(f"int4 group size {group} must divide head_dim {x.shape[-1]}")
        elif precision == "int4_kc":
            kind, group = "int4_t", INT4_KC_KEY_GROUP
        else:
            raise ValueError(f"no stored format for precision {precision!r}")
        b, h, p, d = x.shape
        if kind.startswith("int4") and d % 2:
            raise ValueError(f"packed int4 needs an even head_dim, got {d}")
        dev = x.device
        if kind == "fp8_t":
            scale = (x.abs().amax().float().clamp_min(1e-12) / 448.0).reshape(1, 1, 1, 1)
        elif kind == "fp8":
            scale = torch.empty(b, h, p, 1, dtype=torch.float32, device=dev)
        elif kind == "int4_d":
            scale = torch.empty(b, h, p, d // group, dtype=torch.float32, device=dev)
        else:
            scale = torch.empty(b, h, -(-p // group), d, dtype=torch.float32, device=dev)
        if kind.startswith("fp8"):
            data = torch.empty(b, h, p, d, dtype=torch.float8_e4m3fn, device=dev)
        else:
            data = torch.empty(b, h, p, d // 2, dtype=torch.uint8, device=dev)
        step = TOKEN_CHUNK if kind != "int4_t" else max(group, TOKEN_CHUNK // group * group)
        for s in range(0, p, step):
            e = min(p, s + step)
            xf = x[:, :, s:e].float()
            if kind == "fp8":
                sc = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
                scale[:, :, s:e] = sc
                data[:, :, s:e] = (xf / sc).to(torch.float8_e4m3fn)
            elif kind == "fp8_t":
                data[:, :, s:e] = (xf / scale).to(torch.float8_e4m3fn)
            elif kind == "int4_d":
                g = xf.reshape(b, h, e - s, d // group, group)
                sc = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
                scale[:, :, s:e] = sc[..., 0]
                data[:, :, s:e] = _pack4((g / sc).round().clamp(-8, 7).reshape(b, h, e - s, d))
            else:
                for t in range(s, e, group):          # one scale per channel per `group` tokens
                    g = xf[:, :, t - s:t - s + group]
                    sc = g.abs().amax(-2, keepdim=True).clamp_min(1e-12) / 7.0
                    scale[:, :, t // group] = sc[:, :, 0]
                    data[:, :, t:t + g.shape[2]] = _pack4((g / sc).round().clamp(-8, 7))
            del xf
        return QuantKV(kind, data, scale, x.dtype, group)

    def dequantize(self, out=None):
        """-> float32 [1, Hkv, P, D], filled TOKEN_CHUNK tokens at a time (temporaries stay chunk-sized).
        out: write into this [1, Hkv, P, D] tensor instead (any float dtype; exact when it is self.dtype or wider)."""
        b, h, p, d = self.shape
        if out is None:
            out = torch.empty(b, h, p, d, dtype=torch.float32, device=self.device)
        g = self.group
        step = TOKEN_CHUNK if self.kind != "int4_t" else max(g, TOKEN_CHUNK // g * g)
        for s in range(0, p, step):
            e = min(p, s + step)
            if self.kind == "fp8":
                x = self.data[:, :, s:e].float().mul_(self.scale[:, :, s:e])
            elif self.kind == "fp8_t":
                x = self.data[:, :, s:e].float().mul_(self.scale)
            elif self.kind == "int4_d":
                x = (_unpack4(self.data[:, :, s:e]).view(b, h, e - s, d // g, g)
                     .mul_(self.scale[:, :, s:e, :, None]).view(b, h, e - s, d))
            else:
                sc = self.scale[:, :, s // g: -(-e // g)].repeat_interleave(g, 2)[:, :, :e - s]
                x = _unpack4(self.data[:, :, s:e]).mul_(sc)
            out[:, :, s:e] = x.to(self.dtype)          # the rounding fake_quant's final .to(x.dtype) does
        return out


def _qcat(a, b):
    """Append QuantKV b (the next tokens) to a along the sequence; None + b = b."""
    if a is None:
        return b
    return QuantKV(a.kind, torch.cat([a.data, b.data], 2), torch.cat([a.scale, b.scale], 2), a.dtype, a.group)


QUANT_PREFILL = ("fp8", "int4", "int4_kc")   # stores that can be filled chunk by chunk (fp8_tensor needs the
                                             # whole prefix's max for its single scale)


def _check_quant_prefill(precision, chunk=None):
    from sibylkv.quant import INT4_KC_KEY_GROUP

    if precision not in QUANT_PREFILL:
        raise ValueError(f"quantized prefill supports {QUANT_PREFILL}, not {precision!r}")
    if chunk is not None and (chunk <= 0 or (precision == "int4_kc" and chunk % INT4_KC_KEY_GROUP)):
        raise ValueError(f"prefill chunk {chunk}: int4_kc needs a positive multiple of the key group "
                         f"{INT4_KC_KEY_GROUP} so every chunk starts a new key group")


try:                                         # transformers is only needed by the model paths
    from transformers.cache_utils import Cache as _Cache, DynamicCache as _DynamicCache, DynamicLayer as _DynamicLayer
except ImportError:                          # pragma: no cover
    _Cache = _DynamicCache = _DynamicLayer = object


class QuantPrefillLayer(_DynamicLayer):
    """A DynamicLayer that quantizes K/V as they are written (prefill_quantized).

    precision "bf16" (skip layers): a plain DynamicLayer. Otherwise update(k, v) quantizes the incoming chunk
    with QuantKV.quantize and appends it to self.qk / self.qv (keep_keys: keys are appended unquantized to
    self.keys instead), so the layer never holds a full-precision prefix. It returns, for this layer's attention
    only, [dequantized earlier chunks, this chunk's own unquantized K/V] in the input dtype: a per-layer
    temporary the model drops after the layer. Chunk-wise quantization equals quantizing the whole prefix at
    once given identical inputs (fp8 / int4 scales are per token; int4_kc key groups are per 128 tokens, so
    every chunk but the last must be a multiple of 128 long, which update enforces)."""

    def __init__(self, precision="bf16", keep_keys=False):
        super().__init__()
        self.precision, self.keep_keys = precision, keep_keys
        self.qk = self.qv = None
        self.length = 0
        if self.quantized:
            _check_quant_prefill(precision)

    @property
    def quantized(self):
        return self.precision != "bf16"

    def get_seq_length(self):
        return self.length if self.quantized else super().get_seq_length()

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.quantized:
            return super().update(key_states, value_states, *args, **kwargs)
        from sibylkv.quant import INT4_KC_KEY_GROUP

        if self.precision == "int4_kc" and self.length % INT4_KC_KEY_GROUP:
            raise ValueError(f"int4_kc: cannot append after a chunk that ended inside a {INT4_KC_KEY_GROUP}-token "
                             f"key group (prefix length {self.length}); use chunks that are multiples of "
                             f"{INT4_KC_KEY_GROUP}")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.values = None                     # values are never kept in full precision
            if not self.keep_keys:
                self.keys = None
        past, c = self.length, key_states.shape[-2]

        def past_and_chunk(q, x):          # [dequantized chunks so far, this chunk as computed]
            full = x.new_empty(*x.shape[:2], past + c, x.shape[3])
            if q is not None:
                q.dequantize(out=full[:, :, :past])
            full[:, :, past:] = x
            return full

        if self.keep_keys:
            keys = self.keys = torch.cat([self.keys, key_states], -2)
        else:
            keys = past_and_chunk(self.qk, key_states)
            self.qk = _qcat(self.qk, QuantKV.quantize(key_states, self.precision, "key"))
        values = past_and_chunk(self.qv, value_states)
        self.qv = _qcat(self.qv, QuantKV.quantize(value_states, self.precision, "value"))
        self.length = past + c
        return keys, values

    def release(self):
        """-> (K, V) as stored (QuantKV, or a tensor for keep_keys keys) and drop the layer's references."""
        kv = (self.keys if self.keep_keys else self.qk, self.qv)
        self.keys = self.values = self.qk = self.qv = None
        return kv


class QuantPrefillCache(_DynamicCache):
    """A DynamicCache of QuantPrefillLayer: layers in skip_layers stay full precision, the rest are stored at
    `precision` as they are written. share_prefix() takes its stores as they are (no re-quantization)."""

    def __init__(self, n_layers, precision, skip_layers=(), keep_keys=False):
        _check_quant_prefill(precision)
        self.precision, self.skip_layers, self.keep_keys = precision, tuple(sorted(set(skip_layers))), bool(keep_keys)
        self.last_logits = None
        _Cache.__init__(self, layers=[QuantPrefillLayer("bf16" if i in self.skip_layers else precision, keep_keys)
                                      for i in range(n_layers)])


def prefill_quantized(model, ids, precision, skip_layers=(), chunk=4096, keep_keys=False):
    """Chunked batch-1 prefill of `ids` [1, P] whose K/V are quantized as they are written (QuantPrefillCache).

    Chunk i attends to chunks 0..i-1 dequantized from the store plus its own unquantized K/V (causal), so no
    full-precision prefix exists outside skip_layers; with chunk >= P this is exactly a bf16 prefill followed by
    share_prefix(store=True). Returns the cache (pass it to share_prefix(cache, precision, skip_layers, keep_keys,
    store=True)); cache.last_logits is the last position's logits [1, V] in float32. CTL must hold no shared
    prefix (call CTL.reset() first) so attention runs as plain SDPA."""
    _check_quant_prefill(precision, chunk)
    if CTL.prefix_kv is not None:
        raise ValueError("prefill_quantized needs CTL.prefix_kv None (call CTL.reset() first)")
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    cache = QuantPrefillCache(cfg.num_hidden_layers, precision, skip_layers, keep_keys)
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache.last_logits = out.logits[:, -1].float().clone()
            del out
    return cache


def _share_quantized(cache, precision, skip_layers, keep_keys, store):
    """share_prefix for a QuantPrefillCache: its quantized layers move to CTL as they are (store=True only)."""
    got = (precision, tuple(sorted(set(skip_layers))), bool(keep_keys), bool(store))
    need = (cache.precision, cache.skip_layers, cache.keep_keys, True)
    if got != need:
        raise ValueError(f"share_prefix(precision, skip_layers, keep_keys, store)={got} does not match the "
                         f"quantized prefill, which needs {need}")
    CTL.prefix_kv = [layer.release() if layer.quantized else (layer.keys, layer.values) for layer in cache.layers]
    CTL.prefix_len = CTL.prefix_kv[0][1].shape[2]
    return CTL.prefix_len


def prefix_nbytes():
    """Bytes the shared prefix occupies in CTL (data + scales over all layers)."""
    return sum(t.nbytes for kv in (CTL.prefix_kv or []) for t in kv)


def _prefix_float(x):
    """One layer's stored prefix K or V -> float32 [Hkv, P, D] (a per-layer temporary, freed by the caller)."""
    return x.dequantize()[0] if isinstance(x, QuantKV) else x[0].float()


def prefix_keep(scores, mode, topk, block_size, valid=None, bonus=0.0):
    """scores [b, q, P] (selection score per sibling and query row) -> bool [b, q, P] prefix tokens to attend.
    union_blk takes the union over the rows in `valid` (bool [b]; None = all siblings).

    shared_blk (Task 8): each sibling keeps as many pages as topk_blk gives it, but ranks pages by
    own + bonus * others, where own = the page's best token score over the sibling's best (in [0, 1]) and
    others = the share of the other valid siblings whose topk_blk pages include it. bonus 0 equals topk_blk; a
    larger bonus pulls siblings onto pages the group already reads, shrinking the union."""
    b, q, p = scores.shape
    if mode == "dense":
        return torch.ones_like(scores, dtype=torch.bool)
    idx = scores.topk(min(topk, p), dim=-1).indices
    tok = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, idx, True)
    if mode == "topk_tok":
        return tok
    nb = -(-p // block_size)
    pad = nb * block_size - p
    blk = nn.functional.pad(tok, (0, pad)).view(b, q, nb, block_size).any(-1)   # [b, q, nb]
    if mode == "union_blk":
        src = blk if valid is None else blk[valid]
        blk = src.any(0, keepdim=True).expand(b, q, nb)
    elif mode == "shared_blk":
        blk = _shared_pages(scores, blk, block_size, valid, bonus)
    return blk.repeat_interleave(block_size, -1)[..., :p]


def _shared_pages(scores, blk, block_size, valid, bonus):
    b, q, p = scores.shape
    nb = blk.shape[-1]
    pad = nb * block_size - p
    page_max = nn.functional.pad(scores.float(), (0, pad), value=float("-inf")).view(b, q, nb, block_size).amax(-1)
    own = page_max / page_max.amax(-1, keepdim=True).clamp_min(1e-30)
    v = torch.ones(b, dtype=torch.bool, device=scores.device) if valid is None else valid.to(scores.device)
    picks = (blk & v[:, None, None]).float()                                  # [b, q, nb]
    others = (picks.sum(0, keepdim=True) - picks) / max(int(v.sum()) - 1, 1)
    score = own + bonus * others
    budget = blk.sum(-1, keepdim=True)                                         # pages topk_blk gives each sibling
    rank = score.argsort(-1, descending=True).argsort(-1)
    return rank < budget


def _record(tok_scores, keep, block_size, valid=None):
    """Per decode step and layer, over the siblings still decoding: mean prefix tokens attended per sibling,
    the union of attended prefix tokens, and (block level, from each sibling's own top-k) mean blocks per
    sibling and union blocks."""
    if CTL.save_pages:
        p, nb = tok_scores.shape[-1], -(-tok_scores.shape[-1] // block_size)
        if CTL.mode == "shared_blk":          # the pages it actually attends to (its shared picks)
            kept = nn.functional.pad(keep[:, 0], (0, nb * block_size - p)).view(-1, nb, block_size).any(-1)
            CTL.pages.append(kept.cpu())
        else:                                 # its own top-k pages
            idx = tok_scores[:, 0].topk(min(CTL.topk, p), dim=-1).indices            # [b, k]
            CTL.pages.append(torch.zeros(idx.shape[0], nb, dtype=torch.bool, device=idx.device)
                             .scatter_(-1, idx // block_size, True).cpu())
    if valid is not None:
        tok_scores, keep = tok_scores[valid], keep[valid]
    if keep.shape[0] == 0:
        return
    p = keep.shape[-1]
    nb = -(-p // block_size)
    idx = tok_scores.topk(min(CTL.topk, p), dim=-1).indices                    # [b, q, k]
    blk = torch.zeros(*idx.shape[:2], nb, dtype=torch.bool, device=idx.device)
    blk.scatter_(-1, idx // block_size, True)
    CTL.log.append(dict(attended=keep.sum(-1).float().mean().item(),
                        union_tokens=keep.any(0).sum(-1).float().mean().item(),
                        blocks_per_sibling=blk.sum(-1).float().mean().item(),
                        union_blocks=blk.any(0).sum(-1).float().mean().item()))


def collect_pages(n_layers):
    """CTL.pages (one [n, num_pages] entry per layer per decode step, in call order) -> bool
    [steps, layers, n, num_pages]: each sibling's own top-k pages."""
    if not CTL.pages or len(CTL.pages) % n_layers:
        raise ValueError(f"{len(CTL.pages)} recorded calls is not a multiple of {n_layers} layers")
    flat = torch.stack(CTL.pages)
    return flat.view(-1, n_layers, *flat.shape[1:])


def _shared_prefix_attention(module, query, key, value, attention_mask, scaling):
    """query [b, Hq, q, D]; key/value [b, Hkv, S, D] = this sibling's own tokens (the last q are the
    queries). Prefix K/V [1, Hkv, P, D] from CTL, shared by every sibling (grouped einsum, no copies)."""
    layer = getattr(module, "layer_idx", None)
    if layer is None:
        raise RuntimeError("sibyl_sparse needs attention modules with a layer_idx")
    kp, vp = CTL.prefix_kv[layer]
    b, hq, q, d = query.shape
    hkv, s = key.shape[1], key.shape[2]
    g = hq // hkv
    p = kp.shape[2]
    if attention_mask is not None:
        m = attention_mask[..., -q:, -s:]
        own_bias = m.float() if m.dtype != torch.bool else \
            torch.zeros(m.shape, device=m.device).masked_fill(~m, float("-inf"))
    else:  # mask skipped by the mask builder: plain causal over own tokens
        rows = torch.arange(s - q, s, device=query.device)[:, None]
        own_bias = torch.zeros(q, s, device=query.device).masked_fill(torch.arange(s, device=query.device) > rows,
                                                                       float("-inf"))
    restrict = CTL.active and CTL.mode != "dense" and q == 1          # decode steps only
    valid = CTL.row_valid.to(query.device) if (restrict and CTL.row_valid is not None) else None
    kpf, vpf, kf, vf = _prefix_float(kp), _prefix_float(vp), key.float(), value.float()   # this layer only
    step = max(1, ROW_BUDGET_BYTES // (b * hq * (p + s) * 4))
    outs = []
    for r0 in range(0, q, step):
        r1 = min(q, r0 + step)
        qg = query[:, :, r0:r1].reshape(b, hkv, g, r1 - r0, d).float()
        lp = torch.einsum("bhgqd,hpd->bhgqp", qg, kpf).mul_(scaling)            # [b, Hkv, g, rows, P]
        ls = torch.einsum("bhgqd,bhsd->bhgqs", qg, kf).mul_(scaling)            # [b, Hkv, g, rows, S]
        bias = own_bias[..., r0:r1, :]
        ls = ls + (bias.view(b, 1, 1, r1 - r0, s) if bias.dim() == 4 else bias)
        mx = torch.maximum(lp.amax(-1, keepdim=True), ls.amax(-1, keepdim=True))
        lp = lp.sub_(mx).exp_()                                                   # unnormalised probs
        ls = ls.sub_(mx).exp_()
        if restrict:
            den = lp.sum(-1, keepdim=True) + ls.sum(-1, keepdim=True)
            scores = (lp / den).sum((1, 2))                                       # [b, rows, P] oracle
            if CTL.selector is not None:
                scores = CTL.selector.select(layer, scores)
            keep = prefix_keep(scores, CTL.mode, CTL.topk, CTL.block_size, valid, CTL.bonus)
            _record(scores, keep, CTL.block_size, valid)
            lp = lp.mul_(keep[:, None, None])
        den = lp.sum(-1, keepdim=True) + ls.sum(-1, keepdim=True)
        o = (torch.einsum("bhgqp,hpd->bhgqd", lp, vpf) + torch.einsum("bhgqs,bhsd->bhgqd", ls, vf)) / den
        outs.append(o.reshape(b, hq, r1 - r0, d))
    out = torch.cat(outs, 2).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def capture_targets(layer, query, key, scaling, rows):
    """Teacher targets for indexer distillation: for the query rows `rows` of a full causal pass
    (query [1, Hq, T, D], key [1, Hkv, T, D], post-RoPE), the attention probabilities summed over heads and
    divided by Hq (so each row sums to 1 over its causal support). Stored in CTL.captured[layer]."""
    hq, hkv = query.shape[1], key.shape[1]
    rows = rows.to(query.device)            # a model split over GPUs (device_map) keeps layers on different devices
    q = query[0, :, rows - CTL.capture_offset].float()                  # [Hq, r, D]; rows are absolute positions
    k = key[0].float().repeat_interleave(hq // hkv, 0)                  # [Hq, T, D]
    logits = torch.einsum("hrd,htd->hrt", q, k) * scaling
    t = torch.arange(key.shape[2], device=query.device)
    logits = logits.masked_fill(t[None, None, :] > rows[None, :, None], float("-inf"))
    CTL.captured[layer] = torch.softmax(logits, -1).sum(0) / hq


def sibyl_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Same signature and return convention as transformers' attention functions."""
    if kwargs.get("sliding_window") is not None or kwargs.get("s_aux") is not None:
        raise NotImplementedError("sibyl_sparse supports full attention only (no sliding window / sinks)")
    if CTL.prefix_kv is None:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        if CTL.capture_rows is not None:
            capture_targets(module.layer_idx, query, key, scaling, CTL.capture_rows)
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, **kwargs)
    return _shared_prefix_attention(module, query, key, value, attention_mask, scaling)


def register():
    """Make attn_implementation="sibyl_sparse" available to from_pretrained / from_config."""
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

    AttentionInterface.register("sibyl_sparse", sibyl_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register("sibyl_sparse", sdpa_mask)
