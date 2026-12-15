"""Workload construction, torch-free so it can be unit-tested anywhere.

best_of_n:       n siblings share the whole prompt (document + one question) and differ only by sampling.
many_questions:  n siblings share the document (the long prefix) but each asks a DIFFERENT question,
                 so their suffixes differ in content and length.
"""
from __future__ import annotations

import pathlib
import random

DEFAULT_QUESTIONS = (
    "Summarize the main purpose of this document in three sentences.",
    "List the most important classes or components and what each is responsible for.",
    "Which parts of this document deal with error handling? Explain how.",
    "Describe the control flow from the main entry point to the final result.",
    "What are the key data structures and how are they used?",
    "Identify any concurrency or synchronization mechanisms and explain them.",
    "What configuration options or tunable parameters are described?",
    "Point out potential bugs, edge cases, or fragile assumptions.",
    "How would you write a unit test for the most central function? Be specific.",
    "Explain how resources are acquired and released.",
    "What external dependencies or interfaces does this document rely on?",
    "Describe how timeouts and cancellation are handled.",
    "Which parts are performance-critical and why?",
    "Explain the naming conventions and design patterns used.",
    "What would be the hardest part to change or extend, and why?",
    "Write a short FAQ (three questions with answers) for a new reader.",
)


def load_questions(path) -> list:
    """One question per non-empty line."""
    qs = [l.strip() for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not qs:
        raise ValueError(f"no questions in {path}")
    return qs


def select_questions(bank, n: int, seed: int) -> list:
    """n distinct questions, deterministic in (bank, seed). Nested: the first m of the n=M pick are
    the n=m pick, so sibling-count curves compare like with like."""
    bank = list(bank)
    if n > len(bank):
        raise ValueError(f"need {n} questions, bank has {len(bank)}")
    order = list(range(len(bank)))
    random.Random(seed).shuffle(order)
    return [bank[i] for i in order[:n]]


def common_prefix_len(seqs) -> int:
    """Length of the longest token prefix shared by all sequences, capped at min(len) - 1 so that
    every sequence keeps at least one suffix token (its logits seed decoding)."""
    shortest = min(len(s) for s in seqs)
    n = 0
    while n < shortest - 1 and all(s[n] == seqs[0][n] for s in seqs):
        n += 1
    return n


def split_shared_prefix(prompts):
    """prompts: per-sibling token id lists -> (shared_prefix_ids, [suffix_ids per sibling]).
    Splitting on the actual common token prefix is robust to tokenizer merges at the boundary."""
    p = common_prefix_len(prompts)
    return list(prompts[0][:p]), [list(s[p:]) for s in prompts]


def build_suffix_batch(suffixes, pad_id: int, prefix_len: int) -> dict:
    """Left-pad ragged suffixes into one batch that follows the shared prefix.

    Padding sits BETWEEN prefix and suffix, so the last column is a real token for every sibling
    (logits[:, -1] is valid) and decode steps simply append. Pads are masked out of attention and
    real tokens keep their true positions, so a padded sibling sees the same context as an unpadded one.

    Returns input_ids [n][S], attention_mask [n][S] (suffix part only), position_ids [n][S],
    lengths [n] (real suffix lengths; next decode position for sibling i is prefix_len + lengths[i] + t).
    """
    lengths = [len(s) for s in suffixes]
    if min(lengths) < 1:
        raise ValueError("every sibling needs at least one suffix token")
    S = max(lengths)
    ids, mask, pos = [], [], []
    for s in suffixes:
        pad = S - len(s)
        ids.append([pad_id] * pad + list(s))
        mask.append([0] * pad + [1] * len(s))
        pos.append([prefix_len] * pad + list(range(prefix_len, prefix_len + len(s))))
    return dict(input_ids=ids, attention_mask=mask, position_ids=pos, lengths=lengths)
