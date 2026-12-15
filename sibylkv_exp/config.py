"""Explicit, validated experiment configurations and sweep grids.

One ExperimentConfig fully determines one `scripts/measure_overlap.py` run, including the
seed and the output filename stem (`run_id`). A SweepSpec expands a grid over
workload / siblings / top-k ratio / block size / prefix length / seed into configs.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import pathlib
from dataclasses import dataclass
from typing import Optional

from .workloads import DEFAULT_QUESTIONS

WORKLOADS = ("best_of_n", "many_questions")
# Seed first so that a partially finished sweep still holds complete grids for the early seeds.
# question / questions_file are axes because each is valid for one workload only (one grid per workload).
GRID_AXES = ("seed", "doc", "workload", "siblings", "topk_ratio", "block_size", "prefix_tokens",
             "question", "questions_file")


def doc_label(doc) -> str:
    """Short, filesystem-safe name for a document path; None is measure_overlap.py's default."""
    if doc is None:
        return "asyncio"
    stem = pathlib.Path(doc.rstrip("/\\")).stem or "doc"
    return "".join(c if c.isalnum() else "_" for c in stem)[:24]


# Fields added after sweeps had already run, with their defaults: left out of the run_id hash while
# at the default, so existing results keep their ids.
HASH_IF_SET = {"save_selections": False, "sibling_batch": 0}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ExperimentConfig:
    workload: str = "best_of_n"
    siblings: int = 8
    topk_ratio: float = 0.03125      # fraction of the shared prefix selected per sibling (512 / 16384)
    block_size: int = 64
    prefix_tokens: int = 16384       # document truncated to this many tokens
    seed: int = 0
    steps: int = 128
    temperature: float = 0.8
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    doc: Optional[str] = None        # file/dir; None = measure_overlap.py's default (asyncio sources)
    question: Optional[str] = None   # best_of_n only; None = measure_overlap.py's default
    questions_file: Optional[str] = None  # many_questions only; one question per line (None = built-in bank)
    chunk: int = 2048
    save_selections: bool = False    # also write each sibling's top-k token ids at a few steps (for replay)
    sibling_batch: int = 0           # decode siblings this many at a time (0 = all at once); for memory

    def __post_init__(self):
        def bad(msg):
            raise ConfigError(f"{self.workload}/n{self.siblings}/k{self.topk_ratio}/b{self.block_size}"
                              f"/p{self.prefix_tokens}/s{self.seed}: {msg}")

        def is_int(x):
            return isinstance(x, int) and not isinstance(x, bool)

        if self.workload not in WORKLOADS:
            bad(f"workload must be one of {WORKLOADS}")
        for name in ("siblings", "block_size", "prefix_tokens", "seed", "steps", "chunk", "sibling_batch"):
            if not is_int(getattr(self, name)):
                bad(f"{name} must be an int")
        if self.siblings < 2:
            bad("siblings must be >= 2 (overlap is undefined for one request)")
        if not isinstance(self.topk_ratio, (int, float)) or isinstance(self.topk_ratio, bool) \
                or not 0 < self.topk_ratio <= 1:
            bad("topk_ratio must be in (0, 1]")
        if self.block_size < 1 or self.steps < 1 or self.chunk < 1 or self.seed < 0 or self.sibling_batch < 0:
            bad("block_size, steps, chunk must be >= 1 and seed, sibling_batch >= 0")
        if not isinstance(self.save_selections, bool):
            bad("save_selections must be true or false")
        if self.prefix_tokens < self.block_size:
            bad("prefix_tokens must be >= block_size")
        if not isinstance(self.temperature, (int, float)) or self.temperature <= 0:
            bad("temperature must be > 0")
        if self.workload == "many_questions":
            if self.question is not None:
                bad("`question` is for best_of_n; many_questions takes `questions_file` or the built-in bank")
            if self.questions_file is None and self.siblings > len(DEFAULT_QUESTIONS):
                bad(f"built-in bank has {len(DEFAULT_QUESTIONS)} questions; pass questions_file for more siblings")
        elif self.questions_file is not None:
            bad("`questions_file` only applies to many_questions")

    @property
    def topk(self) -> int:
        """Tokens selected per sibling (what measure_overlap.py's --topk takes)."""
        return max(1, round(self.topk_ratio * self.prefix_tokens))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def run_id(self) -> str:
        """Deterministic, filesystem-safe name: readable axes + hash of the FULL config.
        The document is named only when set, so runs on the default document keep their ids, and fields
        added later (HASH_IF_SET) enter the hash only when changed from their default, for the same reason."""
        d = {k: v for k, v in self.to_dict().items() if not (k in HASH_IF_SET and v == HASH_IF_SET[k])}
        digest = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
        doc = f"_{doc_label(self.doc)}" if self.doc is not None else ""
        return (f"{self.workload}_n{self.siblings}_k{self.topk_ratio:g}_b{self.block_size}"
                f"_p{self.prefix_tokens}_s{self.seed}{doc}_{digest}")

    def cli_args(self, outdir: str) -> list:
        """Arguments for scripts/measure_overlap.py. Output lands at <outdir>/overlap_<run_id>.*"""
        a = ["--model", self.model, "--workload", self.workload, "--siblings", str(self.siblings),
             "--steps", str(self.steps), "--topk", str(self.topk), "--block-size", str(self.block_size),
             "--temperature", repr(float(self.temperature)), "--chunk", str(self.chunk),
             "--seed", str(self.seed), "--prefix-tokens", str(self.prefix_tokens),
             "--tag", self.run_id, "--outdir", str(outdir)]
        for flag, val in (("--doc", self.doc), ("--question", self.question),
                          ("--questions-file", self.questions_file)):
            if val is not None:
                a += [flag, val]
        if self.sibling_batch:
            a += ["--sibling-batch", str(self.sibling_batch)]
        if self.save_selections:
            a.append("--save-selections")
        return a

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        extra = set(d) - known
        if extra:
            raise ConfigError(f"unknown config keys: {sorted(extra)}")
        return cls(**d)


@dataclass(frozen=True)
class SweepSpec:
    """name + `base` (fixed ExperimentConfig fields) + `grid` (axis -> list of values).

    `reference` optionally names the grid point analysis holds fixed when varying one axis.
    """
    name: str
    base: dict
    grid: dict
    reference: dict
    extra_grids: tuple = ()   # further grids, unioned with `grid` (e.g. one-axis-at-a-time slices)

    @property
    def grids(self) -> list:
        return [self.grid, *self.extra_grids]

    def __post_init__(self):
        if not self.name or any(c in self.name for c in "/\\ "):
            raise ConfigError("sweep name must be non-empty with no spaces or slashes")
        fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
        for k in self.base:
            if k not in fields:
                raise ConfigError(f"unknown base key {k!r}")
        for grid in self.grids:
            for k, v in grid.items():
                if k not in GRID_AXES:
                    raise ConfigError(f"grid axis {k!r} not in {GRID_AXES}")
                if k in self.base:
                    raise ConfigError(f"{k!r} is in both base and grid")
                if not isinstance(v, list) or not v:
                    raise ConfigError(f"grid axis {k!r} must be a non-empty list")
        for k in self.reference:
            if k not in GRID_AXES or k in ("question", "questions_file"):
                raise ConfigError(f"reference key {k!r} not in {GRID_AXES}")

    @classmethod
    def from_dict(cls, d: dict) -> "SweepSpec":
        extra = set(d) - {"name", "base", "grid", "grids", "reference", "description"}
        if extra:
            raise ConfigError(f"unknown sweep keys: {sorted(extra)}")
        if "name" not in d:
            raise ConfigError("sweep needs a name")
        if "grid" in d and "grids" in d:
            raise ConfigError("use either `grid` or `grids`, not both")
        grids = [dict(g) for g in d["grids"]] if "grids" in d else [dict(d.get("grid", {}))]
        if not grids:
            raise ConfigError("`grids` must not be empty")
        return cls(d["name"], dict(d.get("base", {})), grids[0], dict(d.get("reference", {})),
                   tuple(grids[1:]))

    @classmethod
    def load(cls, path) -> "SweepSpec":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text()))

    def to_dict(self) -> dict:
        return dict(name=self.name, base=self.base, grids=self.grids, reference=self.reference)

    def expand(self) -> list:
        """All configs, deterministic order, duplicates (same run_id) dropped."""
        out, seen = [], set()
        for grid in self.grids:
            axes = [a for a in GRID_AXES if a in grid]
            for combo in itertools.product(*(grid[a] for a in axes)):
                cfg = ExperimentConfig.from_dict({**self.base, **dict(zip(axes, combo))})
                if cfg.run_id not in seen:
                    seen.add(cfg.run_id)
                    out.append(cfg)
        return out
