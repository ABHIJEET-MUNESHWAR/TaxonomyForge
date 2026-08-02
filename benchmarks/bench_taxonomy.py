"""Measured performance and empirical complexity of the induction kernels.

Every Big-O claim in the README is checked here against real timings: each kernel
runs at several corpus sizes and a least-squares fit on the log-log curve gives
the empirical exponent. If a kernel silently regresses from linear to quadratic,
`--check` exits non-zero and CI fails.

Two claims deserve the extra scrutiny this file gives them. `select_k` sweeps
`k_min..k_max` and is the dominant cost of an induction, so its exponent is the
one that decides whether a retrain is a background job or an outage. And
`diff_versions` is `O(P x C)` in the node counts - fine at a hundred themes, and
the reason `max_children` is bounded rather than left to grow.

Run:  python3 -m benchmarks.bench_taxonomy            # table
      python3 -m benchmarks.bench_taxonomy --check    # table + complexity gate
      python3 -m benchmarks.bench_taxonomy --json     # machine readable
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from taxonomyforge.domain.calibration import calibrate
from taxonomyforge.domain.classify import classify_matrix, classify_records
from taxonomyforge.domain.cluster import kmeans, select_k, silhouette
from taxonomyforge.domain.embedding import HashingEmbedder
from taxonomyforge.domain.evolution import diff_versions
from taxonomyforge.domain.hierarchy import LeafSpec, build_hierarchy
from taxonomyforge.domain.model import (
    FeedbackRecord,
    NodeId,
    RecordId,
    SourceKind,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
)
from taxonomyforge.domain.overrides import Override, OverrideKind, replay
from taxonomyforge.domain.quality import build_report
from taxonomyforge.domain.reasons import mine_corpus

SIZES = (500, 1_000, 2_000, 4_000)
DIM = 256
K = 8
TENANT = TenantId("bench")


# --------------------------------------------------------------------- timing #


@dataclass(frozen=True, slots=True)
class Measurement:
    """One kernel at one input size."""

    name: str
    size: int
    items: int
    repeats: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float

    @property
    def per_item_us(self) -> float:
        return (self.mean_ms * 1_000.0) / self.items if self.items else 0.0

    @property
    def throughput(self) -> float:
        return self.items / (self.mean_ms / 1_000.0) if self.mean_ms > 0 else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "size": self.size,
            "items": self.items,
            "repeats": self.repeats,
            "mean_ms": round(self.mean_ms, 4),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "per_item_us": round(self.per_item_us, 4),
            "throughput_per_s": round(self.throughput, 1),
        }


def measure(name: str, fn: Callable[[], Any], *, size: int, items: int, repeats: int = 5, warmup: int = 1):
    """Time `fn` with the garbage collector disabled.

    A collection landing inside a sample would be attributed to the kernel, and
    at these durations one collection is larger than the signal.
    """
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1_000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    ordered = sorted(samples)
    return Measurement(
        name=name,
        size=size,
        items=items,
        repeats=repeats,
        mean_ms=statistics.fmean(samples),
        p50_ms=statistics.median(samples),
        p95_ms=ordered[min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)],
        min_ms=ordered[0],
    )


def scaling_exponent(sizes: Sequence[float], times: Sequence[float]) -> float:
    """Least-squares slope of log(time) against log(size).

    The slope is the empirical exponent b in t ~ n^b: ~1.0 for a linear pass,
    ~2.0 for a quadratic one. Timing noise makes this approximate, which is why
    the gate below allows generous headroom.
    """
    usable = [(s, t) for s, t in zip(sizes, times, strict=True) if s > 0 and t > 0]
    if len(usable) < 2:
        return 0.0
    xs = [math.log(s) for s, _ in usable]
    ys = [math.log(t) for _, t in usable]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    return numerator / denominator if denominator else 0.0


# -------------------------------------------------------------------- corpus #

THEMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("export", ("csv export", "report download", "large file", "excel sheet", "pdf export")),
    ("billing", ("double charge", "invoice error", "refund request", "card declined", "subscription price")),
    ("crash", ("app crash", "login screen", "white screen", "force close", "startup freeze")),
    ("search", ("no results", "search box", "wrong ranking", "filter broken", "slow query")),
    ("onboarding", ("setup wizard", "sso login", "invite link", "team seats", "first import")),
    ("mobile", ("android build", "ios notification", "offline mode", "tablet layout", "battery drain")),
    ("api", ("rate limit", "webhook retry", "auth token", "pagination bug", "sdk version")),
    ("support", ("slow reply", "chat transcript", "escalation path", "help article", "phone queue")),
)

MARKERS = ("because", "since", "every time", "whenever", "so that")
COMPLAINTS = ("fails", "is broken", "times out", "keeps happening", "never works", "is unusable")


def synthetic_texts(size: int, *, seed: int = 17) -> tuple[list[str], list[int]]:
    """Feedback-shaped text with a known theme label per record.

    Real text, not lorem ipsum: the reason miner keys off sentence structure and
    discourse markers, so timing it on random tokens would measure nothing.
    """
    rng = random.Random(seed)
    texts: list[str] = []
    labels: list[int] = []
    for index in range(size):
        theme_index = index % len(THEMES)
        _name, phrases = THEMES[theme_index]
        phrase = rng.choice(phrases)
        other = rng.choice(THEMES[(theme_index + 1) % len(THEMES)][1])
        texts.append(
            f"the {phrase} {rng.choice(COMPLAINTS)} {rng.choice(MARKERS)} "
            f"the {other} is involved, and i cannot finish my work."
        )
        labels.append(theme_index)
    return texts, labels


# ------------------------------------------------------------------- fixture #


@dataclass(slots=True)
class Fixture:
    """One built corpus and everything derived from it, computed once per size."""

    size: int
    texts: list[str]
    labels: list[int]
    records: tuple[FeedbackRecord, ...]
    embedder: HashingEmbedder
    matrix: np.ndarray
    vectors: tuple[Vector, ...]
    record_ids: tuple[RecordId, ...]
    assignments: np.ndarray
    leaves: tuple[LeafSpec, ...]
    nodes: tuple = ()
    previous: TaxonomyVersion | None = None
    overrides: tuple[Override, ...] = ()
    scores: list[float] = field(default_factory=list)
    outcomes: list[bool] = field(default_factory=list)
    predicted: dict[str, str] = field(default_factory=dict)
    golden: dict[str, str] = field(default_factory=dict)


def make_fixture(size: int, *, seed: int = 17) -> Fixture:
    texts, labels = synthetic_texts(size, seed=seed)
    base = datetime(2024, 1, 1, tzinfo=UTC)
    records = tuple(
        FeedbackRecord(
            id=RecordId(f"b-{index}"),
            tenant_id=TENANT,
            text=text,
            source=SourceKind.SUPPORT_TICKET,
            created_at=base + timedelta(minutes=index),
        )
        for index, text in enumerate(texts)
    )
    embedder = HashingEmbedder(dim=DIM)
    matrix = embedder.encode_matrix(texts)
    vectors = tuple(Vector.of(row) for row in matrix)
    result = kmeans(matrix, K, seed=seed)
    centroids = np.asarray(result.centroids, dtype=np.float64)

    leaves = tuple(
        LeafSpec(
            label=f"{THEMES[index % len(THEMES)][0]} theme {index}",
            description="benchmark leaf",
            centroid=Vector.of(centroids[index]),
            size=int(np.count_nonzero(result.labels == index)),
        )
        for index in range(centroids.shape[0])
    )
    hierarchy = build_hierarchy(leaves, VersionId("bench-v2"))
    previous_hierarchy = build_hierarchy(leaves, VersionId("bench-v1"), salt="prev")
    previous = TaxonomyVersion(
        id=VersionId("bench-v1"),
        tenant_id=TENANT,
        nodes=previous_hierarchy.nodes,
        created_at=base,
    )

    leaf_ids = hierarchy.leaf_ids
    predicted = {f"b-{index}": leaf_ids[int(result.labels[index])].value for index in range(size)}
    # Nine in ten agree: a perfect oracle would make the F1 kernel skip work a
    # real one has to do.
    rng = random.Random(seed)
    golden = {
        key: (value if rng.random() < 0.9 else leaf_ids[rng.randrange(len(leaf_ids))].value)
        for key, value in predicted.items()
    }
    scores = [0.35 + 0.6 * rng.random() for _ in range(size)]
    outcomes = [predicted[f"b-{index}"] == golden[f"b-{index}"] for index in range(size)]

    overrides = tuple(
        Override(
            id=f"o-{index}",
            tenant_id=TENANT,
            kind=OverrideKind.PIN_LABEL,
            created_at=base,
            node_ids=(NodeId(leaf_ids[index % len(leaf_ids)].value),),
            label=f"Pinned theme {index}",
        )
        for index in range(min(16, len(leaf_ids)))
    )

    return Fixture(
        size=size,
        texts=texts,
        labels=labels,
        records=records,
        embedder=embedder,
        matrix=matrix,
        vectors=vectors,
        record_ids=tuple(record.id for record in records),
        assignments=result.labels,
        leaves=leaves,
        nodes=hierarchy.nodes,
        previous=previous,
        overrides=overrides,
        scores=scores,
        outcomes=outcomes,
        predicted=predicted,
        golden=golden,
    )


# -------------------------------------------------------------------- kernels #


@dataclass(frozen=True, slots=True)
class Kernel:
    """One benchmarked operation and the complexity it claims."""

    name: str
    claim: str
    exponent_limit: float
    run: Callable[[Fixture], Callable[[], Any]]
    items: Callable[[Fixture], int] = lambda f: f.size


KERNELS: tuple[Kernel, ...] = (
    Kernel(
        "embed_batch",
        "O(n x t) for t tokens",
        1.25,
        lambda f: lambda: f.embedder.encode_matrix(f.texts),
    ),
    Kernel(
        "mine_reasons",
        "O(n x t log t)",
        1.35,
        lambda f: lambda: mine_corpus(f.records, top_k=3),
    ),
    Kernel(
        "kmeans_fixed_k",
        "O(i x n x k x d)",
        1.35,
        lambda f: lambda: kmeans(f.matrix, K, seed=17),
    ),
    Kernel(
        "silhouette",
        "O(c^2 x d) after sub-sampling",
        1.35,
        lambda f: lambda: silhouette(f.matrix, f.assignments),
    ),
    Kernel(
        "select_k",
        "O(sum_k i x n x k x d)",
        1.45,
        lambda f: lambda: select_k(f.matrix, k_min=2, k_max=6, seed=17),
    ),
    Kernel(
        "build_hierarchy",
        "O(L^2 x d) for L leaves",
        1.25,
        lambda f: lambda: build_hierarchy(f.leaves, VersionId("bench-v3")),
        lambda f: len(f.leaves),
    ),
    Kernel(
        "diff_versions",
        "O(P x C x d) for P,C nodes",
        1.25,
        lambda f: (
            lambda: diff_versions(
                f.previous,
                f.nodes,
                VersionId("bench-v2"),
                previous_assignments=f.predicted,
                candidate_assignments=f.golden,
            )
        ),
    ),
    Kernel(
        "classify_matrix",
        "O(n x m x d)",
        1.3,
        lambda f: lambda: classify_matrix(f.matrix, f.nodes),
    ),
    Kernel(
        "classify_records",
        "O(n x m x d) + n objects",
        1.3,
        lambda f: lambda: classify_records(f.record_ids, f.vectors, f.nodes),
    ),
    Kernel(
        "calibrate_platt",
        "O(i x n)",
        1.3,
        lambda f: lambda: calibrate(f.scores, f.outcomes, method="platt"),
    ),
    Kernel(
        "calibrate_isotonic",
        "O(n log n)",
        1.3,
        lambda f: lambda: calibrate(f.scores, f.outcomes, method="isotonic"),
    ),
    Kernel(
        "quality_report",
        "O(n + m)",
        1.25,
        lambda f: lambda: build_report(f.predicted, f.golden, total_records=f.size),
    ),
    Kernel(
        "override_replay",
        "O(V x N) for V overrides",
        1.25,
        lambda f: lambda: replay(f.nodes, f.overrides),
        lambda f: max(len(f.overrides), 1),
    ),
)


# ------------------------------------------------------------------- driving #


def run_suite(sizes: Sequence[int] = SIZES, *, repeats: int = 5) -> dict[str, list[Measurement]]:
    results: dict[str, list[Measurement]] = {kernel.name: [] for kernel in KERNELS}
    for size in sizes:
        fixture = make_fixture(size)
        for kernel in KERNELS:
            repeat = repeats if size <= 2_000 else max(3, repeats - 2)
            results[kernel.name].append(
                measure(kernel.name, kernel.run(fixture), size=size, items=kernel.items(fixture), repeats=repeat)
            )
    return results


def format_table(results: dict[str, list[Measurement]]) -> str:
    header = f"{'kernel':<22}{'records':>9}{'items':>8}{'mean ms':>10}{'p95 ms':>9}{'us/item':>9}{'items/s':>13}"
    lines = [header, "-" * len(header)]
    for kernel in KERNELS:
        for measurement in results[kernel.name]:
            lines.append(
                f"{measurement.name:<22}{measurement.size:>9}{measurement.items:>8}"
                f"{measurement.mean_ms:>10.3f}{measurement.p95_ms:>9.3f}"
                f"{measurement.per_item_us:>9.3f}{measurement.throughput:>13,.0f}"
            )
    return "\n".join(lines)


def format_scaling(results: dict[str, list[Measurement]]) -> tuple[str, list[dict[str, object]]]:
    header = f"{'kernel':<22}{'claim':<32}{'exponent':>10}{'limit':>8}  verdict"
    lines = [header, "-" * len(header)]
    rows: list[dict[str, object]] = []
    for kernel in KERNELS:
        measurements = results[kernel.name]
        exponent = scaling_exponent([m.size for m in measurements], [m.mean_ms for m in measurements])
        ok = exponent <= kernel.exponent_limit
        lines.append(
            f"{kernel.name:<22}{kernel.claim:<32}{exponent:>10.2f}{kernel.exponent_limit:>8.2f}  "
            f"{'PASS' if ok else 'FAIL'}"
        )
        rows.append({"kernel": kernel.name, "claim": kernel.claim, "exponent": round(exponent, 3), "ok": ok})
    return "\n".join(lines), rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TaxonomyForge kernel benchmarks")
    parser.add_argument("--check", action="store_true", help="fail if a complexity claim regresses")
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    args = parser.parse_args(argv)

    results = run_suite(args.sizes, repeats=args.repeats)
    scaling_text, scaling_rows = format_scaling(results)

    if args.json:
        payload = {
            "measurements": [m.as_dict() for kernel in KERNELS for m in results[kernel.name]],
            "scaling": scaling_rows,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_table(results))
        print()
        print(scaling_text)

    failures = [row for row in scaling_rows if not row["ok"]]
    if args.check and failures:
        print(f"\n{len(failures)} complexity claim(s) regressed: {[row['kernel'] for row in failures]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
