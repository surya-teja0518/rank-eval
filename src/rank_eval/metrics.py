"""Does ranker B order items better than ranker A, measured against real human decisions?

The setting: a system ranks a large pool of items (job postings, leads, documents). A human acts on a few
(positives: applied, bought, clicked) and explicitly rejects a few (negatives). Most items stay unlabelled.
That rules out precision/recall on a held-out test set, so these metrics use the whole pool as reference:

  mean percentile rank  where the positives land in the pool's score distribution (50 = random, 100 = top)
  AUC                   P(random positive scores above random negative); ties count half
  recall@top            share of positives the ranker puts in its top band
  lift                  recall@top / share of the pool in the top band (1.0 = no better than random banding)
  paired bootstrap      candidate minus baseline percentile rank on the SAME positives, with a 95% CI

Reference sample: scoring a whole pool with an LLM can be expensive. Mark a uniform random sample of the
pool with in_sample=1 and percentiles + top share are measured against it: an unbiased estimate of the
whole-pool value, so only labelled items + the sample need a score.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field

MIN_NEGATIVES = 10  # below this, AUC is reported as None (too noisy to read)
BOOTSTRAP_RESAMPLES = 10_000


def pct_rank(score: float, reference: list[float]) -> float:
    """Mid-rank percentile of score within reference: ties count half, so equal scores neither flatter nor punish."""
    below = sum(1 for s in reference if s < score)
    equal = sum(1 for s in reference if s == score)
    return 100.0 * (below + 0.5 * equal) / len(reference)


def auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUC: fraction of (positive, negative) pairs ordered correctly; ties count half."""
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def mpr_z(mean_pct_rank: float, n: int) -> float:
    """z-score of a mean percentile rank against random ranking (percentiles ~ Uniform(0,100), sd = 100/sqrt(12))."""
    return (mean_pct_rank - 50.0) / (100.0 / math.sqrt(12) / math.sqrt(n))


def lift_z(hits: int, n: int, top_share: float) -> float | None:
    """Binomial z of hits-in-top-band against the rate random banding would give."""
    if not 0 < top_share < 1:
        return None
    return (hits - n * top_share) / math.sqrt(n * top_share * (1 - top_share))


@dataclass
class RankerMetrics:
    name: str
    positives: int
    mean_pct_rank: float
    mpr_z: float
    auc: float | None = None
    negatives: int = 0
    recall_top: float | None = None
    top_share: float | None = None
    lift: float | None = None
    lift_z: float | None = None
    ranks: dict[str, float] = field(default_factory=dict, repr=False)  # positive id -> percentile


@dataclass
class PairedTest:
    n: int
    mean_diff: float
    ci_low: float
    ci_high: float
    p_le_zero: float  # one-sided: share of resamples where the candidate did NOT beat the baseline


def ranker_metrics(
    name: str,
    scores: dict[str, float],
    positives: set[str],
    negatives: set[str] = frozenset(),
    reference: set[str] | None = None,
    top: float | None = None,
) -> RankerMetrics:
    """scores: item id -> score (missing = unscored, left out). top: scores >= top form the top band."""
    pos_ids = [i for i in positives if i in scores]
    if not pos_ids:
        raise ValueError(f"{name}: no scored positives")
    ref = [scores[i] for i in (reference if reference is not None else scores) if i in scores]
    if not ref:
        raise ValueError(f"{name}: empty reference set")
    ranks = {i: pct_rank(scores[i], ref) for i in pos_ids}
    mpr = statistics.fmean(ranks.values())
    m = RankerMetrics(name, len(pos_ids), mpr, mpr_z(mpr, len(pos_ids)), ranks=ranks)
    neg = [scores[i] for i in negatives if i in scores]
    m.negatives = len(neg)
    if len(neg) >= MIN_NEGATIVES:
        m.auc = auc([scores[i] for i in pos_ids], neg)
    if top is not None:
        hits = sum(1 for i in pos_ids if scores[i] >= top)
        m.recall_top = hits / len(pos_ids)
        m.top_share = sum(1 for s in ref if s >= top) / len(ref)
        m.lift = m.recall_top / m.top_share if m.top_share else None
        m.lift_z = lift_z(hits, len(pos_ids), m.top_share)
    return m


def paired_bootstrap(diffs: list[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> PairedTest:
    """Resample the positives (not the two rankers separately), so each item is compared with itself."""
    if not diffs:
        raise ValueError("no paired positives")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(resamples))
    return PairedTest(
        n=n,
        mean_diff=statistics.fmean(diffs),
        ci_low=means[int(0.025 * resamples)],
        ci_high=means[int(0.975 * resamples) - 1],
        p_le_zero=sum(m <= 0 for m in means) / resamples,
    )


def compare(baseline: RankerMetrics, candidate: RankerMetrics, seed: int = 0) -> PairedTest:
    both = sorted(baseline.ranks.keys() & candidate.ranks.keys())
    return paired_bootstrap([candidate.ranks[i] - baseline.ranks[i] for i in both], seed=seed)
