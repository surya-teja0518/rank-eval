"""rank-eval report ITEMS.csv --baseline COL --candidate COL [--top T] [--json]

CSV columns: id, label (pos / neg / empty), optional in_sample (1 = part of the uniform reference sample),
and one numeric column per ranker. An empty score cell = that ranker could not score the item.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict

from rank_eval.metrics import RankerMetrics, compare, ranker_metrics

POS = {"pos", "positive", "1", "true", "yes"}
NEG = {"neg", "negative", "0", "false", "no"}


def load(path: str, columns: list[str]):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty CSV")
    missing = [c for c in ("id", "label", *columns) if c not in rows[0]]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    pos = {r["id"] for r in rows if r["label"].strip().lower() in POS}
    neg = {r["id"] for r in rows if r["label"].strip().lower() in NEG}
    ref = {r["id"] for r in rows if r.get("in_sample", "").strip() == "1"} if "in_sample" in rows[0] else None
    scores = {c: {r["id"]: float(r[c]) for r in rows if r[c].strip()} for c in columns}
    return scores, pos, neg, (ref or None), len(rows)


def _f(x, fmt="{:.1f}"):
    return "-" if x is None else fmt.format(x)


def render(ms: list[RankerMetrics], paired, n_items: int, ref: int | None, top) -> str:
    lines = [
        f"items {n_items}"
        + (f" (reference sample {ref})" if ref else "")
        + f", positives {ms[0].positives}, negatives {ms[0].negatives}",
        "",
    ]
    head = f"{'ranker':<14}{'mean pct rank':>14}{'z':>7}{'AUC':>7}"
    if top is not None:
        head += f"{'recall@top':>12}{'top share':>11}{'lift':>7}{'lift z':>8}"
    lines.append(head)
    for m in ms:
        row = f"{m.name:<14}{m.mean_pct_rank:>14.1f}{m.mpr_z:>7.2f}{_f(m.auc, '{:.2f}'):>7}"
        if top is not None:
            row += (
                f"{_f(m.recall_top and 100 * m.recall_top, '{:.0f}%'):>12}"
                f"{_f(m.top_share and 100 * m.top_share, '{:.0f}%'):>11}"
                f"{_f(m.lift, '{:.2f}x'):>7}{_f(m.lift_z, '{:.2f}'):>8}"
            )
        lines.append(row)
    if paired:
        lines += [
            "",
            (
                f"paired ({ms[1].name} - {ms[0].name}, {paired.n} positives): "
                f"{paired.mean_diff:+.1f} pct points, 95% CI [{paired.ci_low:+.1f}, {paired.ci_high:+.1f}], "
                f"one-sided p = {paired.p_le_zero:.3f}"
            ),
        ]
    if ms[0].auc is None:
        lines.append("AUC needs >= 10 scored negatives.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="rank-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="compare two rankers on one CSV")
    r.add_argument("csv")
    r.add_argument("--baseline", required=True, help="score column of the ranker to beat")
    r.add_argument("--candidate", required=True, help="score column of the new ranker")
    r.add_argument("--top", type=float, help="scores >= TOP form the top band (enables recall@top and lift)")
    r.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0, reproducible)")
    r.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        scores, pos, neg, ref, n = load(a.csv, [a.baseline, a.candidate])
        ms = [ranker_metrics(c, scores[c], pos, neg, ref, a.top) for c in (a.baseline, a.candidate)]
        paired = compare(ms[0], ms[1], seed=a.seed)
    except (OSError, ValueError, KeyError) as e:
        print(f"rank-eval: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if a.json:
        out = {
            "items": n,
            "reference": len(ref) if ref else None,
            "rankers": [{k: v for k, v in asdict(m).items() if k != "ranks"} for m in ms],
            "paired": asdict(paired),
        }
        print(json.dumps(out, indent=2))
    else:
        print(render(ms, paired, n, len(ref) if ref else None, a.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
