"""Writes examples/jobs.csv: a fictional pool of 1,500 job postings, 90 applied (pos), 25 skipped (neg).

Each item has a hidden 'true fit'. The rules ranker sees it through heavy noise; the LLM ranker through
less noise and on a coarser scale. Positives are drawn mostly from high-fit items, like a real applicant.
Purely synthetic: no real jobs, people or scores.
"""

import csv
import random
from pathlib import Path

rng = random.Random(7)
rows = []
for i in range(1500):
    fit = rng.random()
    rules = round(min(100, max(0, 55 + 20 * (0.35 * fit + 0.65 * rng.random()) + rng.gauss(0, 4))))
    llm = round(min(100, max(0, 35 + 55 * (0.75 * fit + 0.25 * rng.random()))) / 5) * 5
    rows.append({"id": f"job-{i:04d}", "fit": fit, "rules": rules, "llm": llm})
by_fit = sorted(rows, key=lambda r: r["fit"])
pos = {r["id"] for r in rng.sample(by_fit[900:], 75) + rng.sample(by_fit[:900], 15)}
neg = {r["id"] for r in rng.sample([r for r in by_fit[:700] if r["id"] not in pos], 25)}
sample = {r["id"] for r in rng.sample(rows, 500)}
out = Path(__file__).with_name("jobs.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, ["id", "label", "in_sample", "rules", "llm"])
    w.writeheader()
    for r in rows:
        label = "pos" if r["id"] in pos else "neg" if r["id"] in neg else ""
        w.writerow(
            {
                "id": r["id"],
                "label": label,
                "in_sample": int(r["id"] in sample),
                "rules": r["rules"],
                "llm": r["llm"] if rng.random() > 0.01 else "",
            }
        )
print(f"wrote {out}")
