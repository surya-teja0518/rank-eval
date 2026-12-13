import json
import math
import random
from pathlib import Path

import pytest

from rank_eval import auc, compare, paired_bootstrap, pct_rank, ranker_metrics
from rank_eval.cli import main
from rank_eval.metrics import lift_z, mpr_z

EX = Path(__file__).parent.parent / "examples" / "jobs.csv"


def test_pct_rank_midrank_ties():
    assert pct_rank(80, [70, 80, 90, 100]) == 37.5
    assert pct_rank(50, [50, 50]) == 50.0
    assert pct_rank(101, [1, 2, 3]) == 100.0


def test_auc_perfect_random_and_ties():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([5], [5]) == 0.5


def test_mpr_z_is_zero_at_random():
    assert mpr_z(50.0, 100) == 0.0
    assert mpr_z(60.0, 100) == pytest.approx(10 / (100 / math.sqrt(12) / 10))


def test_lift_z():
    assert lift_z(10, 100, 0.1) == 0.0
    assert lift_z(5, 10, 0.0) is None


def test_random_ranker_scores_near_50():
    rng = random.Random(1)
    scores = {str(i): rng.random() for i in range(4000)}
    pos = set(rng.sample(sorted(scores), 400))
    m = ranker_metrics("rand", scores, pos)
    assert 46 < m.mean_pct_rank < 54 and abs(m.mpr_z) < 2.5


def test_reference_sample_estimates_full_pool():
    rng = random.Random(2)
    scores = {str(i): rng.gauss(0, 1) + (1.0 if i < 200 else 0) for i in range(3000)}
    pos = {str(i) for i in range(0, 200, 2)}
    full = ranker_metrics("full", scores, pos)
    sample = set(rng.sample(sorted(scores), 600))
    est = ranker_metrics("est", scores, pos, reference=sample)
    assert abs(full.mean_pct_rank - est.mean_pct_rank) < 3


def test_top_band_recall_share_lift():
    scores = {"a": 90, "b": 80, "c": 50, "d": 40, "e": 30}
    m = ranker_metrics("x", scores, {"a", "c"}, top=78)
    assert (m.recall_top, m.top_share, m.lift) == (0.5, 0.4, 1.25)


def test_auc_needs_ten_negatives():
    scores = {str(i): i for i in range(30)}
    assert ranker_metrics("x", scores, {"29"}, {str(i) for i in range(9)}).auc is None
    assert ranker_metrics("x", scores, {"29"}, {str(i) for i in range(10)}).auc == 1.0


def test_unscored_items_are_left_out_not_zeroed():
    m = ranker_metrics("x", {"a": 10, "b": 20}, {"a", "missing"})
    assert m.positives == 1


def test_no_positives_raises():
    with pytest.raises(ValueError):
        ranker_metrics("x", {"a": 1}, {"zzz"})


def test_paired_bootstrap_is_reproducible_and_brackets_mean():
    diffs = [5, 10, -2, 8, 3, 7, 1, 9]
    a, b = paired_bootstrap(diffs, seed=0), paired_bootstrap(diffs, seed=0)
    assert a == b and a.ci_low < a.mean_diff < a.ci_high and a.p_le_zero < 0.05


def test_paired_bootstrap_no_effect():
    t = paired_bootstrap([-10, -5, 0, 5, 10] * 40, seed=1)  # symmetric around zero
    assert t.mean_diff == 0 and t.ci_low < 0 < t.ci_high and 0.3 < t.p_le_zero < 0.7


def test_compare_uses_only_shared_positives():
    base = ranker_metrics("b", {"a": 1, "b": 2, "c": 3}, {"a", "c"})
    cand = ranker_metrics("c", {"a": 3, "b": 2}, {"a", "c"})
    assert compare(base, cand).n == 1


def test_cli_text_report(capsys):
    assert main(["report", str(EX), "--baseline", "rules", "--candidate", "llm", "--top", "78"]) == 0
    out = capsys.readouterr().out
    assert "reference sample 500" in out and "paired (llm - rules" in out


def test_cli_json_report(capsys):
    assert main(["report", str(EX), "--baseline", "rules", "--candidate", "llm", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["reference"] == 500 and d["rankers"][1]["mean_pct_rank"] > d["rankers"][0]["mean_pct_rank"]


def test_cli_missing_column_exits_2(capsys):
    assert main(["report", str(EX), "--baseline", "rules", "--candidate", "nope"]) == 2
    assert "missing column" in capsys.readouterr().err
