"""rank-eval: measure whether one ranker beats another against sparse human decisions."""

from rank_eval.metrics import (
    PairedTest,
    RankerMetrics,
    auc,
    compare,
    paired_bootstrap,
    pct_rank,
    ranker_metrics,
)

__all__ = ["PairedTest", "RankerMetrics", "auc", "compare", "paired_bootstrap", "pct_rank", "ranker_metrics"]
__version__ = "0.1.0"
