"""Statistics core: robust scaling, conformal p-values, multiple testing, metrics, ensembling."""

from .conformal import ConformalCalibrator, SmallCalibrationWarning, max_count_at_level
from .ensemble import RankReference, rank_average
from .metrics import (
    auprc,
    auroc,
    bootstrap_ci,
    fpr_at_threshold,
    recall_at_fpr,
    threshold_at_fpr,
    tpr_at_fpr,
    tpr_at_threshold,
)
from .multiple import benjamini_hochberg, bonferroni, holm
from .robust import (
    IQR_TO_SIGMA,
    MAD_TO_SIGMA,
    SCALE_TOL,
    RobustScaler,
    mad,
    robust_scale,
    robust_z,
)

__all__ = [
    "ConformalCalibrator",
    "SmallCalibrationWarning",
    "max_count_at_level",
    "RankReference",
    "rank_average",
    "auroc",
    "auprc",
    "bootstrap_ci",
    "fpr_at_threshold",
    "recall_at_fpr",
    "threshold_at_fpr",
    "tpr_at_fpr",
    "tpr_at_threshold",
    "benjamini_hochberg",
    "bonferroni",
    "holm",
    "IQR_TO_SIGMA",
    "MAD_TO_SIGMA",
    "SCALE_TOL",
    "RobustScaler",
    "mad",
    "robust_scale",
    "robust_z",
]
