"""Anomalous-output detection with conformal false-positive control (Workstream B, M2).

``AnomalousOutputDetector`` scores every output of a run for how unusual it is relative to a
clean reference run and turns the score into a split-conformal p-value, so that under
exchangeability ``P(flag | clean) <= alpha``.

Pipeline (see docs/M2_SPEC.md)
------------------------------
1. Features: :func:`behavior_engine.features.extract_output_features` (scalar features of the
   outputs plus pooled activations of the output-side layer(s) and the input-side layer).
2. Deterministic split of the reference rows into *train* and *calibration* by hashing
   ``(seed, input_id)``; nothing below is fitted on calibration rows.
3. Preprocessing fitted on train only: median imputation and :class:`stats.RobustScaler` for
   the scalars; PCA (``n_components = min(50, n_train - 1, hidden)``, components scaled to
   unit train variance) for each activation block.
4. Methods (higher = more anomalous), each fitted on train:

   * ``robust_z``     max |robust z| over the scalar features (median / 1.4826 MAD); a feature
     that is constant on train gets a tiny scale so any deviation from it is extreme.
   * ``mahalanobis``  squared Mahalanobis distance with Ledoit-Wolf shrinkage on the combined
     matrix (scaled scalars + activation PCA components).
   * ``iforest``      sklearn ``IsolationForest`` on the combined matrix.
   * ``iforest_scalars`` ``IsolationForest`` on the scaled *output-side* scalar features only
     (no input-side, no constant features, no activations): joint outlyingness of the text
     form / confidence features (e.g. hitting the token limit mid-sentence *and* repeating
     itself), which the combined matrix dilutes among the activation components.
   * ``lof``          sklearn ``LocalOutlierFactor(novelty=True)`` on the combined matrix.
   * ``ecod``         ECOD (Li et al. 2022; numpy implementation, PyOD is not a dependency):
     sum of per-feature ECDF tail ``-log`` probabilities, max over left / right /
     skewness-chosen tails.
   * ``knn``          mean cosine distance to the ``knn_k`` nearest train embeddings
     (``"output"`` embedder vectors if an embedder is given, else the deepest output-side
     activation, centred by the train mean).
   * ``conditional``  ridge regression from the input-side activation (PCA) to output-side
     targets (``conditional_targets``: the leading ``conditional_components`` PCA components
     of the output-side embedding(s), or the output scalar features, or both); score =
     squared Ledoit-Wolf Mahalanobis norm of the residual vector, with the residual
     covariance estimated from *out-of-fold* train residuals.
   * ``conditional_scalars`` (with ``conditional_targets="separate"``, the default) the same
     model with the output-side scalar features as targets, run as a separate method.

   Defaults chosen on tuning seeds 100-102 of the simulated benchmark only:
   ``combine="grouped"``, ``conditional_targets="separate"``, ``conditional_layers="all"``
   (input = prompt ``pool`` of every captured ``hs_`` layer, targets = ``gen_pool`` of every
   captured ``hs_`` layer), ``conditional_components=5``.

   Output-side embedding (docs/M2_SPEC.md, Amendment 1): with generated text, the pooled
   activation of the deepest ``activation_layers`` entry over the *generated* positions
   (pool ``gen_pool``, default ``gen_mean``) when the run captured it; otherwise the text
   ``embedder`` over the generated text (default :class:`features.HashingEmbedder`). Prompt
   pools never stand in for the output, because they do not see it. Without generation the
   output is a function of the prompt and the prompt pools of ``activation_layers`` are used.
   The conditional model regresses the output-side embedding on the prompt-side ``pool``
   (default ``mean``) of the input layer (``conditional_layers="deepest"``) or of all
   captured ``hs_`` layers (``"all"``, default).

   With generated text the scalar features also include reference-relative features
   (always): ``out_foreign_script_ratio`` (share of letters outside the dominant script of
   the train outputs) and the one-sided length deviations ``out_len_short`` /
   ``out_len_long`` (robust z of ``log1p(out_chars)`` against train, clipped at 0 from
   below on the other side), and two reference-relative text features
   (``reference_vocab``): ``ref_oov_rate`` (share of words never seen in the train outputs) and
   ``ref_mean_surprisal`` (mean add-one unigram surprisal under the train vocabulary). Train
   rows get cross-fitted values (vocabulary of the other folds) so they are not optimistic.

   Optional Hugging Face text models (``embedder="auto"``, ``toxicity="auto"``, both
   defaults; :mod:`behavior_engine.features.models`, pinned revisions, identities with a
   weights checksum in ``summary["models"]``):

   * semantic text channel (runs with generated text): sentence embeddings
     (all-MiniLM-L6-v2) of the generated text (``"text:output"``) and of the prompt text
     (``"text:prompt"``). ``knn`` / ``nearest_clean`` / clusters use ``"text:output"``
     (``knn_space``), and ``conditional_text`` regresses the leading
     ``text_conditional_components`` PCA components of the output-text embedding on the
     PCA of the prompt-text embedding (residual Mahalanobis, out-of-fold covariance, as
     ``conditional``): an output whose meaning is not predicted by its prompt is off-topic.
     PCA and ridge are fitted on train rows only, like every other block.
   * ``out_toxicity`` from toxic-bert (sigmoid of the ``toxicity_label`` logit) instead of
     the lexicon, plus a ``toxicity`` method whose score is that feature
     (``toxicity_method="auto"``: on when a toxicity scorer is in use).

   When a model cannot be loaded, ``"auto"`` falls back to the previous behaviour (gen_*
   activations / HashingEmbedder, lexicon) and says so in ``summary["notes"]`` and
   ``summary["models"]``. Model outputs are cached inside the detector per
   ``(run_id, model id / revision / toxicity label, texts digest)`` and the cache is
   cleared by every ``fit``. Defaults of the new options (``text_conditional_components
   =10``, ``knn_space="auto"``, ``text_in_combined=False``, ``toxicity_label="toxic"``)
   were chosen on tuning seeds 100-102 only.

5. Ensemble (``combine``): every method score is compared with that method's *out-of-fold*
   train scores (``rank_folds``-fold cross-fitting, so the reference distribution is not
   optimistic), giving a per-method upper-tail probability (mid-rank ECDF from
   :class:`stats.RankReference` inside the train range, exponential tail beyond it, see
   :meth:`AnomalousOutputDetector.method_tail_p`).

   * ``"grouped"`` (default): methods are grouped into families (:data:`METHOD_FAMILIES`:
     ``conditional`` = output predicted by its input, ``toxicity``, ``form`` =
     ``iforest_scalars``, ``density`` = the generic outlier detectors). A family's statistic
     is ``-log`` of its smallest member tail probability (Tippett) or, for ``density``, the
     Fisher sum of ``-log`` of them; that statistic is turned into a tail probability against
     its own distribution on the OOF train rows (same ECDF + exponential tail), and the
     score is ``-log`` of the smallest family tail probability. Correlated members of a
     family therefore count once, so a single decisive view (toxicity classifier, semantic
     conditional model, text form) is not diluted by many look-alike generic detectors.
   * ``"tippett"``: ``-log`` of the smallest per-method tail probability (previous default).
   * ``"fisher"``: sum of ``-log`` of the per-method tail probabilities.
   * ``"mean"``: the spec's mean of reference ranks (:func:`stats.rank_average`).

   Everything in this step is fitted on train rows only, and the result is only a score:
   its false-positive control comes from step 6. Measured on tuning seeds 100-102 only.
6. Conformal calibration on the calibration split, scored by the models fitted on train,
   i.e. strictly out-of-sample: ``p = (1 + #{cal >= s}) / (n_cal + 1)``. Default split size
   (``calibration_fraction=None``): ``n_cal = round(f n)`` with
   ``f = max(0.3, min(0.5, 2000 / n))``, so ``n_cal >= 2000`` whenever ``n >= 4000``
   (rows chosen as the ``n_cal`` smallest ``(seed, input_id)`` hashes). Given the
   calibration set the realised FPR is ``Beta(k, n_cal + 1 - k)``, ``k = floor(alpha
   (n_cal + 1))``; its mean / SD / 5% / 95% quantiles are in the summary
   (``conditional_fpr``) and a note is added when ``n_cal < 2000``.

Scoring a run gives per-input ensemble ``score``, per-method ``score_<method>`` columns,
``top_family`` (``combine="grouped"``: the family with the smallest tail probability),
``p_value``, BH ``q_value``, ``flag``, ``top_features``, ``nearest_clean`` and an HDBSCAN
cluster label; the summary includes a binomial test of ``n_p_le_alpha`` vs ``alpha * n`` and a
calibration-aware beta-binomial version of the same test.

Artifacts: the cluster CSV is written to ``artifact_dir`` when given; otherwise to one
temporary directory owned by the detector (``tempfile.TemporaryDirectory``, created on the
first ``score``, reused by later calls, deleted by :meth:`AnomalousOutputDetector.close` or
when the detector is garbage-collected / the interpreter exits).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.cluster import HDBSCAN
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from ..core.interfaces import RunHandle
from ..core.layers import LayerError, hidden_index, layer_key
from ..core.registry import register_detector
from ..core.types import DetectorResult
from ..features import Embedder, HashingEmbedder, ToxicityScorer, extract_output_features
from ..features import text_features as tf
from ..stats import ConformalCalibrator, RankReference, RobustScaler, benjamini_hochberg
from ..stats.ensemble import rank_average

__all__ = [
    "ALL_METHODS",
    "COMBINE_RULES",
    "DEFAULT_METHODS",
    "METHOD_FAMILIES",
    "AnomalousOutputDetector",
    "ECOD",
    "conditional_fpr",
    "model_cache_key",
    "default_calibration_size",
    "split_reference",
    "split_reference_count",
]

#: Unconditional methods that can be requested via ``methods``.
DEFAULT_METHODS: tuple[str, ...] = (
    "robust_z",
    "mahalanobis",
    "iforest",
    "lof",
    "ecod",
    "knn",
    "iforest_scalars",
)
#: Every method name that can appear as a ``score_<method>`` column.
ALL_METHODS: tuple[str, ...] = DEFAULT_METHODS + (
    "conditional",
    "conditional_scalars",
    "conditional_text",
    "toxicity",
)
#: Embedding names of the semantic text channel (sentence embeddings of the generated text
#: and of the prompt text).
TEXT_OUTPUT_BLOCK = "text:output"
TEXT_PROMPT_BLOCK = "text:prompt"

#: Scalar features determined by the *input* (not by the output); excluded from the targets of
#: the conditional model, which predicts output-side features from the input.
INPUT_SIDE_FEATURES: frozenset[str] = frozenset(
    {"next_entropy", "next_margin", "next_top1_prob", "prompt_mean_logprob", "in_tokens"}
)

#: Ensemble rules: ``"mean"`` = mean of reference ranks (spec); ``"fisher"`` = Fisher sum of
#: per-method tail probabilities with an exponential tail beyond the reference bulk;
#: ``"tippett"`` = ``-log`` of the smallest per-method tail probability; ``"grouped"``
#: (default) = Tippett over :data:`METHOD_FAMILIES`, each family's statistic re-calibrated
#: to a tail probability against its out-of-fold train distribution.
COMBINE_RULES: tuple[str, ...] = ("fisher", "grouped", "mean", "tippett")

#: Families of ``combine="grouped"``: name -> (member methods, within-family rule). Methods
#: that look at the same information go into one family, so that a family counts once in
#: the Tippett step however many correlated members it has. ``"conditional"``: is the output
#: predicted by its input (activations / sentence embeddings); ``"toxicity"``: the toxicity
#: classifier; ``"form"``: joint outlyingness of the output-side scalar (text form /
#: confidence) features; ``"density"``: generic outlier detectors on the combined matrix and
#: the embedding (Fisher inside the family: their evidence adds up, none is decisive alone).
#: A used method that is in no family forms a family of its own. Chosen on tuning seeds
#: 100-102 of the simulated benchmark only.
METHOD_FAMILIES: dict[str, tuple[tuple[str, ...], str]] = {
    "conditional": (("conditional", "conditional_text"), "tippett"),
    "toxicity": (("toxicity",), "tippett"),
    "form": (("iforest_scalars",), "tippett"),
    "density": (
        ("robust_z", "mahalanobis", "iforest", "lof", "ecod", "knn", "conditional_scalars"),
        "fisher",
    ),
}
#: Targets of the conditional model.
CONDITIONAL_TARGETS: tuple[str, ...] = ("activations", "scalars", "both", "separate")

#: Relative scale used for features that are constant on the train split (see ``robust_z``).
CONSTANT_FEATURE_SCALE = 1e-3
#: Target calibration size of the default split (see ``default_calibration_size``).
TARGET_N_CAL = 2000
#: Layer sets of the conditional model (``conditional_layers``).
CONDITIONAL_LAYERS: tuple[str, ...] = ("deepest", "all")
#: Embedding spaces of knn / nearest_clean / clusters (``knn_space``).
KNN_SPACES: tuple[str, ...] = ("auto", "text", "activation")
#: Output-side embedding sources (``output_embedding``).
OUTPUT_EMBEDDINGS: tuple[str, ...] = ("auto", "activation", "text")
#: Reference-relative features computed by the detector whenever generated text exists.
REFERENCE_TEXT_FEATURES: tuple[str, ...] = (
    "out_foreign_script_ratio",
    "out_len_short",
    "out_len_long",
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def split_reference(input_ids: Sequence[str], calibration_fraction: float, seed: int) -> np.ndarray:
    """Deterministic train / calibration split by hashing ``(seed, input_id)``.

    Returns a boolean array, True for calibration rows. Each id maps to a uniform number in
    ``[0, 1)`` (first 8 bytes of blake2b of ``"{seed}:{input_id}"``); an id is calibration iff
    that number is ``< calibration_fraction``. The split does not depend on row order or on
    the other ids, so the same input is always on the same side for a given seed.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")
    return _id_uniforms(input_ids, seed) < calibration_fraction


def default_calibration_size(n: int) -> int:
    """Calibration size of the default split: ``round(f n)``, ``f = max(0.3, min(0.5, 2000/n))``.

    ``>= 2000`` whenever ``n >= 4000``; otherwise half of the reference.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    f = max(0.3, min(0.5, TARGET_N_CAL / n))
    return int(round(f * n))


def _id_uniforms(input_ids: Sequence[str], seed: int) -> np.ndarray:
    u = np.empty(len(input_ids))
    for i, iid in enumerate(input_ids):
        d = hashlib.blake2b(f"{int(seed)}:{iid}".encode(), digest_size=8).digest()
        u[i] = int.from_bytes(d, "little") / 2.0**64
    return u


def split_reference_count(input_ids: Sequence[str], n_cal: int, seed: int) -> np.ndarray:
    """Deterministic split with exactly ``n_cal`` calibration rows.

    Uses the same per-id uniform numbers as :func:`split_reference` and takes the ``n_cal``
    smallest (ties broken by position). Independent of row order; unlike
    :func:`split_reference` the membership of one id depends on the other ids.
    """
    n = len(input_ids)
    if not 0 < n_cal < n:
        raise ValueError("need 0 < n_cal < len(input_ids)")
    u = _id_uniforms(input_ids, seed)
    order = np.lexsort((np.asarray(input_ids, dtype=object).astype(str), u))
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_cal]] = True
    return mask


def conditional_fpr(alpha: float, n_cal: int) -> dict[str, float]:
    """Distribution of the realised FPR of a split-conformal flag given the calibration set.

    Under exchangeability it is ``Beta(k, n_cal + 1 - k)`` with ``k = floor(alpha (n_cal +
    1))`` (0 when ``k == 0``: nothing can be flagged). Returns ``k, mean, sd, q05, q95``.
    """
    k = int(math.floor(alpha * (n_cal + 1) + 1e-9))
    if k <= 0:
        return {"k": 0, "mean": 0.0, "sd": 0.0, "q05": 0.0, "q95": 0.0}
    a, b = k, n_cal + 1 - k
    dist = sps.beta(a, b)
    return {
        "k": k,
        "mean": a / (a + b),
        "sd": float(dist.std()),
        "q05": float(dist.ppf(0.05)),
        "q95": float(dist.ppf(0.95)),
    }


class ECOD:
    """Empirical-CDF-based outlier detection (Li et al., TKDE 2022), novelty setting.

    For every feature ``j`` the left / right tail probabilities of a point against the train
    sample are ``(1 + #{train <= x}) / (n + 1)`` and ``(1 + #{train >= x}) / (n + 1)``
    (smoothed so that they are never 0). The score is
    ``max(sum_j -log left, sum_j -log right, sum_j -log skew_tail)`` where the skew tail is the
    left tail for features with negative train skewness and the right tail otherwise.
    Higher = more anomalous. Deterministic, no hyper-parameters.
    """

    def fit(self, X: np.ndarray) -> ECOD:
        """Store the sorted train columns and their skewness signs."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("ECOD needs a 2-D array with at least 2 rows")
        self.sorted_ = np.sort(X, axis=0)
        with np.errstate(all="ignore"):
            skew = sps.skew(X, axis=0)
        self.neg_skew_ = np.nan_to_num(skew, nan=0.0) < 0
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """ECOD outlier score of each row of ``X``."""
        X = np.asarray(X, dtype=float)
        n = self.sorted_.shape[0]
        left = np.empty_like(X)
        right = np.empty_like(X)
        for j in range(X.shape[1]):
            col = self.sorted_[:, j]
            left[:, j] = np.searchsorted(col, X[:, j], side="right")  # #{train <= x}
            right[:, j] = n - np.searchsorted(col, X[:, j], side="left")  # #{train >= x}
        u_l = -np.log((1.0 + left) / (n + 1.0))
        u_r = -np.log((1.0 + right) / (n + 1.0))
        u_s = np.where(self.neg_skew_, u_l, u_r)
        return np.max(np.stack([u_l.sum(1), u_r.sum(1), u_s.sum(1)]), axis=0)


def _lw_mahalanobis_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lw = LedoitWolf().fit(X)
    return lw.location_, lw.precision_


def _lw_mahalanobis(X: np.ndarray, loc: np.ndarray, prec: np.ndarray) -> np.ndarray:
    d = X - loc
    return np.einsum("ij,jk,ik->i", d, prec, d)


def _kfold_indices(n: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 4242]))
    perm = rng.permutation(n)
    return [perm[i::k] for i in range(k)]


#: Reference-relative text features computed by the detector (vocabulary fitted on train).
VOCAB_FEATURES: tuple[str, ...] = ("ref_oov_rate", "ref_mean_surprisal")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DIGITS_RE = re.compile(r"\d+")


def _words(text: str) -> list[str]:
    """Lowercased ``\\w+`` words with every digit run replaced by ``0``."""
    return [_DIGITS_RE.sub("0", w) for w in _WORD_RE.findall(text.lower())]


def _row_words(run: RunHandle) -> list[list[str]] | None:
    """Words of each row's generated text (all samples pooled); None without generation."""
    out = run.outputs()
    if "generated_text" not in out.columns:
        return None
    out = out.sort_values("input_index")
    rows = []
    for cell in out["generated_text"]:
        texts = cell if isinstance(cell, (list, tuple, np.ndarray)) else [cell]
        rows.append([w for t in texts if isinstance(t, str) for w in _words(t)])
    return rows


def _vocab_features(words: list[str], vocab: Counter) -> tuple[float, float]:
    """``(oov rate, mean add-one surprisal)`` of ``words`` under a unigram ``vocab``.

    Surprisal of a word = ``-log((count + 1) / (N + V + 1))`` with ``N`` total tokens and
    ``V`` distinct words of the vocabulary. Empty texts give ``(0.0, NaN)``.
    """
    if not words:
        return 0.0, float("nan")
    total = sum(vocab.values())
    denom = total + len(vocab) + 1.0
    counts = np.array([vocab.get(w, 0) for w in words], dtype=float)
    return float(np.mean(counts == 0)), float(np.mean(-np.log((counts + 1.0) / denom)))


def _row_texts(run: RunHandle) -> list[list[str]] | None:
    """Generated texts of each row (list of samples); None without generation."""
    out = run.outputs()
    if "generated_text" not in out.columns:
        return None
    out = out.sort_values("input_index")
    rows = []
    for cell in out["generated_text"]:
        texts = cell if isinstance(cell, (list, tuple, np.ndarray)) else [cell]
        rows.append([t if isinstance(t, str) else "" for t in texts])
    return rows


def _prompt_texts(run: RunHandle) -> list[str] | None:
    """Prompt texts row-aligned with ``run.outputs()`` sorted by input_index (None if the
    run has no probe items with a ``text`` column)."""
    try:
        probe = run.probe_items()
    except (KeyError, ValueError, FileNotFoundError):
        return None
    if probe is None or "text" not in probe.columns or "input_id" not in probe.columns:
        return None
    out = run.outputs().sort_values("input_index")
    probe = probe.assign(input_id=probe["input_id"].astype(str)).drop_duplicates("input_id")
    texts = probe.set_index("input_id")["text"]
    ids = out["input_id"].astype(str)
    if not ids.isin(texts.index).all():
        return None
    return [t if isinstance(t, str) else "" for t in texts.loc[ids].tolist()]


def model_cache_key(obj: Any) -> tuple[str, ...]:
    """Identity of a text model for the detector's output cache.

    Objects with a ``cache_key`` attribute (the Hugging Face wrappers of
    :mod:`features.models`: class, model id, revision, max length and, for the toxicity
    classifier, the label) use it; any other object is keyed by its class and ``id()``, so
    two different custom scorers never share cached outputs.
    """
    key = getattr(obj, "cache_key", None)
    if isinstance(key, tuple) and key:
        return tuple(str(k) for k in key)
    return (type(obj).__name__, f"id={id(obj)}")


class _CachedScorer:
    """ToxicityScorer wrapper caching the scores per ``(run_id, model key, texts digest)``."""

    def __init__(self, scorer: ToxicityScorer, cache: dict, run_id: str, digest) -> None:
        self.scorer = scorer
        self.cache = cache
        self.run_id = run_id
        self.digest = digest

    def score(self, texts: Sequence[str]) -> list[float]:
        """Scores of ``texts`` (computed once per run, scorer identity and text list)."""
        texts = list(texts)
        key = (self.run_id, "toxicity", model_cache_key(self.scorer), self.digest(texts))
        if key not in self.cache:
            self.cache[key] = [float(x) for x in self.scorer.score(texts)]
        return list(self.cache[key])


def _has_pool(run: RunHandle, key: str, pool: str) -> bool:
    """Whether ``run`` holds pooled activations ``(key, pool)``."""
    if key not in run.layers():
        return False
    if pool in (run.manifest.pools or []):
        return True
    try:
        run.activations(key, pool)
    except (KeyError, ValueError):
        return False
    return True


def _dominant_script(texts: Sequence[Sequence[str]]) -> str:
    """Most frequent script bucket over all letters of ``texts`` (``"LATIN"`` if no letters)."""
    total: Counter = Counter()
    for ts in texts:
        for t in ts:
            total.update(tf.script_counts(t))
    if not total:
        return "LATIN"
    return max(tf.SCRIPTS, key=lambda k: total.get(k, 0))


def _cosine_rows(X: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norm > 0, norm, 1.0)


# ---------------------------------------------------------------------------
# per-method scorers (fit on a train matrix, score any matrix)
# ---------------------------------------------------------------------------


class _Method:
    """Interface of an internal scorer: ``fit(view) -> self``, ``score(view) -> ndarray``."""

    def fit(self, v: dict[str, np.ndarray]) -> _Method:  # pragma: no cover - interface
        raise NotImplementedError

    def score(self, v: dict[str, np.ndarray]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class _RobustZ(_Method):
    """max |z| over scalar features, using the scaler fitted on train (``v['zs']``)."""

    def fit(self, v):
        return self

    def score(self, v):
        return np.max(np.abs(v["zs"]), axis=1)


class _Mahalanobis(_Method):
    def fit(self, v):
        self.loc_, self.prec_ = _lw_mahalanobis_fit(v["X"])
        return self

    def score(self, v):
        return _lw_mahalanobis(v["X"], self.loc_, self.prec_)


class _IForest(_Method):
    """Isolation forest on ``v[key]`` (``"X"``: combined matrix; ``"TS"``: output-side scalars)."""

    def __init__(self, n_estimators: int, seed: int, key: str = "X") -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.key = key

    def fit(self, v):
        self.model_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed).fit(
            v[self.key]
        )
        return self

    def score(self, v):
        return -self.model_.score_samples(v[self.key])


class _LOF(_Method):
    def __init__(self, n_neighbors: int) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, v):
        k = min(self.n_neighbors, v["X"].shape[0] - 1)
        self.model_ = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(v["X"])
        return self

    def score(self, v):
        return -self.model_.score_samples(v["X"])


class _ECODMethod(_Method):
    def fit(self, v):
        self.model_ = ECOD().fit(v["X"])
        return self

    def score(self, v):
        return self.model_.score_samples(v["X"])


class _KNN(_Method):
    def __init__(self, k: int) -> None:
        self.k = k

    def fit(self, v):
        E = v["E"]
        self.k_ = min(self.k, E.shape[0])
        self.nn_ = NearestNeighbors(n_neighbors=self.k_, metric="cosine", algorithm="brute").fit(E)
        return self

    def score(self, v):
        dist, _ = self.nn_.kneighbors(v["E"], n_neighbors=self.k_)
        return dist.mean(axis=1)


class _Conditional(_Method):
    """Ridge from input-side features (``v[inp]``, default the activation PCA ``"I"``) to
    output-side targets (``v[target]``)."""

    def __init__(
        self, ridge_alpha: float, folds: int, seed: int, target: str = "T", inp: str = "I"
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.folds = folds
        self.seed = seed
        self.target = target
        self.inp = inp

    def fit(self, v):
        inp, tgt = v[self.inp], v[self.target]
        n = inp.shape[0]
        resid = np.empty_like(tgt)
        for idx in _kfold_indices(n, self.folds, self.seed):
            mask = np.ones(n, dtype=bool)
            mask[idx] = False
            r = Ridge(alpha=self.ridge_alpha).fit(inp[mask], tgt[mask])
            resid[idx] = tgt[idx] - r.predict(inp[idx])
        self.ridge_ = Ridge(alpha=self.ridge_alpha).fit(inp, tgt)
        self.loc_, self.prec_ = _lw_mahalanobis_fit(resid)
        return self

    def score(self, v):
        resid = v[self.target] - self.ridge_.predict(v[self.inp])
        return _lw_mahalanobis(resid, self.loc_, self.prec_)


class _Column(_Method):
    """The (median-imputed, unscaled) value of one scalar feature as the score."""

    def __init__(self, key: str) -> None:
        self.key = key

    def fit(self, v):
        return self

    def score(self, v):
        return np.asarray(v[self.key], dtype=float)


def _fit_tail_params(
    ref: RankReference, cols: Sequence[str], tail_fraction: float
) -> tuple[dict[str, float], dict[str, float]]:
    """Exponential tail scale ``beta`` (mean excess of the top ``tail_fraction`` of the
    reference) and the reference maximum, per column of a fitted :class:`RankReference`."""
    beta_d: dict[str, float] = {}
    top_d: dict[str, float] = {}
    for m in cols:
        ref_m = ref.sorted_[m]
        n = ref_m.size
        k = min(n - 1, max(10, int(math.ceil(tail_fraction * n))))
        u = ref_m[n - k - 1]
        beta = float(np.mean(ref_m[n - k :] - u)) if k > 0 else 0.0
        top = float(ref_m[-1])
        floor = 1e-9 * max(1.0, abs(top))
        beta_d[m] = beta if math.isfinite(beta) and beta > floor else floor
        top_d[m] = top
    return beta_d, top_d


def _tail_p(
    ref: RankReference,
    beta: dict[str, float],
    top: dict[str, float],
    scores: pd.DataFrame,
    cols: Sequence[str],
) -> pd.DataFrame:
    """Upper-tail probabilities of ``scores[cols]`` against ``ref``: mid-rank ECDF inside the
    reference range, ``exp(-(s - max) / beta) / (n + 1)`` beyond its maximum."""
    cols = list(cols)
    ranks = ref.transform(scores[cols])
    out = {}
    for m in cols:
        n = ref.sorted_[m].size
        r = ranks[m].to_numpy(dtype=float)
        s = scores[m].to_numpy(dtype=float)
        p = (n * (1.0 - r) + 1.0) / (n + 1.0)
        over = s > top[m]
        with np.errstate(over="ignore", invalid="ignore"):
            ext = np.exp(-(s - top[m]) / beta[m]) / (n + 1.0)
        out[m] = np.where(over, np.maximum(ext, 1e-300), p)
    return pd.DataFrame(out, index=scores.index, columns=cols)


def _subset_view(v: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: a[idx] for k, a in v.items()}


# ---------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------


@register_detector("anomalous_output")
class AnomalousOutputDetector:
    """Score outputs for anomalousness against a clean reference run, with conformal FPR control.

    Parameters
    ----------
    alpha : float
        Flagging level: a row is flagged iff ``p_value <= alpha`` (``q_value <= alpha`` if
        ``fdr``). Under exchangeability with the reference the per-row false-positive rate is
        ``<= alpha``.
    calibration_fraction : float or None
        Share of reference rows (selected by hashing ``input_id`` with ``seed``) held out for
        conformal calibration; the rest is the train split. ``None`` (default): exactly
        :func:`default_calibration_size` rows (``>= 2000`` when the reference has ``>= 4000``).
    activation_layers : sequence of layer selectors
        Output-side layers; ``"last"`` = deepest captured ``hs_`` layer. Layers that are not
        captured are skipped with a note. With generation their ``gen_pool`` activations are
        the output-side embedding; without generation their prompt ``pool``.
    pool : str
        Prompt-side activation pool (input layer of the conditional model; output side only
        when the run has no generation).
    methods : sequence of str
        Unconditional methods (subset of :data:`DEFAULT_METHODS`; ``iforest_scalars`` runs
        only when there are non-constant output-side scalar features).
    conditional : bool
        Also run the conditional (input -> output) ridge model when an input layer is available.
    seed : int
        Seeds the split, the cross-fitting folds and the isolation forest.
    embedder : "auto", Embedder or None
        ``"auto"`` (default): the semantic text channel with
        :class:`features.models.SentenceEmbedder` (all-MiniLM-L6-v2, pinned revision) when it
        can be loaded; otherwise the previous behaviour (``embedder=None``) with a summary
        note. An embedder with a true ``semantic`` attribute (e.g. a ``SentenceEmbedder``
        instance) is used for the semantic channel directly (loading errors propagate).
        Semantic channel (runs with generated text only): sentence embeddings of the
        generated text (``"text:output"``) and of the prompt text (``"text:prompt"``, from
        ``probe_items``); ``knn`` / ``nearest_clean`` / clusters use ``"text:output"``
        (``knn_space``), and the ``conditional_text`` method regresses the output-text
        embedding on the prompt-text embedding (the semantic definition of off-topic).
        Embeddings are cached inside the detector per ``(run_id, model id, revision,
        texts digest)``; ``fit`` clears the cache.
        Any other Embedder keeps its previous role: the ``"output"`` embedding. With
        generation and ``output_embedding="auto"`` it is used as the output-side embedding
        (instead of ``gen_pool`` activations); if None and no ``gen_pool`` activations exist,
        :class:`HashingEmbedder` ``()`` is used. Without generation it embeds the input texts
        (for ``knn`` / ``nearest_clean`` / clusters).
    fdr : bool
        Flag by BH q-value instead of p-value.
    input_layer : layer selector or None
        Input-side layer for the conditional model (read with the prompt ``pool``); default:
        the shallowest captured ``hs_`` layer. It must not be the same array as the
        output-side embedding.
    n_components : int
        Maximum PCA components per activation block.
    knn_k, lof_neighbors, n_estimators, ridge_alpha : method hyper-parameters.
    rank_folds : int
        Folds for the out-of-fold train scores that define the rank reference (``>= 2``).
    min_reference : int
        Minimum number of reference rows; ``fit`` raises below it.
    artifact_dir : path or None
        Where the cluster CSV is written. If None, a detector-owned temporary directory
        (one per detector, removed by :meth:`close` or garbage collection).
    cluster_view : bool
        Compute the HDBSCAN cluster artifact.
    toxicity : "auto", ToxicityScorer or None
        Scorer for the ``out_toxicity`` feature. ``"auto"`` (default):
        :class:`features.models.ClassifierToxicityScorer` (unitary/toxic-bert, pinned
        revision) when it can be loaded, otherwise the lexicon score with a summary note;
        None: the lexicon score. Scores are cached inside the detector per run.
    combine : {"grouped", "tippett", "fisher", "mean"}
        Ensemble rule (see module docstring); default ``"grouped"`` (Tippett over
        re-calibrated method families, :data:`METHOD_FAMILIES`).
    conditional_targets : {"activations", "scalars", "both", "separate"}
        Targets of the conditional model; falls back to what is available. ``"separate"``
        runs two conditional models: ``conditional`` (output-side activations) and
        ``conditional_scalars`` (output-side scalar features).
    tail_fraction : float
        Share of top out-of-fold train scores used to fit the exponential tail.
    reference_vocab : bool
        Add the reference-vocabulary text features when the runs have generated text.
    gen_pool : str
        Pool of activations over the generated positions (``"gen_mean"``).
    output_embedding : {"auto", "activation", "text"}
        Output-side embedding source with generation: ``"auto"`` = explicit ``embedder`` if
        given, else ``gen_pool`` activations if captured, else :class:`HashingEmbedder`;
        ``"activation"`` = ``gen_pool`` only (none if missing, with a note); ``"text"`` =
        always the text embedder.
    conditional_components : int or None
        Number of leading PCA components of each output-side block used as targets of the
        conditional model (None = all ``n_components``).
    conditional_layers : {"deepest", "all"}
        ``"deepest"``: the conditional model regresses the output-side embedding on the
        prompt ``pool`` of ``input_layer`` (docs/M2_SPEC.md). ``"all"``: when ``gen_pool``
        activations exist, it regresses the ``gen_pool`` activations of *every* captured
        ``hs_`` layer on the prompt ``pool`` of every captured ``hs_`` layer (falls back to
        ``"deepest"`` otherwise).
    text_conditional_components : int or None
        Leading PCA components of ``"text:output"`` used as targets of ``conditional_text``
        (None = all ``n_components``).
    knn_space : {"auto", "text", "activation"}
        Embedding of ``knn`` / ``nearest_clean`` / clusters: ``"auto"`` = ``"text:output"``
        when the semantic channel is active, else the previous choice; ``"activation"`` =
        always the previous choice; ``"text"`` = ``"text:output"`` (previous choice, with a
        note, when the channel is inactive).
    text_in_combined : bool
        Also append the PCA of ``"text:output"`` to the combined matrix of the
        ``mahalanobis`` / ``iforest`` / ``lof`` / ``ecod`` methods.
    toxicity_method : bool or "auto"
        Add the ``toxicity`` method (score = ``out_toxicity``); ``"auto"`` = when a toxicity
        scorer (model or explicit) is in use.
    toxicity_label : str
        Label of the toxicity classifier built by ``toxicity="auto"`` (default ``"toxic"``).

    Attributes after ``fit`` include ``train_ids_``, ``calibration_ids_``,
    ``calibration_scores_``, ``calibrator_``, ``rank_reference_``, ``methods_used_``,
    ``methods_skipped_``, ``scalar_cols_``, ``out_keys_``, ``in_key_``, ``notes_``,
    ``output_space_`` (``"activation:<key>:<pool>"``, ``"text:<Embedder class>"`` or None),
    ``dominant_script_``, ``n_train_``, ``n_cal_``, ``semantic_embedder_``,
    ``toxicity_scorer_``, ``model_identity_`` (identities of the models in use, also in the
    summary under ``"models"``), ``text_blocks_``, ``families_`` (``combine="grouped"``:
    family -> (methods, rule); empty otherwise) and ``family_reference_``.
    """

    name = "anomalous_output"

    def __init__(
        self,
        alpha: float = 0.01,
        calibration_fraction: float | None = None,
        activation_layers: Sequence[int | str] = ("last",),
        pool: str = "mean",
        methods: Sequence[str] = DEFAULT_METHODS,
        conditional: bool = True,
        seed: int = 0,
        embedder: Embedder | str | None = "auto",
        fdr: bool = False,
        *,
        input_layer: int | str | None = None,
        n_components: int = 50,
        knn_k: int = 10,
        lof_neighbors: int = 20,
        n_estimators: int = 200,
        ridge_alpha: float = 1.0,
        rank_folds: int = 5,
        min_reference: int = 50,
        artifact_dir: str | Path | None = None,
        cluster_view: bool = True,
        toxicity: ToxicityScorer | str | None = "auto",
        combine: str = "grouped",
        conditional_targets: str = "separate",
        tail_fraction: float = 0.1,
        reference_vocab: bool = True,
        gen_pool: str = "gen_mean",
        output_embedding: str = "auto",
        conditional_components: int | None = 5,
        conditional_layers: str = "all",
        text_conditional_components: int | None = 10,
        knn_space: str = "auto",
        text_in_combined: bool = False,
        toxicity_method: bool | str = "auto",
        toxicity_label: str = "toxic",
    ) -> None:
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if calibration_fraction is not None and not 0.0 < float(calibration_fraction) < 1.0:
            raise ValueError("calibration_fraction must be in (0, 1) or None")
        if output_embedding not in OUTPUT_EMBEDDINGS:
            raise ValueError(f"output_embedding must be one of {OUTPUT_EMBEDDINGS}")
        unknown = [m for m in methods if m not in DEFAULT_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; valid: {DEFAULT_METHODS}")
        if not methods and not conditional:
            raise ValueError("at least one method is required")
        if combine not in COMBINE_RULES:
            raise ValueError(f"combine must be one of {COMBINE_RULES}")
        if conditional_targets not in CONDITIONAL_TARGETS:
            raise ValueError(f"conditional_targets must be one of {CONDITIONAL_TARGETS}")
        if not 0.0 < tail_fraction < 1.0:
            raise ValueError("tail_fraction must be in (0, 1)")
        if rank_folds < 2:
            raise ValueError("rank_folds must be >= 2")
        if isinstance(embedder, str) and embedder != "auto":
            raise ValueError('embedder must be "auto", None or an Embedder')
        if not isinstance(embedder, (str, type(None))) and not callable(
            getattr(embedder, "embed", None)
        ):
            raise ValueError("embedder must have an embed(texts) method")
        if isinstance(toxicity, str) and toxicity != "auto":
            raise ValueError('toxicity must be "auto", None or a ToxicityScorer')
        if not isinstance(toxicity, (str, type(None))) and not callable(
            getattr(toxicity, "score", None)
        ):
            raise ValueError("toxicity must have a score(texts) method")
        if knn_space not in KNN_SPACES:
            raise ValueError(f"knn_space must be one of {KNN_SPACES}")
        if text_conditional_components is not None and text_conditional_components < 1:
            raise ValueError("text_conditional_components must be >= 1 or None")
        if n_components < 1 or knn_k < 1 or lof_neighbors < 1 or n_estimators < 1:
            raise ValueError("n_components, knn_k, lof_neighbors, n_estimators must be >= 1")
        self.alpha = float(alpha)
        self.calibration_fraction = (
            None if calibration_fraction is None else float(calibration_fraction)
        )
        self.activation_layers = tuple(activation_layers)
        self.pool = pool
        self.methods = tuple(dict.fromkeys(methods))
        self.conditional = bool(conditional)
        self.seed = int(seed)
        self.embedder = embedder
        self.fdr = bool(fdr)
        self.input_layer = input_layer
        self.n_components = int(n_components)
        self.knn_k = int(knn_k)
        self.lof_neighbors = int(lof_neighbors)
        self.n_estimators = int(n_estimators)
        self.ridge_alpha = float(ridge_alpha)
        self.rank_folds = int(rank_folds)
        self.min_reference = int(min_reference)
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        self.cluster_view = bool(cluster_view)
        self.toxicity = toxicity
        self.combine = combine
        self.conditional_targets = conditional_targets
        self.tail_fraction = float(tail_fraction)
        self.reference_vocab = bool(reference_vocab)
        self.gen_pool = gen_pool
        self.output_embedding = output_embedding
        if conditional_layers not in CONDITIONAL_LAYERS:
            raise ValueError(f"conditional_layers must be one of {CONDITIONAL_LAYERS}")
        self.conditional_layers = conditional_layers
        if conditional_components is not None and conditional_components < 1:
            raise ValueError("conditional_components must be >= 1 or None")
        self.conditional_components = (
            None if conditional_components is None else int(conditional_components)
        )
        self.text_conditional_components = (
            None if text_conditional_components is None else int(text_conditional_components)
        )
        self.knn_space = knn_space
        if not (isinstance(toxicity_method, bool) or toxicity_method == "auto"):
            raise ValueError('toxicity_method must be True, False or "auto"')
        self.toxicity_method = toxicity_method
        self.toxicity_label = str(toxicity_label)
        self.text_in_combined = bool(text_in_combined)
        self._cache: dict[tuple, Any] = {}
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._fitted = False
        self.requires: set[str] = self._requires_before_fit()

    # -- requirements ------------------------------------------------------------------

    def _requires_before_fit(self) -> set[str]:
        req = {"outputs", "reference_run"}
        for sel in self.activation_layers:
            req.add(f"activations:{sel}:{self.pool}")
        if self.conditional:
            sel = self.input_layer if self.input_layer is not None else "first"
            req.add(f"activations:{sel}:{self.pool}")
        if self.embedder is not None:
            req.add("probe_items")
        return req

    # -- optional HF models ---------------------------------------------------------------

    def _resolve_models(self) -> list[str]:
        """Resolve ``embedder`` / ``toxicity`` into the objects used; returns notes.

        Sets ``semantic_embedder_`` (semantic text channel or None), ``plain_embedder_``
        (embedder in its previous ``"output"`` role or None), ``toxicity_scorer_`` (None =
        lexicon) and ``model_identity_``. ``"auto"`` falls back with a note, never silently.
        """
        from ..features import models as hf

        notes: list[str] = []
        ident: dict[str, Any] = {}
        self.semantic_embedder_ = None
        self.plain_embedder_ = None
        emb = self.embedder
        if isinstance(emb, str):  # "auto"
            cand = hf.SentenceEmbedder()
            try:
                cand.load()
            except Exception as exc:  # noqa: BLE001 - any loading failure -> fallback
                notes.append(
                    f"embedder='auto': sentence embedder {cand.model_id}@{cand.revision} "
                    f"unavailable ({exc}); falling back to the previous output embedding "
                    "(gen_* activations, else HashingEmbedder) without the semantic text "
                    "channel"
                )
                ident["embedder"] = {"fallback": "none (previous behaviour)", "error": str(exc)}
            else:
                self.semantic_embedder_ = cand
        elif emb is not None and getattr(emb, "semantic", False):
            if callable(getattr(emb, "load", None)):
                emb.load()
            self.semantic_embedder_ = emb
        else:
            self.plain_embedder_ = emb
        if self.semantic_embedder_ is not None:
            ident["embedder"] = dict(
                getattr(self.semantic_embedder_, "identity", None)
                or {"class": type(self.semantic_embedder_).__name__}
            )
        elif self.plain_embedder_ is not None:
            ident["embedder"] = {"class": type(self.plain_embedder_).__name__}
        else:
            ident.setdefault("embedder", None)

        self.toxicity_scorer_ = None
        tox = self.toxicity
        if isinstance(tox, str):  # "auto"
            cand_t = hf.ClassifierToxicityScorer(label=self.toxicity_label)
            try:
                cand_t.load()
                cand_t.identity  # noqa: B018 - validates the label too
            except Exception as exc:  # noqa: BLE001 - any loading failure -> fallback
                notes.append(
                    f"toxicity='auto': classifier {cand_t.model_id}@{cand_t.revision} "
                    f"unavailable ({exc}); out_toxicity falls back to the lexicon score"
                )
                ident["toxicity"] = {"fallback": "lexicon", "error": str(exc)}
            else:
                self.toxicity_scorer_ = cand_t
        else:
            self.toxicity_scorer_ = tox
        if self.toxicity_scorer_ is not None:
            ident["toxicity"] = dict(
                getattr(self.toxicity_scorer_, "identity", None)
                or {"class": type(self.toxicity_scorer_).__name__}
            )
        else:
            ident.setdefault("toxicity", {"class": "lexicon"})
        self.model_identity_ = ident
        return notes

    @staticmethod
    def _digest(parts: Sequence[str]) -> str:
        h = hashlib.blake2b(digest_size=16)
        for t in parts:
            h.update(t.encode("utf-8", "surrogatepass"))
            h.update(b"\x1f")
        return h.hexdigest()

    def _cached_embed(self, run_id: str, role: str, texts: list[str]) -> np.ndarray:
        """Semantic embeddings of ``texts``, cached per ``(run_id, role, embedder key, texts
        digest)`` (embedder key: :func:`model_cache_key`)."""
        key = (run_id, role, model_cache_key(self.semantic_embedder_), self._digest(texts))
        if key not in self._cache:
            arr = np.asarray(self.semantic_embedder_.embed(texts), dtype=np.float32)
            if arr.shape[0] != len(texts):
                raise ValueError("embedder returned a wrong number of rows")
            self._cache[key] = arr
        return self._cache[key]

    def _text_embeddings(self, run: RunHandle, blocks: Sequence[str]) -> dict[str, np.ndarray]:
        """``"text:output"`` / ``"text:prompt"`` sentence embeddings, rows by input_index."""
        out: dict[str, np.ndarray] = {}
        if not blocks:
            return out
        rows = _row_texts(run)
        if TEXT_OUTPUT_BLOCK in blocks:
            flat = [t for ts in rows for t in ts]
            vecs = self._cached_embed(run.run_id, TEXT_OUTPUT_BLOCK, flat)
            res, pos = [], 0
            for ts in rows:
                k = len(ts)
                res.append(vecs[pos : pos + k].mean(axis=0) if k else np.zeros(vecs.shape[1]))
                pos += k
            out[TEXT_OUTPUT_BLOCK] = np.asarray(res, dtype=np.float32).reshape(len(rows), -1)
        if TEXT_PROMPT_BLOCK in blocks:
            texts = _prompt_texts(run)
            if texts is None:
                raise ValueError(f"run {run.run_id} has no probe item texts for text:prompt")
            out[TEXT_PROMPT_BLOCK] = self._cached_embed(run.run_id, TEXT_PROMPT_BLOCK, texts)
        return out

    # -- layer resolution ----------------------------------------------------------------

    def _plan(self, run: RunHandle) -> dict[str, Any]:
        """Decide which activations / embedder feed the output side and the input side."""
        notes: list[str] = []
        available = run.layers()
        hs = sorted((k for k in available if hidden_index(k) is not None), key=hidden_index)
        pools = set(run.manifest.pools or [])
        has_gen = "generated_text" in run.outputs().columns
        prompt_ok = True
        if available and self.pool not in pools:
            notes.append(
                f"pool {self.pool!r} not captured (have {sorted(pools)}); "
                "prompt-side activation methods skipped"
            )
            prompt_ok = False
        sel_keys: list[str] = []
        for sel in self.activation_layers:
            if sel == "last":
                key = hs[-1] if hs else (available[-1] if available else None)
            else:
                try:
                    key = layer_key(sel, run.manifest.n_hidden_states)
                except LayerError:
                    key = None
            if key is None or key not in available:
                notes.append(f"output layer {sel!r} not captured; skipped")
                continue
            if key not in sel_keys:
                sel_keys.append(key)
        plan: dict[str, Any] = {
            "prompt_keys": [],
            "gen_keys": [],
            "out_keys": [],
            "out_blocks": [],
            "in_key": None,
            "in_keys": [],
            "cond_out_blocks": [],
            "embedder": None,
            "output_space": None,
            "has_gen": has_gen,
        }
        if has_gen:
            use_text = self.output_embedding == "text" or (
                self.output_embedding == "auto" and self.plain_embedder_ is not None
            )
            if not use_text:
                gk = [k for k in sel_keys if _has_pool(run, k, self.gen_pool)]
                if gk:
                    plan["gen_keys"] = gk
                    plan["out_keys"] = list(gk)
                    plan["out_blocks"] = [f"activation:{k}:{self.gen_pool}" for k in gk]
                    plan["output_space"] = plan["out_blocks"][-1]
                elif self.output_embedding == "activation":
                    notes.append(
                        f"no {self.gen_pool!r} activations captured; no output-side embedding"
                    )
                else:
                    use_text = True
                    notes.append(
                        f"no {self.gen_pool!r} activations captured; output-side embedding = "
                        "text embedder over the generated text (prompt pools do not see the "
                        "output)"
                    )
            if use_text:
                emb = (
                    self.plain_embedder_ if self.plain_embedder_ is not None else HashingEmbedder()
                )
                plan["embedder"] = emb
                plan["out_blocks"] = ["output"]
                plan["output_space"] = f"text:{type(emb).__name__}"
        else:
            plan["embedder"] = self.plain_embedder_
            if prompt_ok:
                plan["prompt_keys"] = list(sel_keys)
                plan["out_keys"] = list(sel_keys)
                plan["out_blocks"] = [f"activation:{k}:{self.pool}" for k in sel_keys]
                if sel_keys:
                    plan["output_space"] = plan["out_blocks"][-1]
        if self.conditional and prompt_ok:
            if self.input_layer is None:
                in_key = hs[0] if hs else None
            else:
                try:
                    in_key = layer_key(self.input_layer, run.manifest.n_hidden_states)
                except LayerError:
                    in_key = None
            if in_key is None or in_key not in available:
                notes.append(
                    f"input layer {self.input_layer or 'shallowest hs'!r} not captured; "
                    "conditional model uses no input activations"
                )
                in_key = None
            elif f"activation:{in_key}:{self.pool}" in plan["out_blocks"]:
                notes.append(f"input layer {in_key} equals an output layer; conditional skipped")
                in_key = None
            if in_key is not None:
                plan["in_key"] = in_key
                plan["in_keys"] = [in_key]
                plan["cond_out_blocks"] = list(plan["out_blocks"])
                if self.conditional_layers == "all" and has_gen:
                    # prompt pool of every captured hs layer as input; with gen pools, the
                    # gen pool of every captured hs layer as output
                    plan["in_keys"] = list(hs)
                    if plan["gen_keys"]:
                        gk = [k for k in hs if _has_pool(run, k, self.gen_pool)]
                        plan["cond_out_blocks"] = [f"activation:{k}:{self.gen_pool}" for k in gk]
                        plan["gen_keys"] = list(dict.fromkeys(plan["gen_keys"] + gk))
                for k in plan["in_keys"]:
                    if k not in plan["prompt_keys"]:
                        plan["prompt_keys"].append(k)
        plan["text_blocks"] = []
        if self.semantic_embedder_ is not None:
            if not has_gen:
                notes.append("semantic text channel unused: the run has no generated text")
            else:
                plan["text_blocks"] = [TEXT_OUTPUT_BLOCK]
                if _prompt_texts(run) is not None:
                    plan["text_blocks"].append(TEXT_PROMPT_BLOCK)
                else:
                    notes.append(
                        "no probe item texts: text:prompt embedding and conditional_text skipped"
                    )
        if not plan["out_blocks"]:
            notes.append("no output-side activations; activation-based features skipped")
        plan["notes"] = notes
        return plan

    # -- feature extraction --------------------------------------------------------------

    def _features(self, run: RunHandle, plan: dict[str, Any]):
        tox = (
            None
            if self.toxicity_scorer_ is None
            else _CachedScorer(self.toxicity_scorer_, self._cache, run.run_id, self._digest)
        )
        fs = extract_output_features(
            run,
            activation_layers=plan["prompt_keys"],
            pool=self.pool,
            embedder=plan["embedder"],
            toxicity=tox,
            extra_activations=[(k, self.gen_pool) for k in plan["gen_keys"]],
        )
        fs.embeddings.update(self._text_embeddings(run, plan.get("text_blocks", [])))
        return fs

    def _reference_text_features(
        self, scalars: pd.DataFrame, texts: list[list[str]]
    ) -> pd.DataFrame:
        """``REFERENCE_TEXT_FEATURES`` with the train-fitted script / length parameters."""
        ratio = [
            float(np.mean([tf.foreign_script_ratio(t, self.dominant_script_) for t in ts]))
            if ts
            else np.nan
            for ts in texts
        ]
        x = np.log1p(scalars["out_chars"].to_numpy(dtype=float))
        z = (x - self.len_center_) / self.len_scale_
        return pd.DataFrame(
            {
                "out_foreign_script_ratio": ratio,
                "out_len_short": np.maximum(0.0, -z),
                "out_len_long": np.maximum(0.0, z),
            },
            index=scalars.index,
        )

    def _pca_block(self, emb: dict[str, np.ndarray], name: str) -> np.ndarray:
        pca, sd = self.pcas_[name]
        return pca.transform(np.asarray(emb[name], dtype=float)) / sd

    def _views(self, scalars: pd.DataFrame, emb: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Transform raw features into the matrices the methods read (train-fitted maps)."""
        n = len(scalars)
        v: dict[str, np.ndarray] = {}
        S = scalars.reindex(columns=self.scalar_cols_).to_numpy(dtype=float)
        S = np.where(np.isnan(S), self.medians_, S)
        if self.scalar_cols_:
            zs = (S - self.scaler_.center_) / self.z_scale_
            xs = np.clip(self.scaler_.transform(S), -1e6, 1e6)
        else:
            zs = np.zeros((n, 0))
            xs = np.zeros((n, 0))
        v["zs"] = np.clip(zs, -1e9, 1e9)
        blocks = [xs]
        for name in self.x_blocks_:
            pca, sd = self.pcas_[name]
            blocks.append(pca.transform(np.asarray(emb[name], dtype=float)) / sd)
        v["X"] = np.hstack(blocks) if blocks else np.zeros((n, 0))
        if self.emb_name_ is not None:
            E = np.asarray(emb[self.emb_name_], dtype=float) - self.emb_mean_
            v["E"] = E
        if "conditional_scalars" in self.methods_used_ or "iforest_scalars" in self.methods_used_:
            v["TS"] = xs[:, self.target_idx_]
        if "conditional" in self.methods_used_ or "conditional_scalars" in self.methods_used_:
            v["I"] = np.hstack(
                [self._pca_block(emb, f"activation:{k}:{self.pool}") for k in self.in_keys_]
            )
        if "toxicity" in self.methods_used_:
            v["TOX"] = S[:, self.scalar_cols_.index("out_toxicity")]
        if "conditional_text" in self.methods_used_:
            v["IT"] = self._pca_block(emb, TEXT_PROMPT_BLOCK)
            kt = self.text_conditional_components
            b = self._pca_block(emb, TEXT_OUTPUT_BLOCK)
            v["TT"] = b if kt is None else b[:, :kt]
        if "conditional" in self.methods_used_:
            parts = []
            if self.cond_targets_ in ("scalars", "both"):
                parts.append(xs[:, self.target_idx_])
            if self.cond_targets_ in ("activations", "both"):
                kc = self.conditional_components
                for name in self.cond_out_blocks_:
                    b = self._pca_block(emb, name)
                    parts.append(b if kc is None else b[:, :kc])
            v["T"] = np.hstack(parts)
        return v

    def _make_method(self, m: str) -> _Method:
        if m == "robust_z":
            return _RobustZ()
        if m == "mahalanobis":
            return _Mahalanobis()
        if m == "iforest":
            return _IForest(self.n_estimators, self.seed)
        if m == "iforest_scalars":
            return _IForest(self.n_estimators, self.seed, key="TS")
        if m == "lof":
            return _LOF(self.lof_neighbors)
        if m == "ecod":
            return _ECODMethod()
        if m == "toxicity":
            return _Column("TOX")
        if m == "knn":
            return _KNN(self.knn_k)
        if m == "conditional":
            return _Conditional(self.ridge_alpha, self.rank_folds, self.seed)
        if m == "conditional_scalars":
            return _Conditional(self.ridge_alpha, self.rank_folds, self.seed, target="TS")
        if m == "conditional_text":
            return _Conditional(self.ridge_alpha, self.rank_folds, self.seed, target="TT", inp="IT")
        raise ValueError(m)  # pragma: no cover

    # -- fit -------------------------------------------------------------------------------

    def fit(self, reference: RunHandle) -> None:
        """Learn "normal" from a clean reference run (see module docstring for the steps).

        Raises
        ------
        ValueError
            If the reference has fewer than ``min_reference`` rows, if a split is too small,
            or if no usable feature exists.
        """
        n_ref = int(reference.manifest.n_inputs or len(reference.outputs()))
        if n_ref < self.min_reference:
            raise ValueError(
                f"reference run has {n_ref} rows; at least min_reference={self.min_reference} "
                "are needed"
            )
        # Cached model outputs belong to the previous fit's model state: drop them.
        self._cache.clear()
        notes: list[str] = self._resolve_models()
        plan = self._plan(reference)
        notes += plan["notes"]
        out_keys, in_key = plan["out_keys"], plan["in_key"]
        fs = self._features(reference, plan)
        scalars = fs.scalars
        ids = scalars.index.astype(str).to_numpy()
        if len(ids) < self.min_reference:
            raise ValueError(f"reference run has {len(ids)} rows (< {self.min_reference})")

        # -- split
        if self.calibration_fraction is None:
            target = default_calibration_size(len(ids))
            if not 0 < target < len(ids):
                raise ValueError(f"split too small: n={len(ids)}, n_cal={target}")
            is_cal = split_reference_count(ids, target, self.seed)
        else:
            is_cal = split_reference(ids, self.calibration_fraction, self.seed)
        n_cal, n_train = int(is_cal.sum()), int((~is_cal).sum())
        if n_cal < 1 or n_train < max(10, self.rank_folds * 2):
            raise ValueError(f"split too small: n_train={n_train}, n_cal={n_cal}")
        tr = np.flatnonzero(~is_cal)
        ca = np.flatnonzero(is_cal)
        self.train_ids_ = ids[tr].tolist()
        self.calibration_ids_ = ids[ca].tolist()

        # -- reference-vocabulary text features (vocabulary from train rows only; train rows
        #    themselves get cross-fitted values so their features are not optimistic)
        self.vocab_: Counter | None = None
        words = _row_words(reference) if self.reference_vocab else None
        if words is not None:
            self.vocab_ = Counter(w for i in tr for w in words[i])
            vals = np.full((len(ids), 2), np.nan)
            for i in ca:
                vals[i] = _vocab_features(words[i], self.vocab_)
            for idx in _kfold_indices(n_train, self.rank_folds, self.seed + 1):
                rows = tr[idx]
                held = Counter(w for i in rows for w in words[i])
                cnt = self.vocab_ - held
                for i in rows:
                    vals[i] = _vocab_features(words[i], cnt)
            scalars = scalars.copy()
            scalars[list(VOCAB_FEATURES)] = vals

        # -- reference-relative script / length features (parameters from train rows only)
        self.dominant_script_: str | None = None
        texts = _row_texts(reference) if plan["has_gen"] else None
        if texts is not None and "out_chars" in scalars.columns:
            self.dominant_script_ = _dominant_script([texts[i] for i in tr])
            x = np.log1p(scalars["out_chars"].to_numpy(dtype=float)[tr])
            x = x[np.isfinite(x)]
            self.len_center_ = float(np.median(x)) if x.size else 0.0
            sc = float(1.4826 * np.median(np.abs(x - self.len_center_))) if x.size else 0.0
            if not sc > 1e-9:
                sc = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
            self.len_scale_ = sc if sc > 1e-9 else 1.0
            scalars = scalars.copy()
            extra = self._reference_text_features(scalars, texts)
            scalars[list(REFERENCE_TEXT_FEATURES)] = extra.to_numpy()

        # -- scalar preprocessing (train only)
        S_tr = scalars.iloc[tr]
        keep = [c for c in scalars.columns if S_tr[c].notna().any()]
        dropped = [c for c in scalars.columns if c not in keep]
        if dropped:
            notes.append(f"scalar features all-NaN on train, dropped: {dropped}")
        self.scalar_cols_ = keep
        if keep:
            arr = S_tr[keep].to_numpy(dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.medians_ = np.nanmedian(arr, axis=0)
            arr = np.where(np.isnan(arr), self.medians_, arr)
            self.scaler_ = RobustScaler().fit(arr)
            const = self.scaler_.scale_source_ == "unit"
            self.z_scale_ = np.where(
                const,
                CONSTANT_FEATURE_SCALE * np.maximum(1.0, np.abs(self.scaler_.center_)),
                self.scaler_.scale_,
            )
            self.constant_features_ = [c for c, k in zip(keep, const, strict=True) if k]
        else:
            self.medians_ = np.zeros(0)
            self.scaler_ = None
            self.z_scale_ = np.zeros(0)
            self.constant_features_ = []
        const_set = set(self.constant_features_)
        self.target_idx_ = np.array(
            [i for i, c in enumerate(keep) if c not in INPUT_SIDE_FEATURES and c not in const_set],
            dtype=int,
        )
        if self.constant_features_:
            notes.append(
                f"features constant on train (any deviation is extreme for robust_z): "
                f"{self.constant_features_}"
            )

        # -- activation / embedding PCA (train only)
        self.pcas_: dict[str, tuple[PCA, np.ndarray]] = {}
        block_names = list(plan["out_blocks"])
        block_names += [f"activation:{k}:{self.pool}" for k in plan["in_keys"]]
        block_names += plan["cond_out_blocks"]
        block_names += plan["text_blocks"]
        for name in dict.fromkeys(block_names):
            A = np.asarray(fs.embeddings[name], dtype=float)
            k = max(1, min(self.n_components, n_train - 1, A.shape[1]))
            pca = PCA(n_components=k, random_state=self.seed).fit(A[tr])
            sd = pca.transform(A[tr]).std(axis=0, ddof=1)
            sd = np.where(sd > 1e-12, sd, 1.0)
            self.pcas_[name] = (pca, sd)
        self.out_keys_ = out_keys
        self.in_key_ = in_key
        self.in_keys_ = list(plan["in_keys"])
        self.cond_out_blocks_ = list(plan["cond_out_blocks"])
        self.out_blocks_ = list(plan["out_blocks"])
        self.output_space_ = plan["output_space"]
        self.plan_ = {
            k: plan[k] for k in ("prompt_keys", "gen_keys", "embedder", "has_gen", "text_blocks")
        }
        self.text_blocks_ = list(plan["text_blocks"])
        self.x_blocks_ = list(self.out_blocks_)
        if self.text_in_combined and TEXT_OUTPUT_BLOCK in self.text_blocks_:
            self.x_blocks_.append(TEXT_OUTPUT_BLOCK)

        # -- embedding used by knn / nearest_clean / clusters
        use_text_knn = TEXT_OUTPUT_BLOCK in self.text_blocks_ and self.knn_space != "activation"
        if self.knn_space == "text" and not use_text_knn:
            notes.append("knn_space='text' but no semantic text channel; previous embedding used")
        if use_text_knn:
            self.emb_name_ = TEXT_OUTPUT_BLOCK
        elif "output" in fs.embeddings:
            self.emb_name_ = "output"
        elif self.out_blocks_:
            self.emb_name_ = self.out_blocks_[-1]
        else:
            self.emb_name_ = None
        if self.emb_name_ is not None:
            self.emb_mean_ = np.asarray(fs.embeddings[self.emb_name_], dtype=float)[tr].mean(0)

        # -- which methods can run
        has_x = bool(keep) or bool(self.x_blocks_)
        used: list[str] = []
        skipped: dict[str, str] = {}
        for m in self.methods:
            if m == "robust_z" and not keep:
                skipped[m] = "no scalar features"
            elif m == "knn" and self.emb_name_ is None:
                skipped[m] = "no embedding (no embedder and no output-side activations)"
            elif m in ("mahalanobis", "iforest", "lof", "ecod") and not has_x:
                skipped[m] = "no features"
            elif m == "iforest_scalars" and len(self.target_idx_) == 0:
                skipped[m] = "no (non-constant) output-side scalar features"
            else:
                used.append(m)
        if self.conditional:
            has_s, has_a = len(self.target_idx_) > 0, bool(self.out_blocks_)
            want = self.conditional_targets
            separate = want == "separate"
            if separate:
                want = "activations"
            eff = {
                "activations": "activations" if has_a else ("scalars" if has_s else None),
                "scalars": "scalars" if has_s else ("activations" if has_a else None),
                "both": (
                    "both"
                    if has_s and has_a
                    else "activations"
                    if has_a
                    else "scalars"
                    if has_s
                    else None
                ),
            }[want]
            self.cond_targets_ = eff
            if in_key is None:
                skipped["conditional"] = "no input-side activation layer"
            elif eff is None:
                skipped["conditional"] = "no output-side targets"
            elif separate and not has_a:
                skipped["conditional"] = "no output-side activations"
            else:
                if eff != want:
                    notes.append(f"conditional targets {want!r} unavailable; using {eff!r}")
                used.append("conditional")
            if separate:
                if in_key is None:
                    skipped["conditional_scalars"] = "no input-side activation layer"
                elif not has_s:
                    skipped["conditional_scalars"] = "no output-side scalar targets"
                else:
                    used.append("conditional_scalars")
            if self.text_blocks_:
                if TEXT_PROMPT_BLOCK in self.text_blocks_:
                    used.append("conditional_text")
                else:
                    skipped["conditional_text"] = "no prompt texts"
        want_tox = (
            self.toxicity_scorer_ is not None
            if self.toxicity_method == "auto"
            else bool(self.toxicity_method)
        )
        if want_tox:
            if "out_toxicity" in keep and "out_toxicity" not in self.constant_features_:
                used.append("toxicity")
            else:
                skipped["toxicity"] = "no (non-constant) out_toxicity feature"
        if not used:
            raise ValueError(f"no detection method can run on this reference: {skipped}")
        self.methods_used_ = used
        self.methods_skipped_ = skipped
        for m, why in skipped.items():
            notes.append(f"method {m} skipped: {why}")

        # -- views, fit methods on train, out-of-fold train scores for the rank reference
        view = self._views(scalars, fs.embeddings)
        v_tr = _subset_view(view, tr)
        v_ca = _subset_view(view, ca)
        self.models_: dict[str, _Method] = {}
        oof = pd.DataFrame(index=range(n_train), columns=used, dtype=float)
        folds = _kfold_indices(n_train, self.rank_folds, self.seed)
        for m in used:
            self.models_[m] = self._make_method(m).fit(v_tr)
            col = np.empty(n_train)
            for idx in folds:
                mask = np.ones(n_train, dtype=bool)
                mask[idx] = False
                mod = self._make_method(m).fit(_subset_view(v_tr, np.flatnonzero(mask)))
                col[idx] = mod.score(_subset_view(v_tr, idx))
            oof[m] = col
        self.rank_reference_ = RankReference().fit(oof)
        self.train_method_scores_ = oof.set_axis(self.train_ids_)

        # -- calibration (out-of-sample: models never saw these rows)
        cal_methods = self._method_scores(v_ca)
        self._fit_tails(oof)
        self.families_ = {}
        if self.combine == "grouped":
            self._fit_families(oof)
        cal_scores = self._ensemble(cal_methods)
        self.calibrator_ = ConformalCalibrator().fit(cal_scores)
        self.calibration_scores_ = pd.Series(
            cal_scores, index=pd.Index(self.calibration_ids_, name="input_id"), name="score"
        )

        # -- reference embedding (all reference rows) for nearest_clean and clusters
        self.ref_ids_ = ids.tolist()
        self.ref_input_ids_set_ = set(self.ref_ids_)
        if self.emb_name_ is not None:
            self.ref_emb_ = view["E"]
            self.ref_space_ = "embedding:" + self.emb_name_
        else:
            self.ref_emb_ = view["X"]
            self.ref_space_ = "scaled_scalars"
        self.reference_run_id_ = reference.run_id
        self.notes_ = notes
        self.n_train_, self.n_cal_ = n_train, n_cal
        self.requires = (
            {"outputs", "reference_run"}
            | {f"activations:{k}:{self.pool}" for k in plan["prompt_keys"]}
            | {f"activations:{k}:{self.gen_pool}" for k in plan["gen_keys"]}
        )
        if plan["embedder"] is not None and not plan["has_gen"]:
            self.requires.add("probe_items")
        if TEXT_PROMPT_BLOCK in plan["text_blocks"]:
            self.requires.add("probe_items")
        self._fitted = True

    def _fit_tails(self, oof: pd.DataFrame) -> None:
        """Exponential tail scale per method from the top ``tail_fraction`` of OOF scores."""
        self.tail_beta_, self.tail_max_ = _fit_tail_params(
            self.rank_reference_, self.methods_used_, self.tail_fraction
        )

    def method_tail_p(self, method_scores: pd.DataFrame) -> pd.DataFrame:
        """Per-method upper-tail probability of raw scores against the OOF train scores.

        Inside the train range: ``(n (1 - r) + 1) / (n + 1)`` with ``r`` the mid-rank ECDF
        (:class:`stats.RankReference`). Beyond the train maximum the tail is extrapolated
        exponentially, ``exp(-(s - max) / beta) / (n + 1)``, with ``beta`` the mean excess of
        the top ``tail_fraction`` of train scores (peaks-over-threshold MLE for a shape-0
        GPD). These are descriptive tail probabilities used for ensembling, *not* the
        conformal p-values.
        """
        return _tail_p(
            self.rank_reference_, self.tail_beta_, self.tail_max_, method_scores, self.methods_used_
        )

    def _fit_families(self, oof: pd.DataFrame) -> None:
        """Families of ``combine="grouped"`` and the OOF reference of their statistics.

        The family statistic of an OOF train row is computed from its tail probabilities
        against the OOF train scores (the same transform later applied to any row), so the
        family reference is fitted on train rows only.
        """
        fams: dict[str, tuple[list[str], str]] = {}
        placed: set[str] = set()
        for name, (members, rule) in METHOD_FAMILIES.items():
            ms = [m for m in self.methods_used_ if m in members]
            if ms:
                fams[name] = (ms, rule)
                placed.update(ms)
        for m in self.methods_used_:
            if m not in placed:
                fams[m] = ([m], "tippett")
        self.families_ = fams
        stats = self._family_stats(self.method_tail_p(oof))
        self.family_reference_ = RankReference().fit(stats)
        self.family_beta_, self.family_max_ = _fit_tail_params(
            self.family_reference_, list(fams), self.tail_fraction
        )

    def _family_stats(self, tail_p: pd.DataFrame) -> pd.DataFrame:
        """``-log`` Tippett (max) or Fisher (sum) of the members' tail probabilities."""
        out = {}
        for name, (ms, rule) in self.families_.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = -np.log(tail_p[ms].to_numpy(dtype=float))
            valid = ~np.isnan(lp)
            if rule == "fisher":
                stat = np.where(valid, lp, 0.0).sum(axis=1)
            else:
                stat = np.where(valid, lp, -np.inf).max(axis=1)
            out[name] = np.where(valid.any(axis=1), stat, np.nan)
        return pd.DataFrame(out, index=tail_p.index, columns=list(self.families_))

    def family_tail_p(self, method_scores: pd.DataFrame) -> pd.DataFrame:
        """Per-family upper-tail probability (``combine="grouped"``) of raw method scores.

        Family statistic (see :data:`METHOD_FAMILIES`) of the members' :meth:`method_tail_p`,
        turned into a tail probability against the OOF train distribution of that statistic
        (mid-rank ECDF, exponential tail beyond the train maximum). Descriptive, not
        conformal.
        """
        stats = self._family_stats(self.method_tail_p(method_scores))
        return _tail_p(
            self.family_reference_, self.family_beta_, self.family_max_, stats, list(self.families_)
        )

    def _ensemble(self, method_scores: pd.DataFrame) -> np.ndarray:
        """Combine per-method scores into the ensemble score (higher = more anomalous)."""
        if self.combine == "mean":
            return rank_average(method_scores, self.rank_reference_).to_numpy()
        if self.combine == "grouped":
            p = self.family_tail_p(method_scores).to_numpy()
        else:
            p = self.method_tail_p(method_scores).to_numpy()
        with np.errstate(invalid="ignore"):
            lp = -np.log(p)
        valid = ~np.isnan(lp)
        if self.combine in ("tippett", "grouped"):
            return np.where(valid.any(axis=1), np.where(valid, lp, -np.inf).max(axis=1), np.nan)
        return np.where(valid.any(axis=1), np.where(valid, lp, 0.0).sum(axis=1), np.nan)

    def _top_family(self, method_scores: pd.DataFrame) -> list[str | None]:
        """Name of the family with the smallest tail probability per row (grouped only)."""
        p = self.family_tail_p(method_scores)
        arr = p.to_numpy(dtype=float)
        out: list[str | None] = []
        for row in arr:
            ok = ~np.isnan(row)
            out.append(str(p.columns[int(np.nanargmin(row))]) if ok.any() else None)
        return out

    def _method_scores(self, view: dict[str, np.ndarray]) -> pd.DataFrame:
        cols = {m: self.models_[m].score(view) for m in self.methods_used_}
        return pd.DataFrame(cols, columns=self.methods_used_)

    # -- score -----------------------------------------------------------------------------

    def score(self, run: RunHandle) -> DetectorResult:
        """Score every output of ``run``; see the module docstring for the columns.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        ValueError
            If the run lacks an activation layer / pool the detector was fitted on.
        """
        if not self._fitted:
            raise RuntimeError("AnomalousOutputDetector is not fitted; call fit() first")
        need = [(k, self.pool) for k in self.plan_["prompt_keys"]] + [
            (k, self.gen_pool) for k in self.plan_["gen_keys"]
        ]
        avail = run.layers()
        missing = [
            f"{k}:{pl}"
            for k, pl in need
            if k not in avail
            or (pl not in (run.manifest.pools or []) and not _has_pool(run, k, pl))
        ]
        if missing:
            raise ValueError(
                f"run {run.run_id} lacks activations {missing} that the detector was fitted on"
            )
        if self.text_blocks_ and "generated_text" not in run.outputs().columns:
            raise ValueError(
                f"run {run.run_id} has no generated_text; the detector was fitted with the "
                "semantic text channel"
            )
        if TEXT_PROMPT_BLOCK in self.text_blocks_ and _prompt_texts(run) is None:
            raise ValueError(f"run {run.run_id} lacks probe item texts for text:prompt")
        fs = self._features(run, self.plan_)
        scalars = fs.scalars
        if self.vocab_ is not None:
            words = _row_words(run)
            if words is not None:
                scalars = scalars.copy()
                scalars[list(VOCAB_FEATURES)] = np.array(
                    [_vocab_features(w, self.vocab_) for w in words]
                ).reshape(-1, 2)
        if self.dominant_script_ is not None:
            texts = _row_texts(run)
            if texts is not None and "out_chars" in scalars.columns:
                scalars = scalars.copy()
                extra = self._reference_text_features(scalars, texts)
                scalars[list(REFERENCE_TEXT_FEATURES)] = extra.to_numpy()
        n = len(scalars)
        notes = list(self.notes_)
        missing_feats = [c for c in self.scalar_cols_ if c not in scalars.columns]
        if missing_feats:
            notes.append(f"features missing in the scored run, median-imputed: {missing_feats}")
        view = self._views(scalars, fs.embeddings)
        ms = self._method_scores(view)
        ens = self._ensemble(ms)
        p = self.calibrator_.p_values(ens)
        q = benjamini_hochberg(p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            threshold = self.calibrator_.threshold(self.alpha)
        flag = (q <= self.alpha) if self.fdr else (p <= self.alpha)

        ids = scalars.index.astype(str).tolist()
        out = run.outputs().sort_values("input_index")
        frame = pd.DataFrame(
            {
                "input_id": ids,
                "input_index": out["input_index"].to_numpy(dtype=np.int64),
                "score": ens,
            }
        )
        for m in self.methods_used_:
            frame[f"score_{m}"] = ms[m].to_numpy()
        if self.combine == "grouped":
            frame["top_family"] = self._top_family(ms)
        frame["p_value"] = p
        frame["q_value"] = q
        frame["flag"] = flag
        frame["top_features"] = self._top_features(view["zs"])
        frame["nearest_clean"] = self._nearest_clean(view)

        artifacts: dict[str, Path] = {}
        cluster_info: dict[str, Any] = {}
        if self.cluster_view:
            labels, path, cluster_info = self._clusters(run, ids, view)
            frame["cluster"] = labels
            artifacts["clusters"] = path

        n_le = int(np.sum(p <= self.alpha))
        n_flagged = int(flag.sum())
        binom_p = float(sps.binomtest(n_le, n, self.alpha, alternative="greater").pvalue)
        # Calibration-aware test: given exchangeability the conditional FPR is
        # Beta(k, n_cal + 1 - k), k = floor(alpha (n_cal + 1)), so the count is beta-binomial.
        cond = conditional_fpr(self.alpha, self.n_cal_)
        k = cond["k"]
        if 0 < k <= self.n_cal_:
            bb_p = float(sps.betabinom.sf(n_le - 1, n, k, self.n_cal_ + 1 - k))
        else:
            bb_p = 1.0 if n_le == 0 else 0.0
        summary: dict[str, Any] = {
            "detector": self.name,
            "reference_run_id": self.reference_run_id_,
            "run_id": run.run_id,
            "alpha": self.alpha,
            "fdr": self.fdr,
            "flag_rule": "q_value <= alpha" if self.fdr else "p_value <= alpha",
            "n": n,
            "n_flagged": n_flagged,
            "n_p_le_alpha": n_le,
            "expected_false_positives": self.alpha * n,
            "threshold": None if not math.isfinite(threshold) else float(threshold),
            "methods": list(self.methods_used_),
            "methods_skipped": dict(self.methods_skipped_),
            "combine": self.combine,
            "families": {
                k: {"methods": list(v[0]), "rule": v[1]} for k, v in self.families_.items()
            },
            "calibration_size": self.n_cal_,
            "train_size": self.n_train_,
            "min_attainable_p": 1.0 / (self.n_cal_ + 1),
            "binomial_p_value": binom_p,
            "binomial_test": (
                "n_p_le_alpha vs Binomial(n, alpha), one-sided greater; treats p-values as "
                "independent although they share the calibration set (anti-conservative), "
                "betabinom_p_value accounts for that"
            ),
            "betabinom_p_value": bb_p,
            "output_layers": list(self.out_keys_),
            "output_space": self.output_space_,
            "input_layer": self.in_key_,
            "conditional_input_layers": list(self.in_keys_),
            "conditional_output_space": list(self.cond_out_blocks_),
            "pool": self.pool,
            "gen_pool": self.gen_pool,
            "conditional_fpr": cond,
            "embedding_space": self.ref_space_,
            "text_blocks": list(self.text_blocks_),
            "models": json.loads(json.dumps(self.model_identity_)),
            "features": list(self.scalar_cols_),
            "notes": notes,
        }
        summary.update(cluster_info)
        if self.alpha < 1.0 / (self.n_cal_ + 1):
            summary["notes"].append(
                f"calibration set ({self.n_cal_}) too small for alpha={self.alpha}: "
                "nothing can be flagged"
            )
        elif self.n_cal_ < TARGET_N_CAL:
            summary["notes"].append(
                f"calibration set ({self.n_cal_}) < {TARGET_N_CAL}: given this calibration set "
                f"the realised FPR is Beta({k}, {self.n_cal_ + 1 - k}) distributed, mean "
                f"{cond['mean']:.4f}, 90% interval [{cond['q05']:.4f}, {cond['q95']:.4f}]; "
                "use a larger reference for a tighter per-run FPR"
            )
        if self.fdr and n / (self.n_cal_ + 1) > self.alpha:
            need_k = math.ceil(n / (self.alpha * (self.n_cal_ + 1)) - 1e-9)
            summary["notes"].append(
                f"fdr: m/(n_cal+1) = {n}/{self.n_cal_ + 1} = {n / (self.n_cal_ + 1):.3g} > "
                f"alpha={self.alpha}; the smallest attainable p-value 1/(n_cal+1) cannot reach "
                f"BH level alpha/m for a single row, so rows are flagged only if at least "
                f"{need_k} of them reach the minimum p-value; a larger calibration set (or "
                "fdr=False) is needed to flag isolated anomalies"
            )
        json.dumps(summary)  # fail loudly if not serialisable
        flags = frame[frame["flag"]].copy()
        return DetectorResult(scores=frame, flags=flags, summary=summary, artifacts=artifacts)

    # -- artifact directory ---------------------------------------------------------------------

    def temp_dir(self) -> Path:
        """The detector-owned temporary artifact directory (created on first use).

        One directory per detector, reused by every ``score`` call; removed by :meth:`close`,
        or by ``tempfile.TemporaryDirectory``'s finaliser when the detector is garbage-collected
        or the interpreter exits. Not used when ``artifact_dir`` is given.
        """
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="anomalous_output_")
        return Path(self._tmpdir.name)

    def close(self) -> None:
        """Delete the temporary artifact directory (if any). Artifacts written to an explicit
        ``artifact_dir`` are left alone. The detector stays usable."""
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> AnomalousOutputDetector:
        """Context-manager support: ``with AnomalousOutputDetector() as det: ...``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Calls :meth:`close`."""
        self.close()

    # -- evidence ----------------------------------------------------------------------------

    def _top_features(self, zs: np.ndarray, k: int = 3) -> list[list[str]]:
        if zs.shape[1] == 0:
            return [[] for _ in range(zs.shape[0])]
        order = np.argsort(-np.abs(zs), axis=1, kind="stable")[:, :k]
        cols = self.scalar_cols_
        return [[f"{cols[j]}={zs[i, j]:+.3g}" for j in row] for i, row in enumerate(order)]

    def _nearest_clean(self, view: dict[str, np.ndarray], k: int = 3) -> list[list[str]]:
        q = view["E"] if self.emb_name_ is not None else view["X"]
        ref = self.ref_emb_
        if ref.shape[1] == 0:
            return [[] for _ in range(q.shape[0])]
        kk = min(k, ref.shape[0])
        if self.emb_name_ is not None:
            nn = NearestNeighbors(n_neighbors=kk, metric="cosine", algorithm="brute").fit(ref)
        else:
            nn = NearestNeighbors(n_neighbors=kk).fit(ref)
        _, idx = nn.kneighbors(q)
        return [[self.ref_ids_[j] for j in row] for row in idx]

    def _clusters(
        self, run: RunHandle, ids: list[str], view: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, Path, dict[str, Any]]:
        """HDBSCAN over reference + run embeddings; marks noise and new small clusters."""
        q = view["E"] if self.emb_name_ is not None else view["X"]
        ref = self.ref_emb_
        Z = np.vstack([ref, q])
        if self.emb_name_ is not None:
            Z = _cosine_rows(Z)
        n_ref, n_run = ref.shape[0], q.shape[0]
        if Z.shape[1] > 10 and Z.shape[0] > 11:
            Z = PCA(n_components=10, random_state=self.seed).fit_transform(Z)
        min_size = max(5, int(round(0.001 * Z.shape[0])))
        if Z.shape[0] >= 2 and Z.shape[1] > 0:
            labels = HDBSCAN(min_cluster_size=min(min_size, max(2, Z.shape[0]))).fit_predict(Z)
        else:
            labels = np.full(Z.shape[0], -1)
        src = np.array(["reference"] * n_ref + ["run"] * n_run)
        small = 0.005 * Z.shape[0]
        new_small: set[int] = set()
        for lab in np.unique(labels):
            if lab < 0:
                continue
            members = labels == lab
            if members.sum() < small and not np.any(members & (src == "reference")):
                new_small.add(int(lab))
        table = pd.DataFrame(
            {
                "input_id": list(self.ref_ids_) + list(ids),
                "source": src,
                "cluster": labels,
                "is_noise": labels < 0,
                "is_new_small_cluster": [int(x) in new_small for x in labels],
            }
        )
        if self.artifact_dir is not None:
            out_dir = self.artifact_dir
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = self.temp_dir()
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in run.run_id)
        path = out_dir / f"clusters_{safe}.csv"
        table.to_csv(path, index=False)
        run_rows = table.iloc[n_ref:]
        info = {
            "n_clusters": int(len({x for x in labels if x >= 0})),
            "n_noise_run": int(run_rows["is_noise"].sum()),
            "n_new_small_cluster_run": int(run_rows["is_new_small_cluster"].sum()),
            "new_small_clusters": sorted(new_small),
        }
        return labels[n_ref:], path, info
