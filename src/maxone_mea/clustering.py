"""Shared scientific clustering engine for the W and A phenotype views.

Modeled on the ephysflow ``sua/clustering.py`` design: this module contains
algorithms and gates only. ``celltypes.py`` (waveform morphology) and
``activity_clusters.py`` (baseline activity/dynamics) build their feature
matrices and output tables, then delegate fitting, stability audits, gate
evaluation, and selection ordering to the primitives here so both views apply
one identical scientific contract.

Key contract points enforced here rather than in the callers:

- The k=1 null is evaluated across covariance families. A candidate k>1 GMM
  must beat the BEST one-component model of any family (always including
  ``full``, which can express correlated single continua). Comparing only
  within the candidate's own family lets a diagonal k=2 "beat" a diagonal k=1
  on data that a full-covariance k=1 explains better than either.
- Confident-cluster-size gates use method-appropriate confidence semantics.
  GMM posteriors and HDBSCAN membership probabilities are probabilities and
  are compared against ``minimum_assignment_probability``. K-means/Ward have
  no probabilistic confidence; their per-sample silhouette pseudo-confidence
  is compared against the silhouette gate instead of being silently treated
  as a posterior.
- Cross-method consensus only pairs candidates with the same realized number
  of clusters, so a k=3 solution cannot borrow agreement from a k=2 partner.
- Uncertainty is reported at two levels. A per-unit posterior/membership from a
  single fit says how confident THAT fit was about THAT unit; the pairwise
  co-assignment probability accumulated across the stability refits says how
  often two units actually travel together when the data are perturbed. The
  second is the statement a reader needs to judge whether a cluster boundary is
  real, and it is available for free from refits the stability audit already
  performs (see :func:`partition_subsample_stability`).
- 1-D modality diagnostics (:func:`modality_diagnostics`) are REPORT-ONLY and
  must never appear in any acceptance gate; see that function's docstring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


CLUSTERING_METHODS = ("gmm", "kmeans", "ward", "hdbscan")

#: Methods whose per-sample confidence is a probability (posterior or density
#: membership). All other methods report silhouette pseudo-confidence.
PROBABILISTIC_CONFIDENCE_METHODS = frozenset({"gmm", "hdbscan"})


class PhenotypeScaler:
    """Fit on the reference cohort and apply the same bounded scale to new units."""

    def __init__(self, mode: str = "robust"):
        if mode not in {"robust", "standard"}:
            raise ValueError(f"Unknown phenotype scaler: {mode}")
        self.mode = mode

    def fit_transform(self, values):
        values = np.asarray(values, dtype=float)
        std = np.nanstd(values, axis=0)
        if self.mode == "robust":
            self.center = np.nanmedian(values, axis=0)
            q25, q75 = np.nanpercentile(values, [25, 75], axis=0)
            scale = (q75 - q25) / 1.349
        else:
            self.center = np.nanmean(values, axis=0)
            scale = std
        self.scale = np.where(scale > 0, scale, np.where(std > 0, std, 1.0))
        return self.transform(values)

    def transform(self, values):
        return np.clip((np.asarray(values, dtype=float) - self.center) / self.scale, -8.0, 8.0)


def standardize(values: np.ndarray) -> np.ndarray:
    """Canonical feature scaling for every phenotype view: median/IQR + clip.

    THIS IS THE SINGLE SCALING DEFINITION FOR THE W AND A VIEWS. Callers must
    use it instead of a bare ``sklearn.preprocessing.RobustScaler``; a bare
    RobustScaler performs the median/IQR part but leaves the tails unbounded,
    and the difference is scientific, not cosmetic:

    - GMM: one unit sitting 40 robust-SDs out is cheapest to explain with its
      own near-degenerate component. That component is a "cell class" of n=1
      created by a single outlier, and because it raises the likelihood it can
      also carry a k>1 candidate past the dBIC-vs-k=1 gate.
    - Ward/K-means: squared-distance criteria are dominated by the largest
      residuals, so an unbounded outlier can bend the whole partition around
      itself rather than around the population structure.
    - Silhouette/Calinski-Harabasz then score that outlier-driven split as
      excellent separation, because it genuinely is far from everything.

    Clipping at +/-8 robust SDs keeps such a unit at the extreme of the
    distribution (it stays the most extreme point, and its rank is unchanged)
    without letting its exact magnitude dictate the partition. Units clipped
    here are not censored from the tables: they keep their raw feature values
    and their quality flags, only the *fitting* geometry is bounded.

    The scale is the IQR/1.349 (the Gaussian-consistent robust SD) with a
    std fallback and a final fallback of 1.0, so a constant feature yields
    zeros rather than NaN/inf.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    return PhenotypeScaler().fit_transform(values)


def stratum_min_cluster_size(n_units: int, *, floor: int, fraction: float) -> int:
    """Minimum admissible cluster size for a stratum of ``n_units`` units.

    Used by the nested taxonomy (waveform stratum -> within-stratum activity
    leaves), where the strata have very different sizes. A single absolute
    floor is wrong at both ends:

    - A pure floor (say 10) lets a 600-unit stratum be "split" into 590 + 10.
      That 10-unit sliver is almost never a class; it is the tail of one
      distribution, and reporting it as a leaf invents a cell type.
    - A pure fraction (say 8%) makes a 40-unit stratum need 4 units per leaf,
      which is fine, but a 20-unit stratum need 2, which is not.

    Taking ``max(floor, ceil(fraction * n_units))`` therefore scales the demand
    with the stratum so a large stratum cannot be split into one big class plus
    a sliver, while a small stratum stays splittable at the declared floor
    rather than being made unsplittable by an absolute count borrowed from the
    full population.
    """
    n_units = int(n_units)
    floor = int(floor)
    fraction = float(fraction)
    if n_units < 0:
        raise ValueError(f"n_units must be >= 0, got {n_units}")
    if floor < 1:
        raise ValueError(f"floor must be >= 1, got {floor}")
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be a finite value in [0, 1], got {fraction}")
    # Round before the ceiling: binary-float dust (0.08 * 100 landing on
    # 8.000000000000002) would otherwise silently demand one extra unit.
    scaled = float(np.round(fraction * n_units, 12))
    return max(floor, int(np.ceil(scaled)))


def confidence_threshold_for_method(
    method: str,
    *,
    minimum_assignment_probability: float,
    minimum_silhouette: float,
) -> float:
    """Return the confident-membership threshold in each method's own units.

    GMM/HDBSCAN confidences are probabilities and use the posterior threshold
    directly. K-means/Ward confidences are ``(silhouette + 1) / 2`` remapped to
    [0, 1]; requiring the posterior threshold there would silently demand
    silhouette >= 2 * threshold - 1 (0.6 at the 0.80 default), a far stricter
    and non-comparable gate. They are held to the declared silhouette gate on
    the same remapped scale instead.
    """
    if method in PROBABILISTIC_CONFIDENCE_METHODS:
        return float(minimum_assignment_probability)
    return float((float(minimum_silhouette) + 1.0) / 2.0)


def fit_partition(
    values: np.ndarray,
    *,
    method: str,
    n_clusters: int | None,
    seed: int,
    covariance_type: str = "full",
    min_cluster_size: int = 5,
    hdbscan_min_samples: int = 5,
    gmm_reg_covar: float = 1e-6,
    gmm_n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one clustering candidate and return (labels, confidence)."""
    from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
    from sklearn.metrics import silhouette_samples
    from sklearn.mixture import GaussianMixture

    if method == "gmm":
        if n_clusters is None:
            raise ValueError("GMM requires n_clusters")
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type=covariance_type,
            random_state=seed,
            n_init=gmm_n_init,
            reg_covar=gmm_reg_covar,
        ).fit(values)
        return model.predict(values), np.max(model.predict_proba(values), axis=1)
    if method == "kmeans":
        if n_clusters is None:
            raise ValueError("K-means requires n_clusters")
        labels = KMeans(n_clusters=n_clusters, n_init=50, random_state=seed).fit_predict(values)
    elif method == "ward":
        if n_clusters is None:
            raise ValueError("Ward clustering requires n_clusters")
        labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(values)
    elif method == "hdbscan":
        eff_min_samples = max(1, min(int(hdbscan_min_samples), max(1, len(values) - 1)))
        eff_min_cluster = max(2, min(int(min_cluster_size), max(2, len(values) - 1)))
        model = HDBSCAN(
            min_cluster_size=eff_min_cluster,
            min_samples=eff_min_samples,
            copy=True,
        ).fit(values)
        return (
            np.asarray(model.labels_, dtype=int),
            np.asarray(model.probabilities_, dtype=float),
        )
    else:
        raise ValueError(f"Unsupported clustering method: {method}")

    if len(np.unique(labels)) > 1:
        confidence = np.clip(
            (silhouette_samples(values, labels) + 1.0) / 2.0,
            0.0,
            1.0,
        )
    else:
        confidence = np.ones(len(labels), dtype=float)
    return np.asarray(labels, dtype=int), np.asarray(confidence, dtype=float)


def best_k1_null_bic(
    values: np.ndarray,
    *,
    covariance_types: list[str],
    seed: int,
    gmm_reg_covar: float = 1e-6,
    gmm_n_init: int = 10,
) -> tuple[float, str, dict[str, float]]:
    """Fit the one-component null across covariance families and keep the best.

    ``full`` is always included so a correlated single continuum has a null
    model able to express its covariance; without it a diagonal-only grid can
    "reject" k=1 on data that is one correlated cluster.
    Returns ``(best_bic, best_family, per_family_bic)``; ``best_bic`` is NaN
    when no family converges.
    """
    from sklearn.mixture import GaussianMixture

    families = list(dict.fromkeys([*(str(item) for item in covariance_types), "full"]))
    per_family: dict[str, float] = {}
    for family in families:
        try:
            model = GaussianMixture(
                n_components=1,
                covariance_type=family,
                random_state=seed,
                n_init=gmm_n_init,
                reg_covar=gmm_reg_covar,
            ).fit(values)
        except (ValueError, np.linalg.LinAlgError):
            continue
        per_family[family] = float(model.bic(values))
    if not per_family:
        return np.nan, "", per_family
    best_family = min(per_family, key=per_family.get)
    return per_family[best_family], best_family, per_family


def cluster_quality(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    unique = np.unique(labels[labels >= 0])
    valid = labels >= 0
    if len(unique) <= 1 or int(valid.sum()) <= len(unique):
        return {
            "silhouette": np.nan,
            "calinski_harabasz": np.nan,
            "davies_bouldin": np.nan,
        }
    return {
        "silhouette": float(silhouette_score(values[valid], labels[valid])),
        "calinski_harabasz": float(calinski_harabasz_score(values[valid], labels[valid])),
        "davies_bouldin": float(davies_bouldin_score(values[valid], labels[valid])),
    }


def _ari_noise_safe(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Compute ARI treating negative HDBSCAN noise labels (-1) as distinct singletons."""
    from sklearn.metrics import adjusted_rand_score

    def _split_noise(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.int64).copy()
        neg = np.flatnonzero(out < 0)
        if neg.size:
            out[neg] = -1 - np.arange(neg.size, dtype=np.int64)
        return out

    return float(adjusted_rand_score(_split_noise(labels_a), _split_noise(labels_b)))


def partition_metrics(
    values: np.ndarray,
    labels: np.ndarray,
    confidence: np.ndarray,
    *,
    confidence_threshold: float,
    groups: np.ndarray | None,
    expected_k: int | None = None,
) -> dict[str, Any]:
    """Size/coverage/separation metrics for one fitted partition.

    ``confidence_threshold`` must already be in the fitting method's own
    confidence units; use :func:`confidence_threshold_for_method`.
    """
    labels = np.asarray(labels, dtype=int)
    confidence = np.asarray(confidence, dtype=float)
    assigned = labels >= 0
    assigned_labels = np.unique(labels[assigned])
    sizes = pd.Series(labels[assigned]).value_counts()
    confident_sizes = [
        int(np.sum((labels == label) & np.isfinite(confidence) & (confidence >= confidence_threshold)))
        for label in assigned_labels
    ]
    missing_expected_component = bool(expected_k is not None and len(assigned_labels) < int(expected_k))
    min_groups_per_cluster = np.nan
    max_single_group_fraction = np.nan
    if groups is not None and len(assigned_labels):
        group_values = np.asarray(groups).astype(str)
        group_counts: list[int] = []
        dominant_fractions: list[float] = []
        for label in assigned_labels:
            _, counts = np.unique(group_values[labels == label], return_counts=True)
            group_counts.append(len(counts))
            dominant_fractions.append(float(counts.max() / counts.sum()))
        min_groups_per_cluster = float(min(group_counts))
        max_single_group_fraction = float(max(dominant_fractions))
    return {
        "minimum_realized_cluster_size": (
            0 if missing_expected_component else (int(sizes.min()) if not sizes.empty else 0)
        ),
        "minimum_confident_cluster_size": (
            0
            if missing_expected_component
            else (int(min(confident_sizes)) if confident_sizes else 0)
        ),
        "confidence_threshold_applied": float(confidence_threshold),
        "assigned_fraction": float(np.mean(assigned)),
        "noise_fraction": float(np.mean(~assigned)),
        "min_groups_per_cluster": min_groups_per_cluster,
        "max_single_group_fraction": max_single_group_fraction,
        **cluster_quality(values, labels),
    }


def _fold_values(
    values: np.ndarray,
    selection: np.ndarray,
    raw_values: np.ndarray | None,
    fold_transform: Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """Scale a stability fold using only the rows that fold retains.

    Passing the already-scaled matrix would let the held-out rows influence the
    median/IQR used to scale the retained rows, which is exactly the leakage a
    leave-one-group-out audit is supposed to rule out.
    """
    if raw_values is None or fold_transform is None:
        return values[selection]
    return fold_transform(raw_values[selection])


@dataclass(frozen=True)
class SubsampleStabilityResult:
    """Everything the subsample refits observed, including pairwise counts.

    Returned by :func:`partition_subsample_stability` only when the caller asks
    for ``collect_coassignment=True``; the default return stays the historical
    ``(mean_ari, p10_ari, n_successes)`` tuple so existing call sites in
    ``celltypes.py`` / ``activity_clusters.py`` keep working unchanged.

    ``n_repeats_both_retained`` / ``n_repeats_coassigned`` are ``(n, n)``
    integer count matrices over the ORIGINAL row indices of ``values``:
    ``both[i, j]`` counts converged refits whose subsample contained both i and
    j, ``coassigned[i, j]`` counts the subset of those in which they also
    received the same non-noise label. They are counts, not a probability, so
    the reader can see the denominator; :func:`coassignment_probability_frame`
    turns them into the ratio. The diagonal counts how often each sample was
    retained at all (both[i, i] == coassigned[i, i]) and is skipped by the
    frame helper.
    """

    mean_ari: float
    p10_ari: float
    n_successes: int
    n_repeats_both_retained: np.ndarray
    n_repeats_coassigned: np.ndarray

    def as_tuple(self) -> tuple[float, float, int]:
        """The historical 3-tuple, for callers that only need the ARI summary."""
        return self.mean_ari, self.p10_ari, self.n_successes


def partition_subsample_stability(
    values: np.ndarray,
    reference_labels: np.ndarray,
    *,
    method: str,
    n_clusters: int | None,
    repeats: int,
    seed: int,
    covariance_type: str = "full",
    min_cluster_size: int = 5,
    hdbscan_min_samples: int = 5,
    gmm_reg_covar: float = 1e-6,
    raw_values: np.ndarray | None = None,
    fold_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    collect_coassignment: bool = False,
) -> tuple[float, float, int] | SubsampleStabilityResult:
    """Mean/p10 ARI after refitting on repeated 80% subsamples.

    With ``collect_coassignment=True`` the SAME refits additionally accumulate,
    for every pair of samples, how often both were retained and how often they
    were retained AND co-assigned, and the return type becomes
    :class:`SubsampleStabilityResult` instead of the 3-tuple. No extra fits are
    performed: the pairwise evidence is a by-product of the stability audit,
    and a second function that re-ran 100 fits to obtain it would double the
    cost while answering a question these fits already answer.

    Why co-assignment is worth reporting at all: a per-unit posterior from the
    single reference fit describes how confident that one model was, under its
    own assumptions, about that one unit. Co-assignment describes how often two
    units actually end up in the same cluster when the sample is perturbed,
    which is the quantity a reader needs to decide whether the boundary drawn
    between two putative classes is a real gap or an artifact of one fit.

    Cost note: the count matrices are ``n x n`` int64, so ``collect_coassignment``
    is opt-in rather than always-on.
    """
    n_samples = len(values)
    # Allocated only when asked for: two n x n int64 matrices are ~2 * 8 * n^2
    # bytes, which is free for a few hundred units and emphatically not free for
    # a few thousand, and this function runs once per candidate model.
    both_retained = (
        np.zeros((n_samples, n_samples), dtype=np.int64) if collect_coassignment else None
    )
    coassigned = (
        np.zeros((n_samples, n_samples), dtype=np.int64) if collect_coassignment else None
    )

    def finish(mean_ari: float, p10_ari: float, n_successes: int):
        if not collect_coassignment:
            return mean_ari, p10_ari, n_successes
        return SubsampleStabilityResult(
            mean_ari=mean_ari,
            p10_ari=p10_ari,
            n_successes=n_successes,
            n_repeats_both_retained=both_retained,
            n_repeats_coassigned=coassigned,
        )

    assigned_labels = np.unique(reference_labels[reference_labels >= 0])
    if repeats <= 0 or n_samples < 6 or len(assigned_labels) < 2:
        # All-zero count matrices, i.e. an explicit "no repeat ever observed
        # this pair", which the frame helper reports as NaN with a zero
        # denominator rather than as a co-assignment probability of 0.
        return finish(np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    sample_size = min(
        len(values) - 1,
        max(len(assigned_labels) + 2, int(np.ceil(0.80 * len(values)))),
    )
    # HDBSCAN's min_cluster_size is an absolute count: keeping it fixed on a
    # ~20% smaller subsample demands a systematically LARGER cluster fraction
    # than the reference fit required, penalizing HDBSCAN relative to
    # GMM/K-means in the stability audit. Scale it by the subsample fraction
    # (floored at 2, HDBSCAN's minimum meaningful value).
    fold_min_cluster_size = min_cluster_size
    if method == "hdbscan":
        fold_min_cluster_size = max(
            2, int(round(min_cluster_size * sample_size / len(values)))
        )
    scores: list[float] = []
    for repeat in range(repeats):
        indices = np.sort(rng.choice(len(values), size=sample_size, replace=False))
        try:
            labels, _ = fit_partition(
                _fold_values(values, indices, raw_values, fold_transform),
                method=method,
                n_clusters=n_clusters,
                seed=seed + repeat + 1,
                covariance_type=covariance_type,
                min_cluster_size=fold_min_cluster_size,
                hdbscan_min_samples=hdbscan_min_samples,
                gmm_reg_covar=gmm_reg_covar,
            )
        except (ValueError, np.linalg.LinAlgError):
            # The refit did not converge at all; it carries no information
            # about stability either way. It is likewise excluded from the
            # co-assignment denominator: no labels were produced, so this
            # repeat observed nothing about any pair.
            continue
        if collect_coassignment:
            labels = np.asarray(labels, dtype=int)
            # Accumulated BEFORE the collapse check below: a fold that collapsed
            # to one occupied cluster really did place every retained pair in the
            # same cluster, and dropping it would make co-assignment look more
            # discriminating than the refits actually were. The collapse is
            # already punished where it belongs, in the ARI (scored 0.0).
            both_retained[np.ix_(indices, indices)] += 1
            for label in np.unique(labels):
                if label < 0:
                    # HDBSCAN noise. Two samples both labelled -1 are NOT
                    # co-assigned: -1 is the absence of an assignment, not a
                    # cluster they jointly belong to. Counting the noise bin as
                    # a cluster would report the highest pairwise confidence for
                    # exactly the units the fit refused to place, and would let
                    # a mostly-noise refit masquerade as perfect agreement.
                    continue
                members = indices[labels == label]
                coassigned[np.ix_(members, members)] += 1
        if len(np.unique(labels[labels >= 0])) < 2:
            # A refit that collapses to one occupied cluster is direct evidence
            # of instability and scores ARI = 0. Dropping it would let a
            # partition that almost never reproduces report a near-perfect mean.
            scores.append(0.0)
            continue
        scores.append(_ari_noise_safe(reference_labels[indices], labels))
    if not scores:
        return finish(np.nan, np.nan, 0)
    return finish(
        float(np.mean(scores)), float(np.quantile(scores, 0.10)), len(scores)
    )


def coassignment_probability_frame(
    n_repeats_both_retained: np.ndarray,
    n_repeats_coassigned: np.ndarray,
    *,
    minimum_joint_retentions: int = 10,
    sample_ids: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Long-form pairwise co-assignment table from the two count matrices.

    One row per unordered pair (i < j; the diagonal is dropped because "a unit
    is co-assigned with itself" is not a statement about cluster structure).
    Columns:

    ``sample_index_a`` / ``sample_index_b``
        Row indices into the matrix that was clustered.
    ``sample_id_a`` / ``sample_id_b``
        Present only when ``sample_ids`` is supplied, so the table can be joined
        back to unit keys without the caller re-deriving positional order.
    ``n_repeats_both_retained``
        Denominator: converged refits whose 80% subsample contained both units.
    ``n_repeats_coassigned``
        Numerator: of those, how many gave both units the same non-noise label.
    ``coassignment_probability``
        Numerator / denominator, or NaN when the denominator is below
        ``minimum_joint_retentions``. The NaN pairs are still emitted WITH their
        counts: "we only ever saw this pair together twice" is a different and
        more useful report than a silently omitted row or a 0.5 computed from
        two observations.
    ``sufficient_joint_retentions`` / ``minimum_joint_retentions_applied``
        Audit columns making the NaN rule and its threshold explicit in the
        artifact instead of implicit in this docstring.

    Scientific point (see also :func:`partition_subsample_stability`): a
    per-unit posterior from one fit reports that fit's confidence under its own
    model; co-assignment reports how often two units travel together across
    refits on perturbed samples. When a reader asks "is the boundary between
    these two classes real?", the honest answer is the distribution of
    co-assignment probabilities within versus across the proposed classes, not
    the mean posterior.

    Note the table is O(n^2) rows by construction (n = 400 units -> ~80k rows);
    that is inherent to a pairwise report, and callers writing it to disk should
    expect that size rather than be surprised by it.
    """
    both = np.asarray(n_repeats_both_retained)
    together = np.asarray(n_repeats_coassigned)
    # Loud failure: a mismatched or non-square pair of matrices means the caller
    # mixed up two fits, and a silently reindexed table would attribute one
    # fit's pairwise evidence to another fit's units.
    if both.ndim != 2 or both.shape[0] != both.shape[1]:
        raise ValueError(
            f"n_repeats_both_retained must be a square matrix, got shape {both.shape}"
        )
    if together.shape != both.shape:
        raise ValueError(
            "co-assignment matrices must have the same shape, got "
            f"{together.shape} and {both.shape}"
        )
    if np.any(together > both):
        raise ValueError(
            "n_repeats_coassigned exceeds n_repeats_both_retained for at least "
            "one pair; the two matrices did not come from the same accumulation"
        )
    n_samples = int(both.shape[0])
    if sample_ids is not None and len(sample_ids) != n_samples:
        raise ValueError(
            f"sample_ids has {len(sample_ids)} entries but the matrices cover "
            f"{n_samples} samples"
        )
    index_a, index_b = np.triu_indices(n_samples, k=1)
    both_counts = both[index_a, index_b].astype(np.int64)
    together_counts = together[index_a, index_b].astype(np.int64)
    minimum_joint = int(minimum_joint_retentions)
    sufficient = both_counts >= max(1, minimum_joint)
    probability = np.full(both_counts.shape, np.nan, dtype=float)
    probability[sufficient] = (
        together_counts[sufficient] / both_counts[sufficient]
    )
    frame = pd.DataFrame(
        {
            "sample_index_a": index_a.astype(int),
            "sample_index_b": index_b.astype(int),
            "n_repeats_both_retained": both_counts,
            "n_repeats_coassigned": together_counts,
            "coassignment_probability": probability,
            "sufficient_joint_retentions": sufficient,
            "minimum_joint_retentions_applied": minimum_joint,
        }
    )
    if sample_ids is not None:
        ids = np.asarray(sample_ids, dtype=object)
        frame.insert(2, "sample_id_a", ids[index_a])
        frame.insert(3, "sample_id_b", ids[index_b])
    return frame


def leave_one_group_out_stability(
    values: np.ndarray,
    reference_labels: np.ndarray,
    groups: np.ndarray | None,
    *,
    method: str,
    n_clusters: int | None,
    seed: int,
    covariance_type: str = "full",
    min_cluster_size: int = 5,
    hdbscan_min_samples: int = 5,
    gmm_reg_covar: float = 1e-6,
    raw_values: np.ndarray | None = None,
    fold_transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> float:
    """Refit after removing each subject/recording and compare retained labels."""
    if groups is None:
        return np.nan
    groups = np.asarray(groups).astype(str)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return np.nan
    scores: list[float] = []
    for index, group in enumerate(unique_groups):
        keep = groups != group
        if int(keep.sum()) < max(6, 2 * max(2, int(n_clusters or 2))):
            continue
        try:
            labels, _ = fit_partition(
                _fold_values(values, keep, raw_values, fold_transform),
                method=method,
                n_clusters=n_clusters,
                seed=seed + index + 1,
                covariance_type=covariance_type,
                min_cluster_size=min_cluster_size,
                hdbscan_min_samples=hdbscan_min_samples,
                gmm_reg_covar=gmm_reg_covar,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if len(np.unique(labels[labels >= 0])) < 2:
            scores.append(0.0)
            continue
        scores.append(_ari_noise_safe(reference_labels[keep], labels))
    return float(np.mean(scores)) if scores else np.nan


#: Conventional reference value for the bimodality coefficient: BC of the
#: uniform distribution, 5/9 = 0.5556. Samples above it are conventionally
#: called "possibly bimodal", below it "unimodal". It is a heuristic landmark
#: from the descriptive-statistics literature (SAS's BC), NOT a test with a
#: false-positive rate, which is why it is reported next to every BC value
#: instead of being applied as a decision rule anywhere in this pipeline.
BIMODALITY_COEFFICIENT_REFERENCE = 5.0 / 9.0


def modality_diagnostics(
    values: np.ndarray,
    *,
    feature: str = "",
) -> dict[str, Any]:
    """Report-only 1-D modality descriptors for one feature vector.

    ############################################################################
    # THESE NUMBERS ARE REPORT-ONLY AND MUST NEVER ENTER AN ACCEPTANCE GATE.
    ############################################################################

    Cluster structure in this pipeline is decided multivariately: a candidate
    k>1 must beat the BEST cross-family k=1 GMM null by ``dBIC``, clear the
    silhouette gate, reproduce across 80% subsample refits and across
    leave-one-recording-out refits, and agree with an independent method. That
    chain is a strictly stronger test than any statistic computed on a single
    marginal, because a genuine cell-class split can be invisible in every 1-D
    projection (two classes separated along a diagonal of trough-to-peak x
    half-width), and, conversely, a 1-D histogram can look convincingly
    bimodal because of a covariate (recording, depth, firing rate) that the
    multivariate model absorbs.

    They exist because a reader who is shown a trough-to-peak histogram will
    ask "is that marginal actually bimodal?", and that question deserves a
    number in the artifact rather than an eyeball on a figure. Feeding these
    numbers back into the k decision would replace the strong test with the
    weak one.

    Returns a row with:

    ``feature``, ``n``, ``n_non_finite_dropped``
        Which vector this is, how many finite values it had, and how many
        NaN/inf values were dropped before computing anything.
    ``skewness``, ``excess_kurtosis``
        The bias-corrected sample moments the coefficient is built from,
        reported so the BC can be recomputed/audited from the table.
    ``bimodality_coefficient``
        ``BC = (skew^2 + 1) / (kurt + 3 * (n - 1)^2 / ((n - 2) * (n - 3)))``
        with Fisher (excess) kurtosis. The intuition: bimodal samples have low
        kurtosis (mass in two shoulders, not one peak plus tails) and/or high
        skew, both of which drive BC up.
    ``bimodality_coefficient_reference``, ``bimodality_coefficient_exceeds_reference``
        The 5/9 landmark and a descriptive comparison against it. Descriptive:
        no gate reads this column.
    ``dip_statistic``, ``dip_p_value``
        Hartigan's dip test, the actual hypothesis test for unimodality
        (H0: the sample comes from a unimodal distribution). Computed only if
        the optional ``diptest`` package is importable; otherwise both are NaN.
        No hand-rolled dip is attempted: the dip is a least-concave-majorant /
        greatest-convex-minorant construction whose p-value needs a calibrated
        null table, and a subtly wrong dip reported as a dip is worse than an
        honest NaN.
    ``modality_test_status``
        Why the dip columns look the way they do: ``dip_computed``,
        ``diptest_package_not_installed``, ``insufficient_finite_samples``,
        ``zero_variance``, or ``dip_failed:<ExceptionType>``.
    """
    # scipy is a hard dependency of this package, imported inside the function
    # to match this module's convention of keeping the heavy statistical
    # imports off the module import path.
    from scipy import stats

    raw = np.asarray(values, dtype=float).ravel()
    finite = raw[np.isfinite(raw)]
    n = int(finite.size)
    row: dict[str, Any] = {
        "feature": str(feature),
        "n": n,
        "n_non_finite_dropped": int(raw.size - n),
        "skewness": np.nan,
        "excess_kurtosis": np.nan,
        "bimodality_coefficient": np.nan,
        "bimodality_coefficient_reference": float(BIMODALITY_COEFFICIENT_REFERENCE),
        "bimodality_coefficient_exceeds_reference": pd.NA,
        "dip_statistic": np.nan,
        "dip_p_value": np.nan,
        "modality_test_status": "",
    }
    # n >= 4 is a hard requirement of the BC denominator ((n - 2) * (n - 3)),
    # not a tuning choice.
    if n < 4:
        row["modality_test_status"] = "insufficient_finite_samples"
        return row
    spread = float(np.std(finite))
    if not np.isfinite(spread) or spread <= 0.0:
        # A constant feature has undefined standardized moments; reporting
        # BC = NaN with a status is honest, reporting 0 or 1 would not be.
        row["modality_test_status"] = "zero_variance"
        return row

    # Bias-corrected (sample) moments, matching the SAS definition the 5/9
    # reference value comes from; the biased population moments would shift BC
    # relative to that landmark for small n.
    skewness = float(stats.skew(finite, bias=False))
    excess_kurtosis = float(stats.kurtosis(finite, fisher=True, bias=False))
    denominator = excess_kurtosis + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    row["skewness"] = skewness
    row["excess_kurtosis"] = excess_kurtosis
    if np.isfinite(denominator) and denominator != 0.0:
        coefficient = float((skewness**2 + 1.0) / denominator)
        row["bimodality_coefficient"] = coefficient
        row["bimodality_coefficient_exceeds_reference"] = bool(
            coefficient > BIMODALITY_COEFFICIENT_REFERENCE
        )

    try:
        import diptest  # type: ignore[import-not-found]
    except ImportError:
        # The expected path in environments without the optional dependency:
        # NaN dip columns plus a status that names the missing package, so a
        # reader never mistakes "not installed" for "tested and unimodal".
        row["modality_test_status"] = "diptest_package_not_installed"
        return row
    try:
        dip_statistic, dip_p_value = diptest.diptest(finite)
    except Exception as error:  # pragma: no cover - depends on optional package
        # Report-only diagnostics must not take the run down; the failure is
        # named in the status column instead of being swallowed.
        row["modality_test_status"] = f"dip_failed:{type(error).__name__}"
        return row
    row["dip_statistic"] = float(dip_statistic)
    row["dip_p_value"] = float(dip_p_value)
    row["modality_test_status"] = "dip_computed"
    return row


def modality_diagnostics_frame(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Tidy one-row-per-feature modality table for a set of named columns.

    Report-only, exactly as :func:`modality_diagnostics`: this table belongs
    next to the marginal histograms in the artifact, never in a gate.

    Missing columns fail loudly rather than being skipped: a silently absent
    feature would leave a reader believing the diagnostic set covered every
    feature the view actually clustered on.
    """
    requested = [str(column) for column in columns]
    missing = [column for column in requested if column not in frame.columns]
    if missing:
        raise KeyError(
            f"modality diagnostics requested for absent columns: {missing}"
        )
    rows = [
        modality_diagnostics(frame[column].to_numpy(), feature=column)
        for column in requested
    ]
    if not rows:
        # Explicit empty frame with the full schema, so downstream writers and
        # readers see the same columns whether or not any feature was requested.
        return pd.DataFrame(
            columns=list(modality_diagnostics(np.array([]), feature="").keys())
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class GateThresholds:
    """Declared acceptance gates shared by every phenotype view."""

    minimum_silhouette: float = 0.25
    minimum_bic_improvement: float = 10.0
    minimum_subsample_ari: float = 0.80
    minimum_stability_success_fraction: float = 0.80
    minimum_leave_one_group_out_ari: float = 0.75
    minimum_method_agreement_ari: float = 0.75
    minimum_groups_per_cluster: int = 2
    maximum_single_group_fraction: float = 0.80
    minimum_assigned_fraction: float = 0.80
    stability_repeats: int = 100
    require_method_consensus: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GateThresholds":
        return cls(
            minimum_silhouette=float(config.get("minimum_silhouette", 0.25)),
            minimum_bic_improvement=float(config.get("minimum_bic_improvement_vs_k1", 10.0)),
            minimum_subsample_ari=float(config.get("minimum_subsample_ari", 0.80)),
            minimum_stability_success_fraction=float(
                config.get("minimum_stability_success_fraction", 0.80)
            ),
            minimum_leave_one_group_out_ari=float(config.get("minimum_leave_one_group_out_ari", 0.75)),
            minimum_method_agreement_ari=float(config.get("minimum_method_agreement_ari", 0.75)),
            minimum_groups_per_cluster=int(config.get("minimum_groups_per_cluster", 2)),
            maximum_single_group_fraction=float(config.get("maximum_single_group_fraction", 0.80)),
            minimum_assigned_fraction=float(config.get("minimum_assigned_fraction", 0.80)),
            stability_repeats=int(config.get("bootstrap_repeats", 100)),
            require_method_consensus=bool(config.get("require_method_consensus", True)),
        )


def add_scientific_gates(
    frame: pd.DataFrame,
    thresholds: GateThresholds,
    *,
    size_column: str = "required_minimum_cluster_size",
    stability_success_column: str = "bootstrap_successes",
) -> pd.DataFrame:
    """Evaluate the shared per-candidate gates and add pass/fail columns.

    The frame must carry the metric columns produced by
    :func:`partition_metrics` plus ``n_clusters``, ``method``,
    ``bic_improvement_vs_k1``, ``subsample_ari_mean``,
    ``leave_one_group_out_ari``, ``group_gate_applied`` and the two
    parameterized columns.
    """
    frame = frame.copy()

    def col(name: str, default: Any) -> pd.Series:
        if name in frame:
            return frame[name]
        return pd.Series(default, index=frame.index)

    is_multi = col("n_clusters", 0).fillna(0).astype(float) > 1
    group_gate = col("group_gate_applied", False).fillna(False)
    required_size = col(size_column, np.inf).fillna(np.inf)
    minimum_stability_successes = int(
        np.ceil(
            thresholds.minimum_stability_success_fraction
            * max(0, thresholds.stability_repeats)
        )
    )
    frame["meets_minimum_cluster_size"] = (
        col("minimum_realized_cluster_size", 0).fillna(0) >= required_size
    )
    frame["meets_confident_minimum_cluster_size"] = (
        col("minimum_confident_cluster_size", 0).fillna(0) >= required_size
    )
    frame["passes_silhouette"] = (
        col("silhouette", np.nan) >= thresholds.minimum_silhouette
    ).fillna(False)
    frame["passes_subsample_stability"] = (thresholds.stability_repeats <= 0) | (
        col("subsample_ari_mean", np.nan) >= thresholds.minimum_subsample_ari
    ).fillna(False)
    # A mean ARI computed from only a handful of converged refits says little
    # about stability, so require most refits to have been scored.
    frame["passes_stability_coverage"] = (thresholds.stability_repeats <= 0) | (
        col(stability_success_column, 0).fillna(0) >= minimum_stability_successes
    )
    frame["passes_leave_one_group_out"] = (~group_gate) | (
        col("leave_one_group_out_ari", np.nan) >= thresholds.minimum_leave_one_group_out_ari
    ).fillna(False)
    frame["passes_group_coverage"] = (~group_gate) | (
        (col("min_groups_per_cluster", np.nan) >= thresholds.minimum_groups_per_cluster)
        & (col("max_single_group_fraction", np.nan) <= thresholds.maximum_single_group_fraction)
    ).fillna(False)
    frame["passes_assigned_fraction"] = (
        col("assigned_fraction", 0.0).fillna(0.0) >= thresholds.minimum_assigned_fraction
    )
    frame["passes_model_evidence"] = (~col("method", "").eq("gmm")) | (
        (
            col("bic_improvement_vs_k1", np.nan).fillna(-np.inf)
            >= thresholds.minimum_bic_improvement
        )
        & col("converged", True).fillna(False).astype(bool)
    )
    required = [
        "meets_minimum_cluster_size",
        "meets_confident_minimum_cluster_size",
        "passes_silhouette",
        "passes_subsample_stability",
        "passes_stability_coverage",
        "passes_leave_one_group_out",
        "passes_group_coverage",
        "passes_assigned_fraction",
        "passes_model_evidence",
    ]
    frame["accepted_without_method_consensus"] = is_multi & frame[required].all(axis=1)
    return frame


def annotate_method_consensus(
    diagnostics: pd.DataFrame,
    partitions: dict[str, tuple[Any, np.ndarray]],
    thresholds: GateThresholds,
    *,
    eligible_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Score cross-method agreement between accepted candidates.

    ``partitions`` maps model_id to ``(fit_index_marker, labels)`` where the
    marker identifies the fitted row set (any object supporting ``==`` /
    ``.equals``; use the pandas index of fitted rows). Consensus partners must
    be a different method, the same fitted rows, and the SAME realized number
    of clusters — a k=3 solution must not borrow agreement from a k=2 one.
    """
    diagnostics = diagnostics.copy()
    diagnostics["method_agreement_ari"] = np.nan
    diagnostics["agreement_model_id"] = pd.NA
    # Distinguishes "no qualified partner existed" (a fallback, not evidence of
    # disagreement) from an actually scored partner comparison, so downstream
    # selection reasons cannot imply low-ARI disagreement when the same-k
    # partner merely failed its own gates.
    diagnostics["consensus_partner_status"] = pd.NA
    accepted = diagnostics["accepted_without_method_consensus"].fillna(False)
    if eligible_mask is not None:
        accepted = accepted & eligible_mask.reindex(diagnostics.index, fill_value=False)
    eligible_indices = diagnostics.index[accepted]
    for row_index in eligible_indices:
        model_id = str(diagnostics.at[row_index, "model_id"])
        method = str(diagnostics.at[row_index, "method"])
        if model_id not in partitions:
            continue
        marker, labels = partitions[model_id]
        agreements: list[tuple[str, float]] = []
        for other_index in eligible_indices:
            other_id = str(diagnostics.at[other_index, "model_id"])
            other_method = str(diagnostics.at[other_index, "method"])
            if other_id == model_id or other_method == method:
                continue
            if other_id not in partitions:
                continue
            if int(diagnostics.at[other_index, "n_clusters"]) != int(
                diagnostics.at[row_index, "n_clusters"]
            ):
                continue
            other_marker, other_labels = partitions[other_id]
            if hasattr(marker, "equals"):
                if not marker.equals(other_marker):
                    continue
            elif marker != other_marker:
                continue
            agreements.append(
                (other_id, _ari_noise_safe(labels, other_labels))
            )
        if agreements:
            agreement_model_id, agreement = max(agreements, key=lambda item: item[1])
            diagnostics.at[row_index, "method_agreement_ari"] = agreement
            diagnostics.at[row_index, "agreement_model_id"] = agreement_model_id
            diagnostics.at[row_index, "consensus_partner_status"] = (
                "independent_partner_agreement_scored"
            )
        else:
            diagnostics.at[row_index, "consensus_partner_status"] = (
                "no_qualified_independent_method_partner"
            )
    diagnostics["passes_method_consensus"] = (not thresholds.require_method_consensus) | (
        diagnostics["method_agreement_ari"].fillna(-np.inf)
        >= thresholds.minimum_method_agreement_ari
    )
    diagnostics["accepted"] = diagnostics["accepted_without_method_consensus"].fillna(
        False
    ) & diagnostics["passes_method_consensus"].fillna(False)
    return diagnostics


def robustness_selection_key(
    row: pd.Series,
    thresholds: GateThresholds,
) -> tuple[float, ...]:
    """Order accepted candidates: weakest robustness score first, then
    separation, then parsimony, then model evidence."""
    group_score = (
        float(row["leave_one_group_out_ari"]) if bool(row.get("group_gate_applied", False)) else 1.0
    )
    subsample_score = (
        float(row["subsample_ari_mean"]) if thresholds.stability_repeats > 0 else 1.0
    )
    consensus_score = (
        float(row["method_agreement_ari"]) if thresholds.require_method_consensus else 1.0
    )
    components = [
        value if np.isfinite(value) else 0.0
        for value in (group_score, subsample_score, consensus_score)
    ]
    silhouette = float(row.get("silhouette", np.nan))
    davies_bouldin = float(row.get("davies_bouldin", np.nan))
    bic = float(row.get("bic", np.nan))
    return (
        min(components),
        silhouette if np.isfinite(silhouette) else -np.inf,
        -davies_bouldin if np.isfinite(davies_bouldin) else -np.inf,
        -float(row["n_clusters"]),
        -bic if np.isfinite(bic) else -np.inf,
    )
