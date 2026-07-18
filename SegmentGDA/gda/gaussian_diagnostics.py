"""
Gaussian Assumption Diagnostics for GDA-based Few-Shot Segmentation

Provides quantitative verification of the Gaussian distribution assumption
used in Gaussian Discriminant Analysis (GDA). This module implements:

1. Mahalanobis distance chi-squared Q-Q diagnostics
2. Per-dimension marginal normality analysis
3. Power transform effectiveness evaluation

These diagnostics address the common reviewer concern:
"How do you quantitatively verify that the features follow a Gaussian distribution?"

Usage:
    from gda.gaussian_diagnostics import diagnose_gaussianity
    results = diagnose_gaussianity(fg_features, bg_features, gda_classifier)
"""

import torch
import numpy as np
from scipy.stats import chi2, pearsonr, skew, kurtosis
from typing import Dict, Optional, Tuple


@torch.no_grad()
def compute_mahalanobis_distances(
    features: torch.Tensor,
    mean: torch.Tensor,
    cov_inv: torch.Tensor,
) -> torch.Tensor:
    """
    Compute squared Mahalanobis distances: D^2 = (x-mu)^T Sigma^{-1} (x-mu)

    Args:
        features: [N, D] feature vectors
        mean: [D] mean vector
        cov_inv: [D, D] inverse covariance matrix

    Returns:
        D2: [N] squared Mahalanobis distances
    """
    diff = features - mean.unsqueeze(0)  # [N, D]
    left = diff @ cov_inv                 # [N, D]
    D2 = torch.sum(left * diff, dim=-1)  # [N]
    return D2


@torch.no_grad()
def chi2_qq_diagnostics(
    D2: torch.Tensor,
    d: int,
    n_quantiles: int = 500,
) -> Dict:
    """
    Q-Q diagnostics comparing Mahalanobis distances against chi^2(d).

    Under the multivariate normal assumption, squared Mahalanobis distances
    of the population should follow a chi^2 distribution with d degrees of
    freedom (where d is the feature dimension).

    Key metric: qq_correlation measures how well the empirical distances
    match the theoretical chi^2 quantiles. Values closer to 1.0 indicate
    better agreement with the Gaussian assumption.

    Args:
        D2: [N] squared Mahalanobis distances (from training data)
        d: degrees of freedom (feature dimension)
        n_quantiles: number of quantiles for Q-Q plot

    Returns:
        dict with keys:
            qq_correlation: Pearson r between empirical and theoretical quantiles
            mean_D2 / var_D2: empirical mean and variance of D^2
            expected_mean / expected_var: theoretical values (d, 2d)
            mean_relative_deviation: |mean_D2 - d| / d
            var_relative_deviation: |var_D2 - 2d| / 2d
            n_samples: number of samples used
    """
    n = D2.shape[0]
    n_quantiles = min(n_quantiles, n)

    # Theoretical chi^2(d) quantiles
    p = np.linspace(0.001, 0.999, n_quantiles)
    theoretical = chi2.ppf(p, df=d)

    # Empirical quantiles (sorted D^2 at corresponding percentiles)
    D2_sorted = torch.sort(D2)[0].cpu().numpy()
    idx = np.linspace(0, n - 1, n_quantiles).astype(int)
    empirical = D2_sorted[idx]

    # Q-Q Pearson correlation
    qq_corr, qq_p = pearsonr(theoretical, empirical)

    # Summary statistics
    mean_D2 = D2.mean().item()
    var_D2 = D2.var().item()
    expected_mean = float(d)
    expected_var = float(2 * d)

    mean_dev = abs(mean_D2 - expected_mean) / expected_mean if expected_mean > 0 else 0.0
    var_dev = abs(var_D2 - expected_var) / expected_var if expected_var > 0 else 0.0

    return {
        "qq_correlation": qq_corr,
        "qq_p_value": qq_p,
        "mean_D2": mean_D2,
        "var_D2": var_D2,
        "expected_mean": expected_mean,
        "expected_var": expected_var,
        "mean_relative_deviation": mean_dev,
        "var_relative_deviation": var_dev,
        "n_samples": n,
    }


@torch.no_grad()
def per_dimension_normality(
    features: torch.Tensor,
    n_sample_dims: int = 20,
) -> Dict:
    """
    Check marginal (per-dimension) normality on a random subset.

    For a univariate normal distribution:
        - Skewness = 0 (symmetric)
        - Kurtosis (Pearson) = 3 (mesokurtic)

    Args:
        features: [N, D] feature vectors
        n_sample_dims: number of random dimensions to analyze

    Returns:
        dict with per-dimension skewness/kurtosis summary
    """
    N, D = features.shape
    n_sample_dims = min(n_sample_dims, D)

    # Randomly sample dimensions
    dims = np.random.choice(D, size=n_sample_dims, replace=False)

    skewness_vals = []
    kurtosis_vals = []

    for dim in dims:
        vals = features[:, dim].cpu().numpy()
        skewness_vals.append(skew(vals))
        # fisher=False gives Pearson kurtosis (normal=3)
        kurtosis_vals.append(kurtosis(vals, fisher=False))

    skewness_vals = np.array(skewness_vals)
    kurtosis_vals = np.array(kurtosis_vals)

    return {
        "n_dimensions_sampled": n_sample_dims,
        "mean_skewness": float(skewness_vals.mean()),
        "std_skewness": float(skewness_vals.std()),
        "mean_abs_skewness": float(np.abs(skewness_vals).mean()),
        "fraction_dims_with_abs_skewness_lt_0_5": float((np.abs(skewness_vals) < 0.5).mean()),
        "mean_kurtosis": float(kurtosis_vals.mean()),
        "std_kurtosis": float(kurtosis_vals.std()),
        "kurtosis_deviation_from_3": float(abs(kurtosis_vals.mean() - 3.0)),
        "n_samples": N,
    }


@torch.no_grad()
def power_transform_effectiveness(
    raw_features: torch.Tensor,
    transformed_features: torch.Tensor,
    n_sample_dims: int = 10,
) -> Dict:
    """
    Evaluate how the power transform improves Gaussianity.

    Compares per-dimension absolute skewness before and after
    the Tukey's ladder power transform: f(x) = sign(x) * sqrt(|x|).

    A reduction in mean absolute skewness indicates the transform
    is making the distribution more Gaussian-like.

    Args:
        raw_features: [N, D] raw (pre-transform) DINOv3 features
        transformed_features: [N, D] post-power-transform features
        n_sample_dims: number of dimensions to compare

    Returns:
        dict with before/after skewness comparison
    """
    N, D = raw_features.shape
    n_sample_dims = min(n_sample_dims, D)
    dims = np.random.choice(D, size=n_sample_dims, replace=False)

    skew_before = []
    skew_after = []

    for dim in dims:
        raw_vals = raw_features[:, dim].cpu().numpy()
        tform_vals = transformed_features[:, dim].cpu().numpy()
        skew_before.append(abs(skew(raw_vals)))
        skew_after.append(abs(skew(tform_vals)))

    mean_before = float(np.mean(skew_before))
    mean_after = float(np.mean(skew_after))
    reduction = (mean_before - mean_after) / (mean_before + 1e-10)

    return {
        "n_dimensions_sampled": n_sample_dims,
        "mean_abs_skewness_before": mean_before,
        "mean_abs_skewness_after": mean_after,
        "skewness_reduction_pct": reduction * 100,
    }


@torch.no_grad()
def full_diagnostics(
    fg_features: torch.Tensor,
    bg_features: torch.Tensor,
    fg_mean: torch.Tensor,
    bg_mean: torch.Tensor,
    fg_cov_inv: torch.Tensor,
    bg_cov_inv: torch.Tensor,
    feature_dim: int,
    fg_only: bool = False,
    raw_fg_features: Optional[torch.Tensor] = None,
    pre_l2_fg_features: Optional[torch.Tensor] = None,
) -> Dict:
    """
    Run full Gaussian assumption diagnostics for a single episode.

    Computes:
    1. Mahalanobis distance chi^2 Q-Q diagnostics for FG and BG
    2. Per-dimension marginal normality checks
    3. Power transform effectiveness (if raw features provided)

    Args:
        fg_features: [N_fg, D] foreground features (post-transform + L2 norm)
        bg_features: [N_bg, D] background features (post-transform + L2 norm)
        fg_mean: [D] foreground mean vector
        bg_mean: [D] background mean vector
        fg_cov_inv: [D, D] foreground inverse covariance
        bg_cov_inv: [D, D] background inverse covariance
        feature_dim: feature dimension D
        fg_only: if True, only foreground is modeled
        raw_fg_features: optional [N_fg, D] pre-power-transform features
        pre_l2_fg_features: optional [N_fg, D] post-power, pre-L2 features

    Returns:
        dict with nested diagnostic results
    """
    results = {}

    # 1. Mahalanobis distance chi^2 diagnostics
    if fg_features.shape[0] > 0:
        fg_D2 = compute_mahalanobis_distances(fg_features, fg_mean, fg_cov_inv)
        results["fg"] = chi2_qq_diagnostics(fg_D2, feature_dim)
    else:
        results["fg"] = {"n_samples": 0, "qq_correlation": None}

    if bg_features.shape[0] > 0 and not fg_only:
        bg_D2 = compute_mahalanobis_distances(bg_features, bg_mean, bg_cov_inv)
        results["bg"] = chi2_qq_diagnostics(bg_D2, feature_dim)
    else:
        results["bg"] = {"n_samples": 0, "qq_correlation": None}

    # 2. Per-dimension normality
    if fg_features.shape[0] > 0:
        results["fg_per_dim"] = per_dimension_normality(fg_features)
    if bg_features.shape[0] > 0 and not fg_only:
        results["bg_per_dim"] = per_dimension_normality(bg_features)

    # 3. Power transform effectiveness
    if raw_fg_features is not None and pre_l2_fg_features is not None:
        results["power_transform"] = power_transform_effectiveness(
            raw_fg_features, pre_l2_fg_features
        )

    return results


def summarize_diagnostics(all_results: list) -> Dict:
    """
    Aggregate diagnostic results across multiple episodes.

    Args:
        all_results: list of dicts from full_diagnostics() calls

    Returns:
        dict with mean and std of each metric across episodes
    """
    summary = {}

    # Collect all metrics across episodes
    metrics = {
        "fg.qq_correlation": [],
        "fg.mean_relative_deviation": [],
        "fg_per_dim.mean_abs_skewness": [],
        "fg_per_dim.kurtosis_deviation_from_3": [],
        "bg.qq_correlation": [],
        "bg.mean_relative_deviation": [],
        "bg_per_dim.mean_abs_skewness": [],
        "bg_per_dim.kurtosis_deviation_from_3": [],
    }

    # Optionally add power transform metrics
    if all_results and "power_transform" in all_results[0]:
        metrics["power_transform.skewness_reduction_pct"] = []

    for r in all_results:
        for key in metrics:
            parts = key.split(".")
            val = r
            try:
                for p in parts:
                    val = val[p]
                if val is not None:
                    metrics[key].append(val)
            except (KeyError, TypeError):
                pass

    for key, vals in metrics.items():
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n_episodes": len(vals),
            }
        else:
            summary[key] = {"mean": None, "std": None, "n_episodes": 0}

    return summary


def print_summary(summary: Dict) -> None:
    """Pretty-print the diagnostics summary."""
    header = "=" * 60
    print(f"\n{header}")
    print("  Gaussian Assumption Diagnostics Summary")
    print(f"{header}")

    sections = [
        ("FG Mahalanobis chi^2 Q-Q", ["fg.qq_correlation", "fg.mean_relative_deviation"]),
        ("BG Mahalanobis chi^2 Q-Q", ["bg.qq_correlation", "bg.mean_relative_deviation"]),
        ("FG Per-Dimension Normality", ["fg_per_dim.mean_abs_skewness", "fg_per_dim.kurtosis_deviation_from_3"]),
        ("BG Per-Dimension Normality", ["bg_per_dim.mean_abs_skewness", "bg_per_dim.kurtosis_deviation_from_3"]),
    ]

    for title, keys in sections:
        print(f"\n  [{title}]")
        for key in keys:
            if key in summary and summary[key]["mean"] is not None:
                m = summary[key]["mean"]
                s = summary[key]["std"]
                n = summary[key]["n_episodes"]
                print(f"    {key}: {m:.4f} +/- {s:.4f} (n={n})")
            else:
                print(f"    {key}: N/A")

    if "power_transform.skewness_reduction_pct" in summary:
        pt = summary["power_transform.skewness_reduction_pct"]
        if pt["mean"] is not None:
            print(f"\n  [Power Transform Effectiveness]")
            print(f"    skewness reduction: {pt['mean']:.1f}% +/- {pt['std']:.1f}% (n={pt['n_episodes']})")

    print(f"\n{header}")

    print("\n  Interpretation:")
    print("    - qq_correlation > 0.95: Strong agreement with Gaussian assumption")
    print("    - qq_correlation 0.85-0.95: Moderate agreement")
    print("    - mean_abs_skewness < 0.5: Marginally symmetric")
    print("    - kurtosis_deviation < 1.0: Near-mesokurtic")
    print(f"{header}\n")
