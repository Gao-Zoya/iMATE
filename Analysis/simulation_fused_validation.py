# -*- coding: utf-8 -*-
"""
Two-layer single-sample perturbation construct validation for iMATE.

Purpose
-------
One execution performs two complementary oracle-input validation layers:

1. CONTROLLED_PH_ACTIVE: an SPD positive-control network whose selected
   hub edges are deliberately PH-active;
2. EMPIRICAL_SPD: a heterogeneous challenge network constrained by a real
   abundance matrix and a shrinkage correlation background.

The real data are preprocessed and used only to estimate:
    - eligible reference samples/features after missingness filtering;
    - median imputation and winsorized log10 abundances;
    - log10-scale feature means and standard deviations;
    - a Ledoit-Wolf shrinkage covariance matrix;
    - the corresponding positive-definite correlation background.

Each simulated sample contains two inputs:
    z_i : a p-dimensional abundance-score vector;
    W_i : a p x p positive-definite correlation matrix.

Both layers use positive raw abundance profiles.  The diagonal of W_i is set
to zero only when it is passed to the ORIGINAL PH implementation.  The
abundance-to-LIONESS step is deliberately bypassed. Therefore the permutation
is a downstream label permutation of fixed oracle lifecycle features, not a
full-process LIONESS permutation. This script validates PH representation and
downstream inference conditional on single-sample networks; it must not be
reported as validation of network reconstruction.

Truth hierarchy
---------------
The primary truths are defined independently of PH:
    abundance target          : directly shifted abundance nodes;
    topology direct target    : directly selected topology nodes;
    topology structural truth : endpoints of deliberately targeted edges.

PH-effective truth is derived from a matched baseline-versus-perturbed
counterfactual and is retained only as a secondary representation audit.
Design nodes and signs are redrawn for every Monte Carlo repeat, while all
scenarios within a repeat share the same design and random-number streams.

Required project files
----------------------
Place this script beside:
    persistence.py
    network_utils.py

Required empirical input
------------------------
Set CONFIG["empirical_csv"]. Rows are samples and numeric columns are
metabolites. Set sample-id, group, reference-group and numeric metadata columns
explicitly. Choose CONFIG["run_profile"] = "PILOT" before the first local run;
use "FORMAL" only after the pilot audit is acceptable.
"""

from __future__ import annotations

# Parallelism is across independent simulation jobs.  Keep each numerical
# worker single-threaded so that four processes do not each spawn BLAS threads.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import inspect
import io
import json
import math
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score

from persistence import (
    analyze_all_samples_persistence,
    precompute_topn_networks,
    save_all_metabolite_lifecycles,
)


# =============================================================================
# User configuration
# =============================================================================

CONFIG = {
    # "PILOT": 3 repeats/layer; "FORMAL": manuscript-scale Monte Carlo.
    "run_profile": "FORMAL",
    "validation_layers": ["CONTROLLED_PH_ACTIVE", "EMPIRICAL_SPD"],

    # Real-data constraint file
    "empirical_csv": r"./Data/CRCdata/CRC_dat.csv",
    "sample_id_column": None,
    "group_column": None,
    "reference_group": None,
    "metadata_columns": [],
    "input_scale": "raw_positive",  # "raw_positive" or "log10"
    "minimum_observed_fraction": 0.80,
    "minimum_sample_observed_fraction": 0.80,
    "winsor_quantiles": [0.01, 0.99],

    # Output
    "output_dir": "./results/iMATE_oracle_balanced_results",

    # Simulated dataset
    "n_h": 50,
    "n_c": 50,
    "p": 100,
    # Repeat-specific intervention design
    "design_seed": 2027,
    "sample_seed_base": 10000,
    "n_abundance_nodes": 20,
    "n_topology_nodes": 20,
    "n_overlap_nodes": 10,
    # Fractions refer to topology target nodes, not all network edges.
    "topology_node_fractions": [0.25, 0.50,0.75,1.00],

    # Abundance mechanism in empirical log10-SD units
    "abundance_effect_sd": 0.50,
    "controlled_abundance_effect_sd": 0.80,
    "abundance_prevalence": 0.80,
    "individual_effect_low": 0.60,
    "individual_effect_high": 1.00,

    # Positive-definite network mechanism
    # R1 = corr(R0 + gamma * u*u^T), which is positive definite because
    # gamma*u*u^T is positive semidefinite.
    "topology_gamma": 0.12,
    "topology_prevalence": 0.80,
    "network_noise_weight": 0.05,
    "network_noise_rank": 8,
    "controlled_network_noise_weight": 0.015,
    "controlled_edge_drop": 0.35,
    "spd_eigen_floor": 1e-6,
    "edge_truth_tolerance": 1e-8,
    "ph_truth_tolerance": 1e-6,

    # Original PH
    "top_n_percent": 1.0,
    "strategies": ["younger_survives"],
    "ph_verbose": False,

    # Downstream label permutation on fixed oracle lifecycle features.
    "run_downstream_permutation": True,
    "n_permutations": 999,
    "fdr_alpha": 0.05,
    "sample_level_alpha": 0.05,

    # Parallel execution and storage
    "n_jobs": 12,
    "save_first_repeat_inputs": False,
    "save_lifecycle_per_run": False,
    "save_first_repeat_counterfactual_nodes": True,
}

RUN_PROFILES = {
    "PILOT": {
        "n_permutations": 199,
        "repeats": {
            "CONTROLLED_PH_ACTIVE": 3,
            "EMPIRICAL_SPD": 3,
        },
        "null_repeats": {
            "CONTROLLED_PH_ACTIVE": 5,
            "EMPIRICAL_SPD": 5,
        },
    },
    "FORMAL": {
        "n_permutations": 999,
        "repeats": {
            "CONTROLLED_PH_ACTIVE": 100,
            "EMPIRICAL_SPD": 100,
        },
        "null_repeats": {
            "CONTROLLED_PH_ACTIVE": 100,
            "EMPIRICAL_SPD": 100,
        },
    },
}

METRICS = ("abundance", "birth", "death", "persistence")
PRIMARY_TOPOLOGY_METRICS = ("birth", "death")
PRIMARY_COMBINED_METRICS = ("abundance", "birth", "death")

METRIC_ALIASES = {
    "abundance": ("zscore", "z_score", "sample_zscore", "abundance"),
    "birth": ("birth_edge_weight", "birth", "birth_weight"),
    "death": ("death_edge_weight", "death", "death_weight"),
    "persistence": ("persistence", "lifetime", "lifespan", "persistence_value"),
}


@dataclass(frozen=True)
class Constraints:
    feature_names: Tuple[str, ...]
    mu_log10: np.ndarray
    sd_log10: np.ndarray
    covariance_log10: np.ndarray
    correlation: np.ndarray
    n_input_samples: int
    n_numeric_features: int
    n_reference_samples: int
    n_reference_samples_after_qc: int
    n_eligible_features: int
    source_file: str


@dataclass(frozen=True)
class Design:
    abundance_nodes: Tuple[int, ...]
    topology_nodes: Tuple[int, ...]
    overlap_nodes: Tuple[int, ...]
    abundance_signs: Tuple[int, ...]
    topology_signs: Tuple[int, ...]


@dataclass(frozen=True)
class Condition:
    scenario: str
    topology_fraction: float = 0.0

    @property
    def condition_id(self) -> str:
        if self.scenario in {"NO_PERTURBATION", "ABUNDANCE_ONLY"}:
            return self.scenario
        return (
            f"{self.scenario}_NODE"
            f"{int(round(100 * self.topology_fraction)):03d}"
        )


# =============================================================================
# Basic utilities
# =============================================================================

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: object, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    values = p[valid]
    if values.size == 0:
        return q
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * values.size / np.arange(1, values.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    q[valid] = restored
    return q


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else np.nan


def nearest_spd(matrix: np.ndarray, floor: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, floor)
    out = (vectors * values) @ vectors.T
    return (out + out.T) / 2.0


def covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    sd = np.sqrt(np.maximum(np.diag(covariance), 1e-15))
    corr = covariance / np.outer(sd, sd)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    return corr


def min_eigenvalue(matrix: np.ndarray) -> float:
    return float(np.linalg.eigvalsh((matrix + matrix.T) / 2.0).min())


def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    mapping = {str(c).lower(): str(c) for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]
    raise KeyError(
        f"None of {tuple(candidates)} found. Columns={list(df.columns)}"
    )


def standardize_lifecycle(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {
        find_column(
            df,
            ("node_name", "metabolite", "metabolite_name", "node", "feature"),
        ): "node_name",
        find_column(
            df,
            ("sample_name", "sample", "sample_id", "sampleid"),
        ): "sample_name",
        find_column(df, ("label", "group", "condition", "class")): "label",
    }
    for metric, aliases in METRIC_ALIASES.items():
        rename[find_column(df, aliases)] = metric
    out = df.rename(columns=rename)
    keep = ["sample_name", "label", "node_name", *METRICS]
    out = out.loc[:, list(dict.fromkeys(keep))].copy()
    for metric in METRICS:
        out[metric] = pd.to_numeric(out[metric], errors="coerce")
    return out


def find_lifecycle_file(output_dir: str | Path) -> Path:
    candidates = sorted(
        p for p in Path(output_dir).glob("*.csv")
        if "lifecycle" in p.name.lower()
        and "younger_survives" in p.name.lower()
    )
    if not candidates:
        candidates = sorted(
            p for p in Path(output_dir).glob("*.csv")
            if "lifecycle" in p.name.lower()
        )
    if not candidates:
        raise FileNotFoundError(f"No lifecycle CSV in {output_dir}")
    return candidates[-1]


# =============================================================================
# Empirical constraints
# =============================================================================

def load_empirical_constraints() -> Constraints:
    path = Path(CONFIG["empirical_csv"])
    if not path.exists():
        raise FileNotFoundError(
            f"Empirical constraint file not found: {path.resolve()}"
        )
    df = pd.read_csv(path)

    if CONFIG["group_column"] is not None:
        group_col = str(CONFIG["group_column"])
        if group_col not in df.columns:
            raise KeyError(f"group_column not found: {group_col}")
        if CONFIG["reference_group"] is None:
            raise ValueError(
                "reference_group is required when group_column is set."
            )
        reference_mask = (
            df[group_col].astype(str) == str(CONFIG["reference_group"])
        ).to_numpy()
        if reference_mask.sum() < 10:
            raise ValueError("Fewer than 10 empirical reference samples.")
    else:
        reference_mask = np.ones(len(df), dtype=bool)

    excluded = {
        x for x in (
            CONFIG["sample_id_column"],
            CONFIG["group_column"],
        )
        if x is not None
    }
    excluded.update(str(x) for x in CONFIG.get("metadata_columns", []))
    numeric = pd.DataFrame(index=df.index)
    for column in df.columns:
        if column in excluded:
            continue
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().any():
            numeric[str(column)] = converted
    if numeric.columns.duplicated().any():
        duplicate = numeric.columns[numeric.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate metabolite column names: {duplicate[:5]}")
    if numeric.shape[1] < int(CONFIG["p"]):
        raise ValueError(
            f"Only {numeric.shape[1]} numeric non-metadata columns; "
            f"p={CONFIG['p']}."
        )

    reference = numeric.loc[reference_mask].copy()
    if CONFIG["input_scale"] == "raw_positive":
        reference = reference.where(reference > 0)
        log_data = np.log10(reference)
    elif CONFIG["input_scale"] == "log10":
        log_data = reference
    else:
        raise ValueError("input_scale must be raw_positive or log10.")

    # Sample QC is performed before feature QC and imputation.  Samples with
    # excessive nondetection must not influence empirical constraints.
    sample_observed = log_data.notna().mean(axis=1)
    log_data = log_data.loc[
        sample_observed >= float(CONFIG["minimum_sample_observed_fraction"])
    ].copy()
    if log_data.shape[0] < 10:
        raise ValueError(
            "Fewer than 10 reference samples remain after sample-level QC."
        )

    observed = log_data.notna().mean(axis=0)
    valid = observed[observed >= float(
        CONFIG["minimum_observed_fraction"]
    )].index
    log_data = log_data.loc[:, valid]
    if log_data.shape[1] < int(CONFIG["p"]):
        raise ValueError(
            f"Only {log_data.shape[1]} eligible features; p={CONFIG['p']}."
        )

    medians = log_data.median(axis=0)
    log_data = log_data.fillna(medians)
    q_low, q_high = [float(x) for x in CONFIG["winsor_quantiles"]]
    lower = log_data.quantile(q_low)
    upper = log_data.quantile(q_high)
    log_data = log_data.clip(lower=lower, upper=upper, axis=1)

    mad = (log_data - log_data.median()).abs().median()
    ranking = pd.DataFrame({
        "feature": log_data.columns,
        "observed": observed.reindex(log_data.columns).to_numpy(),
        "mad": mad.to_numpy(),
    }).sort_values(
        ["observed", "mad", "feature"],
        ascending=[False, False, True],
    )
    selected = ranking.head(int(CONFIG["p"]))["feature"].tolist()
    X = log_data[selected].to_numpy(dtype=float)

    mu = X.mean(axis=0)
    empirical_sd = X.std(axis=0, ddof=1)
    if np.any(~np.isfinite(empirical_sd)) or np.any(empirical_sd <= 0):
        raise ValueError("Selected empirical features contain zero variance.")

    covariance = LedoitWolf(assume_centered=False).fit(X).covariance_
    covariance = nearest_spd(
        covariance,
        float(CONFIG["spd_eigen_floor"]),
    )
    correlation = covariance_to_correlation(covariance)
    if min_eigenvalue(covariance) <= 0 or min_eigenvalue(correlation) <= 0:
        raise RuntimeError("Empirical covariance/correlation is not SPD.")

    return Constraints(
        feature_names=tuple(selected),
        mu_log10=mu,
        sd_log10=np.sqrt(np.diag(covariance)),
        covariance_log10=covariance,
        correlation=correlation,
        n_input_samples=int(len(df)),
        n_numeric_features=int(numeric.shape[1]),
        n_reference_samples=int(reference_mask.sum()),
        n_reference_samples_after_qc=int(log_data.shape[0]),
        n_eligible_features=int(len(valid)),
        source_file=str(path.resolve()),
    )


def save_constraint_audit(
    constraints: Constraints,
    output_dir: str | Path,
) -> None:
    out = ensure_dir(output_dir)
    pd.DataFrame({
        "node_index": np.arange(len(constraints.feature_names)),
        "node_name": constraints.feature_names,
        "empirical_log10_mean": constraints.mu_log10,
        "empirical_log10_sd": constraints.sd_log10,
    }).to_csv(out / "empirical_feature_constraints.csv", index=False)
    np.save(out / "empirical_covariance_log10.npy", constraints.covariance_log10)
    np.save(out / "empirical_correlation.npy", constraints.correlation)
    save_json({
        "source_file": constraints.source_file,
        "constraint_population": (
            f"{CONFIG['group_column']}={CONFIG['reference_group']}"
            if CONFIG["group_column"] is not None
            else "ALL_INPUT_SAMPLES"
        ),
        "n_input_samples": constraints.n_input_samples,
        "n_numeric_nonmetadata_features": constraints.n_numeric_features,
        "n_reference_samples": constraints.n_reference_samples,
        "n_reference_samples_after_qc": (
            constraints.n_reference_samples_after_qc
        ),
        "n_eligible_features_after_qc": constraints.n_eligible_features,
        "p": len(constraints.feature_names),
        "covariance_min_eigenvalue": min_eigenvalue(
            constraints.covariance_log10
        ),
        "correlation_min_eigenvalue": min_eigenvalue(
            constraints.correlation
        ),
    }, out / "empirical_constraint_audit.json")


# =============================================================================
# Fixed intervention design
# =============================================================================

def build_design(p: int, repeat: int) -> Design:
    n_a = int(CONFIG["n_abundance_nodes"])
    n_t = int(CONFIG["n_topology_nodes"])
    n_o = int(CONFIG["n_overlap_nodes"])
    if not (0 <= n_o <= min(n_a, n_t)):
        raise ValueError("Invalid overlap size.")
    if n_a + n_t - n_o > p:
        raise ValueError("p is too small for the requested truth sets.")

    rng = np.random.default_rng(
        int(CONFIG["design_seed"]) + int(repeat) * 104729
    )
    nodes = np.arange(p)
    overlap = sorted(rng.choice(nodes, n_o, replace=False).tolist())
    remaining = np.asarray([x for x in nodes if x not in overlap])
    a_only = sorted(
        rng.choice(remaining, n_a - n_o, replace=False).tolist()
    )
    remaining = np.asarray([x for x in remaining if x not in a_only])
    t_only = sorted(
        rng.choice(remaining, n_t - n_o, replace=False).tolist()
    )
    abundance_nodes = tuple(sorted(overlap + a_only))
    # Preserve a repeat-specific random activation order. Taking a sorted
    # prefix would systematically favor early empirical feature columns at
    # the 25% and 50% perturbation levels.
    topology_order = np.asarray(overlap + t_only, dtype=int)
    rng.shuffle(topology_order)
    topology_nodes = tuple(int(x) for x in topology_order)

    abundance_signs = np.ones(n_a, dtype=int)
    abundance_signs[: n_a // 2] = -1
    rng.shuffle(abundance_signs)
    start_sign = -1 if rng.random() < 0.5 else 1
    topology_signs = np.asarray(
        [start_sign * (-1) ** i for i in range(n_t)],
        dtype=int,
    )

    return Design(
        abundance_nodes=abundance_nodes,
        topology_nodes=topology_nodes,
        overlap_nodes=tuple(overlap),
        abundance_signs=tuple(int(x) for x in abundance_signs),
        topology_signs=tuple(int(x) for x in topology_signs),
    )


def conditions() -> List[Condition]:
    out = [
        Condition("NO_PERTURBATION"),
        Condition("ABUNDANCE_ONLY"),
    ]
    for fraction in CONFIG["topology_node_fractions"]:
        out.append(Condition("TOPOLOGY_ONLY", float(fraction)))
        out.append(Condition("MIXED", float(fraction)))
    return out


def active_topology_nodes(
    design: Design,
    fraction: float,
) -> Tuple[int, ...]:
    if fraction <= 0:
        return tuple()
    k = max(1, int(math.ceil(len(design.topology_nodes) * fraction)))
    return tuple(design.topology_nodes[:k])


def direct_topology_edges(
    validation_layer: str,
    design: Design,
    fraction: float,
    p: int,
) -> Set[Tuple[int, int]]:
    """Edges deliberately targeted before any SPD/correlation side effects."""
    active = tuple(active_topology_nodes(design, fraction))
    if validation_layer == "CONTROLLED_PH_ACTIVE":
        hub = controlled_hub(design, p)
        return {tuple(sorted((hub, node))) for node in active}
    if validation_layer == "EMPIRICAL_SPD":
        return {
            (active[i], active[j])
            for i in range(len(active))
            for j in range(i + 1, len(active))
        }
    raise ValueError(f"Unknown validation layer: {validation_layer}")


def structural_topology_nodes(
    validation_layer: str,
    design: Design,
    fraction: float,
    p: int,
) -> Set[int]:
    """Endpoints of deliberately targeted topology edges."""
    edges = direct_topology_edges(validation_layer, design, fraction, p)
    return {node for edge in edges for node in edge}


def topology_vector(
    p: int,
    design: Design,
    fraction: float,
) -> np.ndarray:
    active = active_topology_nodes(design, fraction)
    sign_map = dict(zip(design.topology_nodes, design.topology_signs))
    u = np.zeros(p, dtype=float)
    for node in active:
        u[node] = sign_map[node]
    return u


def topology_template(
    base_correlation: np.ndarray,
    design: Design,
    fraction: float,
    intensity: float = 1.0,
) -> np.ndarray:
    u = topology_vector(base_correlation.shape[0], design, fraction)
    gamma = float(CONFIG["topology_gamma"]) * float(intensity)
    covariance_like = base_correlation + gamma * np.outer(u, u)
    covariance_like = nearest_spd(
        covariance_like,
        float(CONFIG["spd_eigen_floor"]),
    )
    return covariance_to_correlation(covariance_like)


def controlled_hub(design: Design, p: int) -> int:
    """Choose a hub outside the declared topology set when possible."""
    candidates = [j for j in range(p) if j not in set(design.topology_nodes)]
    return candidates[0] if candidates else 0


def controlled_base_correlation(design: Design, p: int) -> np.ndarray:
    """
    Construct an SPD correlation matrix with a unique PH-active star backbone.

    This is the rigorous counterpart of the 0728 positive-control network:
    topology nodes occupy the strongest hub edges, but the returned matrix is
    a valid positive-definite correlation matrix.
    """
    rng = np.random.default_rng(int(CONFIG["design_seed"]) + 31)
    off = rng.uniform(0.01, 0.05, size=(p, p))
    off = np.triu(off, 1)
    off = off + off.T
    hub = controlled_hub(design, p)
    non_hub = [j for j in range(p) if j != hub]
    for rank, node in enumerate(non_hub):
        weight = 0.22 + 0.10 * (rank + 1) / len(non_hub)
        off[hub, node] = off[node, hub] = weight
    for rank, node in enumerate(sorted(design.topology_nodes)):
        weight = 0.72 - 0.004 * rank
        off[hub, node] = off[node, hub] = weight

    # I + sA is SPD whenever s*||A||_2 < 1.  A common scale preserves every
    # off-diagonal ordering used by the descending filtration.
    radius = float(np.max(np.abs(np.linalg.eigvalsh(off))))
    scale = min(1.0, 0.90 / max(radius, 1e-12))
    correlation = np.eye(p) + scale * off
    if min_eigenvalue(correlation) <= 0:
        raise RuntimeError("Controlled baseline correlation is not SPD.")
    return correlation


def controlled_topology_template(
    base_correlation: np.ndarray,
    design: Design,
    fraction: float,
    intensity: float = 1.0,
) -> np.ndarray:
    """Delay selected star-edge merges while retaining an SPD correlation."""
    out = np.asarray(base_correlation, dtype=float).copy()
    hub = controlled_hub(design, out.shape[0])
    active = active_topology_nodes(design, fraction)
    drop = float(CONFIG["controlled_edge_drop"]) * float(intensity)
    for node in active:
        out[hub, node] = max(1e-6, out[hub, node] - drop)
        out[node, hub] = out[hub, node]
    out = nearest_spd(out, float(CONFIG["spd_eigen_floor"]))
    return covariance_to_correlation(out)


def base_network_for_layer(
    validation_layer: str,
    constraints: Constraints,
    design: Design,
) -> np.ndarray:
    if validation_layer == "EMPIRICAL_SPD":
        return constraints.correlation
    if validation_layer == "CONTROLLED_PH_ACTIVE":
        return controlled_base_correlation(
            design, len(constraints.feature_names)
        )
    raise ValueError(f"Unknown validation layer: {validation_layer}")


def perturbed_network_for_layer(
    validation_layer: str,
    base_correlation: np.ndarray,
    design: Design,
    fraction: float,
    intensity: float,
) -> np.ndarray:
    if validation_layer == "EMPIRICAL_SPD":
        return topology_template(
            base_correlation, design, fraction, intensity
        )
    if validation_layer == "CONTROLLED_PH_ACTIVE":
        return controlled_topology_template(
            base_correlation, design, fraction, intensity
        )
    raise ValueError(f"Unknown validation layer: {validation_layer}")


def random_correlation(
    p: int,
    rng: np.random.Generator,
) -> np.ndarray:
    rank = max(2, min(int(CONFIG["network_noise_rank"]), p))
    loadings = rng.normal(size=(p, rank))
    covariance = loadings @ loadings.T / rank + np.eye(p)
    return covariance_to_correlation(covariance)


def noisy_subject_network(
    template: np.ndarray,
    noise_correlation: np.ndarray,
    noise_weight: Optional[float] = None,
) -> np.ndarray:
    weight = (
        float(CONFIG["network_noise_weight"])
        if noise_weight is None else float(noise_weight)
    )
    out = (1.0 - weight) * template + weight * noise_correlation
    out = (out + out.T) / 2.0
    np.fill_diagonal(out, 1.0)
    if min_eigenvalue(out) <= 0:
        raise RuntimeError("Subject network lost positive definiteness.")
    return out


def save_repeat_designs(
    constraints: Constraints,
    repeat_counts: Mapping[str, int],
    output_dir: str | Path,
) -> None:
    out = ensure_dir(output_dir)
    node_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    p = len(constraints.feature_names)
    n_repeats = max(int(x) for x in repeat_counts.values())
    for repeat in range(n_repeats):
        design = build_design(p, repeat)
        abundance = set(design.abundance_nodes)
        topology = set(design.topology_nodes)
        a_sign = dict(zip(design.abundance_nodes, design.abundance_signs))
        t_sign = dict(zip(design.topology_nodes, design.topology_signs))
        for idx, name in enumerate(constraints.feature_names):
            node_rows.append({
                "repeat": repeat,
                "node_index": idx,
                "node_name": name,
                "truth_abundance_design": idx in abundance,
                "truth_topology_direct_design": idx in topology,
                "truth_overlap_design": idx in abundance & topology,
                "abundance_sign": a_sign.get(idx, 0),
                "topology_sign": t_sign.get(idx, 0),
            })

        for validation_layer in CONFIG["validation_layers"]:
            layer = str(validation_layer)
            if repeat >= int(repeat_counts[layer]):
                continue
            base = base_network_for_layer(layer, constraints, design)
            for fraction in CONFIG["topology_node_fractions"]:
                fraction = float(fraction)
                perturbed = perturbed_network_for_layer(
                    layer, base, design, fraction, 1.0
                )
                delta = np.abs(perturbed - base)
                direct = direct_topology_edges(
                    layer, design, fraction, p
                )
                upper_i, upper_j = np.triu_indices(p, 1)
                changed = {
                    (int(i), int(j))
                    for i, j, value in zip(
                        upper_i, upper_j, delta[upper_i, upper_j]
                    )
                    if value > float(CONFIG["edge_truth_tolerance"])
                }
                induced = changed - direct
                changed_nodes = {x for edge in changed for x in edge}
                structural = structural_topology_nodes(
                    layer, design, fraction, p
                )
                edge_rows.append({
                    "repeat": repeat,
                    "validation_layer": layer,
                    "topology_node_fraction": fraction,
                    "n_direct_target_nodes": len(
                        active_topology_nodes(design, fraction)
                    ),
                    "n_active_overlap_nodes": len(
                        set(active_topology_nodes(design, fraction))
                        & set(design.abundance_nodes)
                    ),
                    "n_structural_truth_nodes": len(structural),
                    "n_direct_target_edges": len(direct),
                    "n_changed_edges_total": len(changed),
                    "n_induced_changed_edges": len(induced),
                    "n_changed_edge_endpoints_total": len(changed_nodes),
                    "max_abs_delta_direct_edges": (
                        max(delta[i, j] for i, j in direct)
                        if direct else np.nan
                    ),
                    "max_abs_delta_induced_edges": (
                        max(delta[i, j] for i, j in induced)
                        if induced else 0.0
                    ),
                })

    pd.DataFrame(node_rows).to_csv(
        out / "design_node_truth_all_repeats.csv", index=False
    )
    pd.DataFrame(edge_rows).to_csv(
        out / "design_edge_change_summary_all_repeats.csv", index=False
    )


# =============================================================================
# Data and oracle-network simulation
# =============================================================================

def stable_text_code(text_value: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(text_value))


def simulation_seed(
    repeat: int,
    stream: int,
    validation_layer: str,
) -> int:
    return (
        int(CONFIG["sample_seed_base"])
        + repeat * 1009
        + stream * 1000003
        + stable_text_code(validation_layer) * 8191
    )


def simulate_run_inputs(
    constraints: Constraints,
    design: Design,
    validation_layer: str,
    condition: Condition,
    repeat: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    List[str],
    pd.DataFrame,
    Dict[str, float],
]:
    n_h = int(CONFIG["n_h"])
    n_c = int(CONFIG["n_c"])
    n = n_h + n_c
    p = len(constraints.feature_names)
    labels = np.asarray(["H"] * n_h + ["C"] * n_c)
    sample_names = [
        *(f"H_R{repeat:03d}_{i + 1:03d}" for i in range(n_h)),
        *(f"C_R{repeat:03d}_{i + 1:03d}" for i in range(n_c)),
    ]

    rng_x = np.random.default_rng(
        simulation_seed(repeat, 1, validation_layer)
    )
    rng_network = np.random.default_rng(
        simulation_seed(repeat, 2, validation_layer)
    )
    rng_effect = np.random.default_rng(
        simulation_seed(repeat, 3, validation_layer)
    )

    log_x = rng_x.multivariate_normal(
        mean=constraints.mu_log10,
        cov=constraints.covariance_log10,
        size=n,
        check_valid="raise",
    )
    abundance_affected = rng_effect.random(n_c) < float(
        CONFIG["abundance_prevalence"]
    )
    topology_affected = rng_effect.random(n_c) < float(
        CONFIG["topology_prevalence"]
    )
    abundance_intensity = rng_effect.uniform(
        float(CONFIG["individual_effect_low"]),
        float(CONFIG["individual_effect_high"]),
        size=n_c,
    )
    topology_intensity = rng_effect.uniform(
        float(CONFIG["individual_effect_low"]),
        float(CONFIG["individual_effect_high"]),
        size=n_c,
    )
    if validation_layer == "CONTROLLED_PH_ACTIVE":
        # Positive-control layer: every case receives the declared intervention
        # at its nominal magnitude. Heterogeneous prevalence is assessed only
        # in the empirical-SPD challenge layer.
        abundance_affected[:] = True
        topology_affected[:] = True
        abundance_intensity[:] = 1.0
        topology_intensity[:] = 1.0

    use_abundance = condition.scenario in {"ABUNDANCE_ONLY", "MIXED"}
    use_topology = condition.scenario in {"TOPOLOGY_ONLY", "MIXED"}
    a_sign = dict(zip(design.abundance_nodes, design.abundance_signs))
    for local_idx in range(n_c):
        if use_abundance and abundance_affected[local_idx]:
            row = n_h + local_idx
            for node in design.abundance_nodes:
                log_x[row, node] += (
                    a_sign[node]
                    * float(
                        CONFIG["controlled_abundance_effect_sd"]
                        if validation_layer == "CONTROLLED_PH_ACTIVE"
                        else CONFIG["abundance_effect_sd"]
                    )
                    * constraints.sd_log10[node]
                    * abundance_intensity[local_idx]
                )

    zscore = (
        log_x - constraints.mu_log10.reshape(1, -1)
    ) / constraints.sd_log10.reshape(1, -1)
    raw_x = np.power(10.0, log_x)
    if not np.isfinite(raw_x).all() or np.any(raw_x <= 0):
        raise RuntimeError("Simulated raw abundance is not finite and positive.")

    networks = np.zeros((n, p, p), dtype=float)
    truth_rows: List[Dict[str, object]] = []
    active_nodes = set(
        active_topology_nodes(design, condition.topology_fraction)
    )
    structural_nodes = structural_topology_nodes(
        validation_layer,
        design,
        condition.topology_fraction,
        p,
    )
    base_correlation = base_network_for_layer(
        validation_layer, constraints, design
    )
    noise_weight = (
        float(CONFIG["controlled_network_noise_weight"])
        if validation_layer == "CONTROLLED_PH_ACTIVE"
        else float(CONFIG["network_noise_weight"])
    )
    for sample_idx in range(n):
        noise_corr = random_correlation(p, rng_network)
        template = base_correlation
        is_case = sample_idx >= n_h
        local_idx = sample_idx - n_h if is_case else -1
        topo_on = bool(
            is_case
            and use_topology
            and topology_affected[local_idx]
        )
        if topo_on:
            template = perturbed_network_for_layer(
                validation_layer,
                base_correlation,
                design,
                condition.topology_fraction,
                topology_intensity[local_idx],
            )
        networks[sample_idx] = noisy_subject_network(
            template, noise_corr, noise_weight=noise_weight
        )

        abundance_on = bool(
            is_case
            and use_abundance
            and abundance_affected[local_idx]
        )
        for node_idx, node_name in enumerate(constraints.feature_names):
            truth_rows.append({
                "sample_name": sample_names[sample_idx],
                "label": labels[sample_idx],
                "validation_layer": validation_layer,
                "node_name": node_name,
                "node_index": node_idx,
                "truth_abundance_sample": bool(
                    abundance_on and node_idx in set(design.abundance_nodes)
                ),
                "truth_topology_direct_sample": bool(
                    topo_on and node_idx in active_nodes
                ),
                "truth_topology_structural_sample": bool(
                    topo_on and node_idx in structural_nodes
                ),
                "truth_combined_direct_sample": bool(
                    (abundance_on and node_idx in set(design.abundance_nodes))
                    or (topo_on and node_idx in active_nodes)
                ),
                "truth_combined_structural_sample": bool(
                    (abundance_on and node_idx in set(design.abundance_nodes))
                    or (topo_on and node_idx in structural_nodes)
                ),
                "abundance_affected_sample": abundance_on,
                "topology_affected_sample": topo_on,
                "abundance_intensity": (
                    float(abundance_intensity[local_idx])
                    if abundance_on else 0.0
                ),
                "topology_intensity": (
                    float(topology_intensity[local_idx])
                    if topo_on else 0.0
                ),
            })

    min_network_eigen = min(
        min_eigenvalue(networks[i]) for i in range(n)
    )
    log_group_diff = (
        log_x[n_h:].mean(axis=0) - log_x[:n_h].mean(axis=0)
    )
    abundance_mask = np.zeros(p, dtype=bool)
    abundance_mask[list(design.abundance_nodes)] = True
    mean_network_diff = (
        networks[n_h:].mean(axis=0) - networks[:n_h].mean(axis=0)
    )
    topology_mask = np.zeros((p, p), dtype=bool)
    for i, j in direct_topology_edges(
        validation_layer, design, condition.topology_fraction, p
    ):
        topology_mask[i, j] = True
        topology_mask[j, i] = True
    off_diagonal = ~np.eye(p, dtype=bool)
    background_edge_mask = off_diagonal & ~topology_mask
    audit = {
        "validation_layer": validation_layer,
        "raw_min": float(raw_x.min()),
        "raw_max": float(raw_x.max()),
        "log_abs_difference_abundance_nodes": float(
            np.abs(log_group_diff[abundance_mask]).mean()
        ),
        "log_abs_difference_background_nodes": float(
            np.abs(log_group_diff[~abundance_mask]).mean()
        ),
        "network_abs_difference_target_edges": (
            float(np.abs(mean_network_diff[topology_mask]).mean())
            if topology_mask.any() else np.nan
        ),
        "network_abs_difference_background_edges": float(
            np.abs(mean_network_diff[background_edge_mask]).mean()
        ),
        "min_subject_network_eigenvalue": min_network_eigen,
        "n_abundance_affected_cases": int(
            abundance_affected.sum() if use_abundance else 0
        ),
        "n_topology_affected_cases": int(
            topology_affected.sum() if use_topology else 0
        ),
        "n_topology_direct_truth_nodes": int(
            len(active_nodes) if use_topology else 0
        ),
        "n_topology_structural_truth_nodes": int(
            len(structural_nodes) if use_topology else 0
        ),
        "n_active_overlap_truth_nodes": int(
            len(active_nodes & set(design.abundance_nodes))
            if use_topology and use_abundance else 0
        ),
    }
    return (
        pd.DataFrame(raw_x, index=sample_names, columns=constraints.feature_names),
        pd.DataFrame(log_x, index=sample_names, columns=constraints.feature_names),
        zscore,
        networks,
        sample_names,
        pd.DataFrame(truth_rows),
        audit,
    )


# =============================================================================
# Original PH bridge
# =============================================================================

def run_original_ph(
    networks_spd: np.ndarray,
    zscore: np.ndarray,
    sample_names: Sequence[str],
    labels: Sequence[str],
    node_names: Sequence[str],
    output_dir: str | Path,
) -> pd.DataFrame:
    output_dir = ensure_dir(output_dir)
    network_dict = {}
    for idx in range(networks_spd.shape[0]):
        matrix = networks_spd[idx].copy()
        np.fill_diagonal(matrix, 0.0)
        network_dict[idx] = matrix
    zscore_df = pd.DataFrame(
        zscore,
        index=sample_names,
        columns=node_names,
    )

    buffer = io.StringIO()
    context = (
        nullcontext()
        if bool(CONFIG["ph_verbose"])
        else redirect_stdout(buffer)
    )
    try:
        with context:
            weighted, edges, stats = precompute_topn_networks(
                network_dict,
                list(sample_names),
                list(node_names),
                top_n_percent=float(CONFIG["top_n_percent"]),
                output_dir=None,
            )
            kwargs = {
                "zscore_matrix": zscore_df,
                "sample_names": list(sample_names),
                "metabolite_names": list(node_names),
                "weighted_networks": weighted,
                "all_sorted_edges": edges,
                "network_stats": stats,
                "strategies": list(CONFIG["strategies"]),
                "output_dir": None,
            }
            signature = inspect.signature(analyze_all_samples_persistence)
            if "single_sample_networks" in signature.parameters:
                kwargs["single_sample_networks"] = network_dict
            results = analyze_all_samples_persistence(**kwargs)

            save_kwargs = {
                "results": results,
                "sample_names": list(sample_names),
                "labels": np.asarray(labels),
                "output_dir": str(output_dir),
            }
            save_signature = inspect.signature(
                save_all_metabolite_lifecycles
            )
            if "perm_id" in save_signature.parameters:
                save_kwargs["perm_id"] = None
            save_all_metabolite_lifecycles(**save_kwargs)
    except Exception:
        if not bool(CONFIG["ph_verbose"]):
            with open(
                output_dir / "ph_console_before_error.txt",
                "w",
                encoding="utf-8",
            ) as f:
                f.write(buffer.getvalue())
        raise
    return standardize_lifecycle(find_lifecycle_file(output_dir))


# =============================================================================
# Representative counterfactual PH truth
# =============================================================================

def derive_counterfactual_truth(
    constraints: Constraints,
    design: Design,
    validation_layer: str,
    topology_fraction: float,
    repeat: int,
    output_dir: str | Path,
) -> pd.DataFrame:
    out = ensure_dir(output_dir)
    rows = []
    p = len(constraints.feature_names)
    z = np.zeros((2, p), dtype=float)
    base = base_network_for_layer(validation_layer, constraints, design)
    perturbed = perturbed_network_for_layer(
        validation_layer,
        base,
        design,
        float(topology_fraction),
        intensity=1.0,
    )
    truth_run_dir = out / "ph_lifecycle"
    life = run_original_ph(
        np.stack([base, perturbed]),
        z,
        ["BASELINE", "COUNTERFACTUAL"],
        ["BASELINE", "COUNTERFACTUAL"],
        constraints.feature_names,
        truth_run_dir,
    )
    direct_nodes = set(
        active_topology_nodes(design, float(topology_fraction))
    )
    structural_nodes = structural_topology_nodes(
        validation_layer, design, float(topology_fraction), p
    )
    values_by_metric = {
        metric: life.pivot(
            index="node_name",
            columns="sample_name",
            values=metric,
        )
        for metric in ("birth", "death", "persistence")
    }
    for node_idx, node_name in enumerate(constraints.feature_names):
        row = {
            "repeat": repeat,
            "validation_layer": validation_layer,
            "topology_node_fraction": float(topology_fraction),
            "node_index": node_idx,
            "node_name": node_name,
            "truth_topology_direct": node_idx in direct_nodes,
            "truth_topology_structural": node_idx in structural_nodes,
        }
        for metric, values in values_by_metric.items():
            delta = float(abs(
                values.loc[node_name, "COUNTERFACTUAL"]
                - values.loc[node_name, "BASELINE"]
            ))
            row[f"counterfactual_delta_{metric}"] = delta
            row[f"truth_{metric}_event"] = bool(
                delta > float(CONFIG["ph_truth_tolerance"])
            )
        row["truth_topology_birth_death"] = bool(
            row["truth_birth_event"] or row["truth_death_event"]
        )
        rows.append(row)
    if not any(bool(x["truth_topology_birth_death"]) for x in rows):
        raise RuntimeError(
            f"{validation_layer}, repeat={repeat}, "
            f"fraction={topology_fraction} produced no PH-effective truth."
        )
    if (
        not bool(CONFIG["save_lifecycle_per_run"])
        and truth_run_dir.exists()
    ):
        shutil.rmtree(truth_run_dir)
    truth = pd.DataFrame(rows)
    return truth


# =============================================================================
# Sample-level recovery
# =============================================================================

def rank_metrics(
    scores: pd.Series,
    truth: Set[str],
) -> Dict[str, float]:
    universe = set(scores.index.astype(str))
    if not truth or truth == universe:
        return {
            "n_truth": len(truth),
            "auroc": np.nan,
            "auprc": np.nan,
            "precision_at_truth_size": np.nan,
            "recall_at_truth_size": np.nan,
        }
    y = scores.index.astype(str).isin(truth).astype(int)
    values = scores.to_numpy(dtype=float)
    ranked = scores.sort_values(ascending=False)
    top = set(ranked.head(len(truth)).index.astype(str))
    tp = len(top & truth)
    return {
        "n_truth": len(truth),
        "auroc": float(roc_auc_score(y, values)),
        "auprc": float(average_precision_score(y, values)),
        "precision_at_truth_size": safe_div(tp, len(top)),
        "recall_at_truth_size": safe_div(tp, len(truth)),
    }


def reference_location_scale(
    reference: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    median = reference.groupby("node_name")[list(METRICS)].median()
    mad = reference.groupby("node_name")[list(METRICS)].agg(
        lambda x: np.median(np.abs(x - np.median(x)))
    )
    scale = (1.4826 * mad).replace(0.0, np.nan)
    fallback = reference.groupby("node_name")[list(METRICS)].std(ddof=1)
    scale = scale.fillna(fallback).replace(0.0, 1.0).fillna(1.0)
    return median, scale


def sample_feature_scores(
    sample: pd.DataFrame,
    median: pd.DataFrame,
    scale: pd.DataFrame,
) -> Dict[str, pd.Series]:
    deviations = (sample[list(METRICS)] - median).abs() / scale
    return {
        "abundance": deviations["abundance"],
        "topology_birth_death": deviations[
            list(PRIMARY_TOPOLOGY_METRICS)
        ].max(axis=1),
        "combined_abundance_birth_death": deviations[
            list(PRIMARY_COMBINED_METRICS)
        ].max(axis=1),
    }


def sample_level_evaluation(
    lifecycle: pd.DataFrame,
    sample_truth: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate node ranking and sample-wise max-score detection.

    A leave-one-out healthy maximum score supplies a family-wise threshold for
    each feature family. Null and unaffected cases therefore contribute valid
    sample-level false-positive estimates instead of disappearing from output.
    """
    healthy = lifecycle[lifecycle["label"] == "H"].copy()
    healthy_names = healthy["sample_name"].unique().tolist()
    if len(healthy_names) < 3:
        raise ValueError("At least three healthy samples are required.")

    loo_max: Dict[str, List[float]] = {
        "abundance": [],
        "topology_birth_death": [],
        "combined_abundance_birth_death": [],
    }
    for sample_name in healthy_names:
        reference = healthy[healthy["sample_name"] != sample_name]
        median_loo, scale_loo = reference_location_scale(reference)
        sample = (
            healthy[healthy["sample_name"] == sample_name]
            .set_index("node_name")
        )
        for feature_set, score in sample_feature_scores(
            sample, median_loo, scale_loo
        ).items():
            loo_max[feature_set].append(float(score.max()))

    quantile = 1.0 - float(CONFIG["sample_level_alpha"])
    thresholds = {
        feature_set: float(
            np.quantile(np.asarray(values), quantile, method="higher")
        )
        for feature_set, values in loo_max.items()
    }
    median, scale = reference_location_scale(healthy)
    universe = set(lifecycle["node_name"].astype(str))
    rows = []
    case_names = lifecycle.loc[
        lifecycle["label"] == "C", "sample_name"
    ].unique()
    for sample_name in case_names:
        sample = (
            lifecycle[lifecycle["sample_name"] == sample_name]
            .set_index("node_name")
        )
        scores = sample_feature_scores(sample, median, scale)
        truth_sub = sample_truth[
            sample_truth["sample_name"] == sample_name
        ]
        truth_a = set(
            truth_sub.loc[
                truth_sub["truth_abundance_sample"], "node_name"
            ].astype(str)
        )
        truth_direct = set(
            truth_sub.loc[
                truth_sub["truth_topology_direct_sample"], "node_name"
            ].astype(str)
        )
        truth_structural = set(
            truth_sub.loc[
                truth_sub["truth_topology_structural_sample"], "node_name"
            ].astype(str)
        )
        truth_combined_direct = set(
            truth_sub.loc[
                truth_sub["truth_combined_direct_sample"], "node_name"
            ].astype(str)
        )
        truth_combined_structural = set(
            truth_sub.loc[
                truth_sub["truth_combined_structural_sample"], "node_name"
            ].astype(str)
        )
        plans = {
            "abundance_vs_abundance_truth": (
                "abundance", truth_a
            ),
            "topology_birth_death_vs_direct": (
                "topology_birth_death", truth_direct
            ),
            "topology_birth_death_vs_structural": (
                "topology_birth_death", truth_structural
            ),
            "combined_vs_direct": (
                "combined_abundance_birth_death",
                truth_combined_direct,
            ),
            "combined_vs_structural": (
                "combined_abundance_birth_death",
                truth_combined_structural,
            ),
        }
        for feature_set, (score_name, truth) in plans.items():
            score = scores[score_name]
            threshold = thresholds[score_name]
            detected = set(
                score.index[score.to_numpy(dtype=float) > threshold].astype(str)
            )
            rows.append({
                "sample_name": sample_name,
                "feature_set": feature_set,
                "sample_perturbed": bool(truth),
                **rank_metrics(score, truth),
                **{
                    f"threshold_{key}": value
                    for key, value in score_detected(
                        detected, truth, universe
                    ).items()
                },
                "healthy_loo_max_threshold": threshold,
                "max_robust_deviation": float(score.max()),
                "mean_robust_deviation": float(score.mean()),
            })
    return pd.DataFrame(rows)


# =============================================================================
# Downstream label permutation and group truth evaluation
# =============================================================================

def permutation_group_test(
    lifecycle: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    node_names = sorted(lifecycle["node_name"].unique())
    sample_info = lifecycle[
        ["sample_name", "label"]
    ].drop_duplicates().reset_index(drop=True)
    sample_names = sample_info["sample_name"].tolist()
    labels = sample_info["label"].to_numpy()
    n = len(labels)
    n_c = int((labels == "C").sum())
    n_h = int((labels == "H").sum())
    if n_c < 2 or n_h < 2:
        raise ValueError("Each group requires at least two samples.")

    observed_weight = np.where(labels == "C", 1.0 / n_c, -1.0 / n_h)
    rng = np.random.default_rng(seed)
    run_permutation = bool(CONFIG["run_downstream_permutation"])
    profile_name = str(CONFIG["run_profile"]).upper()
    configured_permutations = int(
        RUN_PROFILES[profile_name]["n_permutations"]
    )
    B = configured_permutations if run_permutation else 0
    permutation_weights = np.empty((B, n), dtype=float)
    for b in range(B):
        case_idx = rng.choice(n, size=n_c, replace=False)
        row = np.full(n, -1.0 / n_h)
        row[case_idx] = 1.0 / n_c
        permutation_weights[b] = row

    rows = []
    for metric in METRICS:
        matrix = lifecycle.pivot(
            index="sample_name",
            columns="node_name",
            values=metric,
        ).reindex(index=sample_names, columns=node_names)
        values = matrix.to_numpy(dtype=float)
        observed = observed_weight @ values
        if run_permutation:
            permuted = permutation_weights @ values
            pvalues = (
                1
                + (
                    np.abs(permuted)
                    >= np.abs(observed)[None, :]
                ).sum(axis=0)
            ) / (B + 1)
            qvalues = bh_fdr(pvalues)
        else:
            pvalues = np.full(len(node_names), np.nan)
            qvalues = np.full(len(node_names), np.nan)
        for j, node_name in enumerate(node_names):
            rows.append({
                "node_name": node_name,
                "metric": metric,
                "effect_C_minus_H": float(observed[j]),
                "abs_effect": float(abs(observed[j])),
                "permutation_p": float(pvalues[j]),
                "metric_fdr": float(qvalues[j]),
                "detected_metric_fdr": bool(
                    run_permutation
                    and qvalues[j] < float(CONFIG["fdr_alpha"])
                ),
            })
    out = pd.DataFrame(rows)
    out["topology_joint_fdr"] = np.nan
    out["combined_joint_fdr"] = np.nan
    if run_permutation:
        topology_mask = out["metric"].isin(PRIMARY_TOPOLOGY_METRICS)
        combined_mask = out["metric"].isin(PRIMARY_COMBINED_METRICS)
        out.loc[topology_mask, "topology_joint_fdr"] = bh_fdr(
            out.loc[topology_mask, "permutation_p"].to_numpy()
        )
        out.loc[combined_mask, "combined_joint_fdr"] = bh_fdr(
            out.loc[combined_mask, "permutation_p"].to_numpy()
        )
    out["detected_topology_joint_fdr"] = (
        out["metric"].isin(PRIMARY_TOPOLOGY_METRICS)
        & (out["topology_joint_fdr"] < float(CONFIG["fdr_alpha"]))
    )
    out["detected_combined_joint_fdr"] = (
        out["metric"].isin(PRIMARY_COMBINED_METRICS)
        & (out["combined_joint_fdr"] < float(CONFIG["fdr_alpha"]))
    )
    return out


def truth_sets_for_condition(
    constraints: Constraints,
    design: Design,
    validation_layer: str,
    condition: Condition,
    metric_truth: pd.DataFrame,
) -> Dict[str, Set[str]]:
    abundance = (
        {constraints.feature_names[i] for i in design.abundance_nodes}
        if condition.scenario in {"ABUNDANCE_ONLY", "MIXED"}
        else set()
    )
    topology_direct: Set[str] = set()
    topology_structural: Set[str] = set()
    birth: Set[str] = set()
    death: Set[str] = set()
    persistence: Set[str] = set()
    if condition.scenario in {"TOPOLOGY_ONLY", "MIXED"}:
        active = active_topology_nodes(design, condition.topology_fraction)
        topology_direct = {
            constraints.feature_names[i] for i in active
        }
        topology_structural = {
            constraints.feature_names[i]
            for i in structural_topology_nodes(
                validation_layer,
                design,
                condition.topology_fraction,
                len(constraints.feature_names),
            )
        }
        sub = metric_truth[
            (metric_truth["validation_layer"] == validation_layer)
            & np.isclose(
                metric_truth["topology_node_fraction"],
                condition.topology_fraction,
            )
        ]
        birth = set(sub.loc[sub["truth_birth_event"], "node_name"].astype(str))
        death = set(sub.loc[sub["truth_death_event"], "node_name"].astype(str))
        persistence = set(
            sub.loc[sub["truth_persistence_event"], "node_name"].astype(str)
        )
    topology_estimand = birth | death
    return {
        "abundance": abundance,
        "birth": birth,
        "death": death,
        "persistence": persistence,
        "topology_direct": topology_direct,
        "topology_structural": topology_structural,
        "topology_estimand": topology_estimand,
        "combined_direct": abundance | topology_direct,
        "combined_structural": abundance | topology_structural,
        "combined_estimand": abundance | topology_estimand,
    }


def score_detected(
    detected: Set[str],
    truth: Set[str],
    universe: Set[str],
) -> Dict[str, float]:
    tp = len(detected & truth)
    fp = len(detected - truth)
    fn = len(truth - detected)
    tn = len(universe - detected - truth)
    precision = (
        safe_div(tp, tp + fp)
        if detected
        else (0.0 if truth else np.nan)
    )
    return {
        "n_truth": len(truth),
        "n_detected": len(detected),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "fpr": safe_div(fp, fp + tn),
        "any_detection": bool(detected),
    }


def group_truth_evaluation(
    permutation_results: pd.DataFrame,
    truth_sets: Mapping[str, Set[str]],
    universe: Set[str],
) -> pd.DataFrame:
    detected_metric = {}
    for metric in METRICS:
        sub = permutation_results[
            (permutation_results["metric"] == metric)
            & permutation_results["detected_metric_fdr"]
        ]
        detected_metric[metric] = set(sub["node_name"].astype(str))
    detected_topology_joint = set(
        permutation_results.loc[
            permutation_results["detected_topology_joint_fdr"],
            "node_name",
        ].astype(str)
    )
    detected_combined_joint = set(
        permutation_results.loc[
            permutation_results["detected_combined_joint_fdr"],
            "node_name",
        ].astype(str)
    )

    plans = {
        "abundance_vs_abundance_truth": (
            detected_metric["abundance"],
            truth_sets["abundance"],
        ),
        "birth_vs_birth_truth": (
            detected_metric["birth"],
            truth_sets["birth"],
        ),
        "death_vs_death_truth": (
            detected_metric["death"],
            truth_sets["death"],
        ),
        "persistence_vs_persistence_truth": (
            detected_metric["persistence"],
            truth_sets["persistence"],
        ),
        "topology_joint_fdr_vs_direct": (
            detected_topology_joint,
            truth_sets["topology_direct"],
        ),
        "topology_joint_fdr_vs_structural": (
            detected_topology_joint,
            truth_sets["topology_structural"],
        ),
        "topology_joint_fdr_vs_estimand": (
            detected_topology_joint,
            truth_sets["topology_estimand"],
        ),
        "combined_joint_fdr_vs_direct": (
            detected_combined_joint,
            truth_sets["combined_direct"],
        ),
        "combined_joint_fdr_vs_structural": (
            detected_combined_joint,
            truth_sets["combined_structural"],
        ),
        "combined_joint_fdr_vs_estimand": (
            detected_combined_joint,
            truth_sets["combined_estimand"],
        ),
    }
    rows = []
    for feature_set, (found, truth) in plans.items():
        if bool(CONFIG["run_downstream_permutation"]):
            result = score_detected(found, truth, universe)
        else:
            result = {
                "n_truth": len(truth),
                "n_detected": np.nan,
                "tp": np.nan,
                "fp": np.nan,
                "fn": np.nan,
                "tn": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "fpr": np.nan,
                "any_detection": np.nan,
            }
        rows.append({
            "feature_set": feature_set,
            "inference_enabled": bool(
                CONFIG["run_downstream_permutation"]
            ),
            **result,
        })
    return pd.DataFrame(rows)


def group_ranking_evaluation(
    permutation_results: pd.DataFrame,
    truth_sets: Mapping[str, Set[str]],
) -> pd.DataFrame:
    """
    Threshold-free recovery, retained even when permutation is disabled.

    Metric-wise percentile ranks avoid combining birth, death and abundance on
    incompatible numerical scales.
    """
    wide = permutation_results.pivot(
        index="node_name", columns="metric", values="abs_effect"
    )
    percentile = wide.rank(pct=True)
    plans = {
        "abundance_vs_abundance_truth": (
            percentile["abundance"], truth_sets["abundance"]
        ),
        "birth_vs_birth_truth": (
            percentile["birth"], truth_sets["birth"]
        ),
        "death_vs_death_truth": (
            percentile["death"], truth_sets["death"]
        ),
        "persistence_vs_persistence_truth": (
            percentile["persistence"], truth_sets["persistence"]
        ),
        "topology_birth_death_vs_direct": (
            percentile[list(PRIMARY_TOPOLOGY_METRICS)].max(axis=1),
            truth_sets["topology_direct"],
        ),
        "topology_birth_death_vs_structural": (
            percentile[list(PRIMARY_TOPOLOGY_METRICS)].max(axis=1),
            truth_sets["topology_structural"],
        ),
        "topology_birth_death_vs_estimand": (
            percentile[list(PRIMARY_TOPOLOGY_METRICS)].max(axis=1),
            truth_sets["topology_estimand"],
        ),
        "combined_vs_direct": (
            percentile[list(PRIMARY_COMBINED_METRICS)].max(axis=1),
            truth_sets["combined_direct"],
        ),
        "combined_vs_structural": (
            percentile[list(PRIMARY_COMBINED_METRICS)].max(axis=1),
            truth_sets["combined_structural"],
        ),
        "combined_vs_estimand": (
            percentile[list(PRIMARY_COMBINED_METRICS)].max(axis=1),
            truth_sets["combined_estimand"],
        ),
    }
    rows = []
    for feature_set, (score, truth) in plans.items():
        rows.append({
            "feature_set": feature_set,
            **rank_metrics(score, truth),
        })
    return pd.DataFrame(rows)


# =============================================================================
# One run and aggregation
# =============================================================================

def run_one(
    constraints: Constraints,
    validation_layer: str,
    condition: Condition,
    repeat: int,
    batch_dir: str | Path,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, object],
]:
    run_id = (
        f"{validation_layer}_{condition.condition_id}_R{repeat:03d}"
    )
    run_dir = ensure_dir(Path(batch_dir) / "runs" / run_id)
    t0 = time.time()
    design = build_design(len(constraints.feature_names), repeat)
    (
        raw_x,
        log_x,
        zscore,
        networks,
        sample_names,
        sample_truth,
        audit,
    ) = simulate_run_inputs(
        constraints, design, validation_layer, condition, repeat
    )
    labels = np.asarray(["H"] * int(CONFIG["n_h"]) + ["C"] * int(CONFIG["n_c"]))

    lifecycle = run_original_ph(
        networks,
        zscore,
        sample_names,
        labels,
        constraints.feature_names,
        run_dir,
    )
    expected_rows = len(sample_names) * len(constraints.feature_names)
    if len(lifecycle) != expected_rows:
        raise RuntimeError(
            f"Lifecycle row count {len(lifecycle)} != {expected_rows}."
        )
    if lifecycle.duplicated(["sample_name", "node_name"]).any():
        raise RuntimeError("Lifecycle contains duplicate sample-node rows.")
    if not np.isfinite(lifecycle[list(METRICS)].to_numpy()).all():
        raise RuntimeError("Lifecycle contains non-finite metric values.")

    if condition.scenario in {"TOPOLOGY_ONLY", "MIXED"}:
        metric_truth = derive_counterfactual_truth(
            constraints,
            design,
            validation_layer,
            condition.topology_fraction,
            repeat,
            run_dir / "counterfactual",
        )
    else:
        metric_truth = pd.DataFrame()

    sample_eval = sample_level_evaluation(lifecycle, sample_truth)
    sample_eval.insert(0, "repeat", repeat)
    sample_eval.insert(0, "condition_id", condition.condition_id)
    sample_eval.insert(
        0, "topology_node_fraction", condition.topology_fraction
    )
    sample_eval.insert(0, "scenario", condition.scenario)
    sample_eval.insert(0, "validation_layer", validation_layer)

    permutation = permutation_group_test(
        lifecycle,
        seed=simulation_seed(repeat, 10, validation_layer)
        + stable_text_code(condition.condition_id),
    )
    truth_sets = truth_sets_for_condition(
        constraints,
        design,
        validation_layer,
        condition,
        metric_truth,
    )
    group_rank = group_ranking_evaluation(permutation, truth_sets)
    group_rank.insert(0, "repeat", repeat)
    group_rank.insert(0, "condition_id", condition.condition_id)
    group_rank.insert(
        0, "topology_node_fraction", condition.topology_fraction
    )
    group_rank.insert(0, "scenario", condition.scenario)
    group_rank.insert(0, "validation_layer", validation_layer)

    group_eval = group_truth_evaluation(
        permutation,
        truth_sets,
        set(constraints.feature_names),
    )
    group_eval.insert(0, "repeat", repeat)
    group_eval.insert(0, "condition_id", condition.condition_id)
    group_eval.insert(
        0, "topology_node_fraction", condition.topology_fraction
    )
    group_eval.insert(0, "scenario", condition.scenario)
    group_eval.insert(0, "validation_layer", validation_layer)

    if bool(CONFIG["save_first_repeat_inputs"]) and repeat == 0:
        input_dir = ensure_dir(run_dir / "simulated_inputs")
        raw_out = raw_x.copy()
        raw_out.insert(0, "label", labels)
        raw_out.insert(0, "sample_name", sample_names)
        raw_out.to_csv(input_dir / "raw_positive_abundance.csv", index=False)
        log_out = log_x.copy()
        log_out.insert(0, "label", labels)
        log_out.insert(0, "sample_name", sample_names)
        log_out.to_csv(input_dir / "log10_abundance.csv", index=False)
        np.savez_compressed(
            input_dir / "oracle_spd_networks.npz",
            networks=networks,
            sample_names=np.asarray(sample_names),
            labels=labels,
        )
        sample_truth.to_csv(input_dir / "sample_truth.csv", index=False)
        permutation.to_csv(
            input_dir / "permutation_node_results.csv",
            index=False,
        )

    if bool(CONFIG["save_lifecycle_per_run"]):
        lifecycle.to_csv(run_dir / "standardized_lifecycle.csv", index=False)
    else:
        for file in run_dir.glob("*lifecycle*.csv"):
            file.unlink()
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()

    status = {
        "run_id": run_id,
        "validation_layer": validation_layer,
        "scenario": condition.scenario,
        "topology_node_fraction": condition.topology_fraction,
        "condition_id": condition.condition_id,
        "repeat": repeat,
        "elapsed_sec": time.time() - t0,
        "status": "OK",
        **audit,
    }
    return sample_eval, group_rank, group_eval, metric_truth, status


def aggregate_mean_sd(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_repeats"] = int(sub["repeat"].nunique())
        for column in value_cols:
            values = pd.to_numeric(
                sub[column], errors="coerce"
            ).dropna()
            n_valid = int(values.size)
            mean_value = float(values.mean()) if n_valid else np.nan
            sd_value = (
                float(values.std(ddof=1)) if n_valid > 1 else np.nan
            )
            mcse = (
                float(sd_value / np.sqrt(n_valid))
                if n_valid > 1 else np.nan
            )
            row[f"{column}_n"] = n_valid
            row[f"{column}_mean"] = mean_value
            row[f"{column}_sd"] = sd_value
            row[f"{column}_mcse"] = mcse
            row[f"{column}_ci95_low"] = (
                mean_value - 1.96 * mcse
                if np.isfinite(mcse) else np.nan
            )
            row[f"{column}_ci95_high"] = (
                mean_value + 1.96 * mcse
                if np.isfinite(mcse) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def validate_config() -> None:
    if int(CONFIG["p"]) < 5:
        raise ValueError("p must be at least 5.")
    if int(CONFIG["n_h"]) < 2 or int(CONFIG["n_c"]) < 2:
        raise ValueError("Each simulated group requires at least two samples.")
    if not np.isclose(float(CONFIG["top_n_percent"]), 1.0):
        raise ValueError(
            "top_n_percent must be 1.0 for the prespecified full filtration."
        )
    if (
        bool(CONFIG["run_downstream_permutation"])
        and int(CONFIG["n_permutations"]) < 99
    ):
        raise ValueError("Use at least 99 permutations.")
    allowed_layers = {"CONTROLLED_PH_ACTIVE", "EMPIRICAL_SPD"}
    layers = list(CONFIG["validation_layers"])
    if not layers or not set(layers).issubset(allowed_layers):
        raise ValueError(
            f"validation_layers must be selected from {sorted(allowed_layers)}"
        )
    for name in ("abundance_prevalence", "topology_prevalence"):
        value = float(CONFIG[name])
        if value <= 0 or value > 1:
            raise ValueError(f"{name} must lie in (0, 1].")
    if not (
        0 < float(CONFIG["individual_effect_low"])
        <= float(CONFIG["individual_effect_high"])
    ):
        raise ValueError("Invalid individual effect-intensity interval.")
    for name in ("network_noise_weight", "controlled_network_noise_weight"):
        if not 0 <= float(CONFIG[name]) < 1:
            raise ValueError(f"{name} must lie in [0, 1).")
    for name in ("edge_truth_tolerance", "ph_truth_tolerance"):
        if float(CONFIG[name]) <= 0:
            raise ValueError(f"{name} must be positive.")
    if not 0 < float(CONFIG["sample_level_alpha"]) < 1:
        raise ValueError("sample_level_alpha must lie in (0, 1).")
    fractions = [float(x) for x in CONFIG["topology_node_fractions"]]
    if fractions != sorted(set(fractions)):
        raise ValueError(
            "topology_node_fractions must be sorted and unique."
        )
    if any(x <= 0 or x > 1 for x in fractions):
        raise ValueError("topology_node_fractions must lie in (0, 1].")
    if (
        "EMPIRICAL_SPD" in layers
        and math.ceil(int(CONFIG["n_topology_nodes"]) * min(fractions)) < 2
    ):
        raise ValueError(
            "EMPIRICAL_SPD requires at least two active topology nodes "
            "at the smallest topology_node_fraction."
        )


# =============================================================================
# Main
# =============================================================================

def apply_run_profile() -> Mapping[str, object]:
    profile_name = str(CONFIG["run_profile"]).upper()
    if profile_name not in RUN_PROFILES:
        raise ValueError(
            f"run_profile must be one of {sorted(RUN_PROFILES)}"
        )
    profile = RUN_PROFILES[profile_name]
    CONFIG["n_permutations"] = int(profile["n_permutations"])
    return profile


def main() -> None:
    profile = apply_run_profile()
    validate_config()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    batch_dir = ensure_dir(
        Path(CONFIG["output_dir"])
        / f"fused_oracle_{str(CONFIG['run_profile']).lower()}_{timestamp}"
    )
    save_json(CONFIG, batch_dir / "config.json")
    save_json(
        {
            "run_profile": CONFIG["run_profile"],
            "resolved_profile": profile,
            "statistical_permutation": (
                "downstream_label_permutation_of_fixed_lifecycle_features"
                if CONFIG["run_downstream_permutation"]
                else "disabled"
            ),
            "full_process_lioness_permutation": False,
            "validation_scope": (
                "oracle-input PH construct validation conditional on "
                "single-sample networks"
            ),
            "topology_fraction_definition": (
                "fraction of repeat-specific topology target nodes"
            ),
            "primary_truths": [
                "abundance target nodes",
                "topology structural endpoints of directly targeted edges",
                "combined abundance plus topology structural truth",
            ],
            "secondary_truths": [
                "topology direct target nodes",
                "PH-effective counterfactual truth",
            ],
            "multiple_testing": {
                "metric_specific": "BH within each metric across p nodes",
                "topology_combined": "BH jointly across Birth and Death (2p)",
                "overall_combined": (
                    "BH jointly across abundance, Birth and Death (3p)"
                ),
            },
        },
        batch_dir / "resolved_run_plan.json",
    )

    constraints = load_empirical_constraints()
    save_constraint_audit(constraints, batch_dir / "constraints")
    design_repeat_counts = {
        str(layer): max(
            int(profile["repeats"][str(layer)]),
            int(profile["null_repeats"][str(layer)]),
        )
        for layer in CONFIG["validation_layers"]
    }
    save_repeat_designs(
        constraints,
        design_repeat_counts,
        batch_dir / "design",
    )

    jobs = []
    for validation_layer in CONFIG["validation_layers"]:
        for condition in conditions():
            repeat_key = (
                "null_repeats"
                if condition.scenario == "NO_PERTURBATION"
                else "repeats"
            )
            repeats = int(profile[repeat_key][validation_layer])
            jobs.extend(
                (str(validation_layer), condition, repeat)
                for repeat in range(repeats)
            )

    print(f"Output: {batch_dir}")
    print(
        f"p={CONFIG['p']}, n_H={CONFIG['n_h']}, n_C={CONFIG['n_c']}, "
        f"jobs={len(jobs)}, downstream_permutation="
        f"{CONFIG['run_downstream_permutation']}, "
        f"permutations/run={CONFIG['n_permutations']}"
    )

    sample_parts: List[pd.DataFrame] = []
    group_rank_parts: List[pd.DataFrame] = []
    group_parts: List[pd.DataFrame] = []
    counterfactual_parts: List[pd.DataFrame] = []
    status_rows: List[Dict[str, object]] = []
    failures: List[str] = []
    available = max(1, (os.cpu_count() or 2) - 1)
    n_jobs = min(max(1, int(CONFIG["n_jobs"])), available)

    if n_jobs == 1:
        for index, (layer, condition, repeat) in enumerate(jobs, start=1):
            print(
                f"[{index}/{len(jobs)}] "
                f"{layer} {condition.condition_id} repeat={repeat}"
            )
            try:
                (
                    sample_eval,
                    group_rank,
                    group_eval,
                    counterfactual,
                    status,
                ) = run_one(
                    constraints,
                    layer,
                    condition,
                    repeat,
                    batch_dir,
                )
                sample_parts.append(sample_eval)
                group_rank_parts.append(group_rank)
                group_parts.append(group_eval)
                if not counterfactual.empty:
                    counterfactual_parts.append(counterfactual)
                status_rows.append(status)
            except Exception:
                error = traceback.format_exc()
                failures.append(error)
                status_rows.append({
                    "validation_layer": layer,
                    "condition_id": condition.condition_id,
                    "scenario": condition.scenario,
                    "repeat": repeat,
                    "status": "FAILED",
                    "error": error,
                })
                break
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            future_map = {
                executor.submit(
                    run_one,
                    constraints,
                    layer,
                    condition,
                    repeat,
                    batch_dir,
                ): (layer, condition, repeat)
                for layer, condition, repeat in jobs
            }
            for index, future in enumerate(as_completed(future_map), start=1):
                layer, condition, repeat = future_map[future]
                print(
                    f"[{index}/{len(jobs)}] "
                    f"{layer} {condition.condition_id} repeat={repeat}"
                )
                try:
                    (
                        sample_eval,
                        group_rank,
                        group_eval,
                        counterfactual,
                        status,
                    ) = future.result()
                    sample_parts.append(sample_eval)
                    group_rank_parts.append(group_rank)
                    group_parts.append(group_eval)
                    if not counterfactual.empty:
                        counterfactual_parts.append(counterfactual)
                    status_rows.append(status)
                except Exception:
                    error = traceback.format_exc()
                    failures.append(error)
                    status_rows.append({
                        "validation_layer": layer,
                        "condition_id": condition.condition_id,
                        "scenario": condition.scenario,
                        "repeat": repeat,
                        "status": "FAILED",
                        "error": error,
                    })

    pd.DataFrame(status_rows).to_csv(batch_dir / "run_status.csv", index=False)
    if failures:
        if sample_parts:
            pd.concat(sample_parts, ignore_index=True).to_csv(
                batch_dir / "partial_sample_level_evaluation.csv",
                index=False,
            )
        if group_rank_parts:
            pd.concat(group_rank_parts, ignore_index=True).to_csv(
                batch_dir / "partial_group_ranking_evaluation.csv",
                index=False,
            )
        if group_parts:
            pd.concat(group_parts, ignore_index=True).to_csv(
                batch_dir / "partial_group_permutation_evaluation.csv",
                index=False,
            )
        raise RuntimeError(
            f"{len(failures)} run(s) failed. See run_status.csv."
        )

    sort_cols = [
        "validation_layer",
        "scenario",
        "topology_node_fraction",
        "condition_id",
        "repeat",
        "feature_set",
    ]
    sample_all = pd.concat(sample_parts, ignore_index=True).sort_values(
        sort_cols + ["sample_name"]
    )
    group_rank_all = pd.concat(
        group_rank_parts, ignore_index=True
    ).sort_values(sort_cols)
    group_all = pd.concat(group_parts, ignore_index=True).sort_values(
        sort_cols
    )
    sample_all.to_csv(
        batch_dir / "sample_level_evaluation_all_runs.csv",
        index=False,
    )
    group_all.to_csv(
        batch_dir / "group_permutation_evaluation_all_runs.csv",
        index=False,
    )
    group_rank_all.to_csv(
        batch_dir / "group_ranking_evaluation_all_runs.csv",
        index=False,
    )
    if counterfactual_parts:
        counterfactual_all = (
            pd.concat(counterfactual_parts, ignore_index=True)
            .drop_duplicates(
                [
                    "validation_layer",
                    "topology_node_fraction",
                    "repeat",
                    "node_name",
                ]
            )
            .sort_values(
                [
                    "validation_layer",
                    "topology_node_fraction",
                    "repeat",
                    "node_index",
                ]
            )
        )
        counterfactual_summary = (
            counterfactual_all.groupby(
                [
                    "validation_layer",
                    "topology_node_fraction",
                    "repeat",
                ],
                as_index=False,
            )
            .agg(
                n_direct_truth=("truth_topology_direct", "sum"),
                n_structural_truth=("truth_topology_structural", "sum"),
                n_birth_effective_truth=("truth_birth_event", "sum"),
                n_death_effective_truth=("truth_death_event", "sum"),
                n_persistence_effective_truth=(
                    "truth_persistence_event", "sum"
                ),
                n_birth_death_effective_truth=(
                    "truth_topology_birth_death", "sum"
                ),
            )
        )
        counterfactual_summary.to_csv(
            batch_dir / "counterfactual_truth_summary_all_repeats.csv",
            index=False,
        )
        if bool(CONFIG["save_first_repeat_counterfactual_nodes"]):
            counterfactual_all[
                counterfactual_all["repeat"] == 0
            ].to_csv(
                batch_dir / "counterfactual_node_truth_repeat_000.csv",
                index=False,
            )

    sample_summary = aggregate_mean_sd(
        sample_all,
        group_cols=(
            "validation_layer",
            "scenario",
            "topology_node_fraction",
            "condition_id",
            "feature_set",
        ),
        value_cols=(
            "n_truth",
            "auroc",
            "auprc",
            "precision_at_truth_size",
            "recall_at_truth_size",
            "threshold_n_detected",
            "threshold_precision",
            "threshold_recall",
            "threshold_f1",
            "threshold_fpr",
            "threshold_any_detection",
        ),
    )
    group_rank_summary = aggregate_mean_sd(
        group_rank_all,
        group_cols=(
            "validation_layer",
            "scenario",
            "topology_node_fraction",
            "condition_id",
            "feature_set",
        ),
        value_cols=(
            "n_truth",
            "auroc",
            "auprc",
            "precision_at_truth_size",
            "recall_at_truth_size",
        ),
    )
    group_summary = aggregate_mean_sd(
        group_all,
        group_cols=(
            "validation_layer",
            "scenario",
            "topology_node_fraction",
            "condition_id",
            "feature_set",
        ),
        value_cols=(
            "n_truth",
            "n_detected",
            "tp",
            "fp",
            "precision",
            "recall",
            "f1",
            "fpr",
            "any_detection",
        ),
    )
    primary_endpoints = {
        "abundance_vs_abundance_truth",
        "topology_birth_death_vs_structural",
        "combined_vs_structural",
        "topology_joint_fdr_vs_structural",
        "combined_joint_fdr_vs_structural",
    }
    for summary in (sample_summary, group_rank_summary, group_summary):
        summary.insert(
            summary.columns.get_loc("feature_set") + 1,
            "endpoint_role",
            np.where(
                summary["feature_set"].isin(primary_endpoints),
                "PRIMARY_INDEPENDENT_TRUTH",
                "SECONDARY_REPRESENTATION_AUDIT",
            ),
        )
    sample_summary.to_csv(
        batch_dir / "sample_level_evaluation_summary.csv",
        index=False,
    )
    group_rank_summary.to_csv(
        batch_dir / "group_ranking_evaluation_summary.csv",
        index=False,
    )
    group_summary.to_csv(
        batch_dir / "group_permutation_evaluation_summary.csv",
        index=False,
    )

    status = pd.DataFrame(status_rows)
    audit_summary = status.groupby(
        [
            "validation_layer",
            "scenario",
            "topology_node_fraction",
            "condition_id",
        ],
        as_index=False,
    ).agg(
        n_runs=("repeat", "count"),
        min_network_eigenvalue=(
            "min_subject_network_eigenvalue", "min"
        ),
        mean_abundance_affected_cases=(
            "n_abundance_affected_cases", "mean"
        ),
        mean_topology_affected_cases=(
            "n_topology_affected_cases", "mean"
        ),
        mean_topology_direct_truth_nodes=(
            "n_topology_direct_truth_nodes", "mean"
        ),
        mean_topology_structural_truth_nodes=(
            "n_topology_structural_truth_nodes", "mean"
        ),
        mean_active_overlap_truth_nodes=(
            "n_active_overlap_truth_nodes", "mean"
        ),
        mean_log_difference_abundance_nodes=(
            "log_abs_difference_abundance_nodes", "mean"
        ),
        mean_log_difference_background_nodes=(
            "log_abs_difference_background_nodes", "mean"
        ),
        mean_network_difference_target_edges=(
            "network_abs_difference_target_edges", "mean"
        ),
        mean_network_difference_background_edges=(
            "network_abs_difference_background_edges", "mean"
        ),
    )
    audit_summary.to_csv(
        batch_dir / "simulation_design_audit_summary.csv",
        index=False,
    )
    pd.DataFrame([
        {
            "file": "resolved_run_plan.json",
            "role": "Scope, primary truths and multiplicity plan",
            "reporting_priority": "required",
        },
        {
            "file": "simulation_design_audit_summary.csv",
            "role": "Perturbation and SPD validity audit",
            "reporting_priority": "required",
        },
        {
            "file": "sample_level_evaluation_summary.csv",
            "role": "Sample-level ranking, recovery and null false positives",
            "reporting_priority": "primary",
        },
        {
            "file": "group_ranking_evaluation_summary.csv",
            "role": "Threshold-free group-level recovery",
            "reporting_priority": "primary",
        },
        {
            "file": "group_permutation_evaluation_summary.csv",
            "role": "Joint-FDR group-level recovery and null calibration",
            "reporting_priority": "primary",
        },
        {
            "file": "counterfactual_truth_summary_all_repeats.csv",
            "role": "Secondary PH-effective truth audit",
            "reporting_priority": "secondary",
        },
        {
            "file": "design/design_edge_change_summary_all_repeats.csv",
            "role": "Direct versus induced edge-change audit",
            "reporting_priority": "secondary",
        },
    ]).to_csv(batch_dir / "output_manifest.csv", index=False)

    print("\nCompleted.")
    primary_group_endpoints = {
        "abundance_vs_abundance_truth",
        "topology_joint_fdr_vs_structural",
        "combined_joint_fdr_vs_structural",
    }
    print(
        group_summary[
            group_summary["feature_set"].isin(primary_group_endpoints)
        ][
            [
                "validation_layer",
                "condition_id",
                "feature_set",
                "precision_mean",
                "recall_mean",
                "fpr_mean",
                "any_detection_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
