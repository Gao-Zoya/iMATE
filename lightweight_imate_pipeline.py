# -*- coding: utf-8 -*-
"""
Lightweight iMATE pipeline
===========================

Purpose
-------
A lightweight entry point for real-data analysis, simulation validation, and
method-comparison experiments.

This script follows the same core algorithmic chain as the current iMATE workflow:
    load data
    -> preprocess
    -> Z-score
    -> feature-space synchronization
    -> LIONESS single-sample network
    -> Top-N weighted network construction
    -> 0D persistence analysis
    -> save lifecycle table
    -> full-pipeline label permutation
    -> empirical p-values and BH-FDR

Compared with workflow.py, this lightweight version does NOT save:
    - preprocessed matrix
    - zscore matrix
    - single-sample network matrices
    - weighted Top-N network matrices
    - barcode figures
    - persistence summary figures
    - permutation label files

It saves only the files needed for downstream statistics:
    - original_lifecycle/all_metabolite_lifecycles_younger_survives.csv
    - permutation_test/permutation_lifecycle/all_metabolite_lifecycles_perm_????_younger_survives.csv
    - distribution_analysis/permutation_distribution_{metric}.csv
    - distribution_analysis/permutation_all_pvalues.csv
    - distribution_analysis/permutation_distribution_summary.csv
    - run_config.json
    - run_summary.json
    - optional truth_evaluation.csv if a simulation truth file is provided

How to use
----------
1. Put this file in the same directory as your existing project modules:
   data_loader.py, zscore_calculator.py, network_builder.py, persistence.py,
   permutation_distribution_analysis.py, etc.

2. Edit Section 0 fixed paths and parameters.

3. Run:
   python lightweight_imate_pipeline.py

For simulation experiments, call:
   run_lightweight_imate_pipeline(
       csv_file=simulated_csv,
       output_dir=case_output_dir,
       truth_file=simulation_truth_nodes_csv,
       keep_permutation_lifecycles=False,
   )

"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set, Sequence, Any
from glob import glob
from scipy import stats
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "Model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from data_loader import load_metabolomics_data, preprocess_metabolomics_data
from zscore_calculator import calculate_sample_zscore
from network_builder import lioness_single_sample_networks, get_network_statistics
from persistence import (
    precompute_topn_networks,
    analyze_all_samples_persistence,
    save_all_metabolite_lifecycles,
)
from permutation_distribution_analysis import analyze_permutation_distribution


# ============================================================
# 0. Fixed user settings
#    Modify this section only for routine use.
# ============================================================

CSV_FILE: str = r"CRCdata/CRC_data.csv"
OUTPUT_DIR: str = r"results/CRC"

CONTROL_LABEL: str = "H"
DISEASE_LABEL: str = "C"

STRATEGIES: Tuple[str, ...] = ("younger_survives",)
TOP_N_PERCENT: float = 1.0
NETWORK_METHOD: str = "pearson"

# data1/data2: usually keep True for non-negative abundance data.
# data4: set False because it is already a standardized-level matrix.
PREPROCESS_LOG_TRANSFORM: bool = False
PREPROCESS_FILL_MISSING: bool = True
PREPROCESS_PSEUDO_VALUE: str | float = "auto"
PREPROCESS_KNN_NEIGHBORS: int = 5

# Debug: 100. Final: 1000 or 2000.
N_PERMUTATIONS: int = 1000
RANDOM_SEED: int = 42
SAVE_EVERY: int = 10

METRICS: Tuple[str, ...] = (
    "zscore",
    "birth_edge_weight",
    "death_edge_weight",
    "persistence",
)

# If False, permutation lifecycle files will be deleted after distribution analysis.
# Use False for large batch simulation/comparison runs to save disk space.
KEEP_PERMUTATION_LIFECYCLES: bool = True

# If True, delete OUTPUT_DIR before running. This prevents old permutation files
# from being mixed into a new run.
OVERWRITE_OUTPUT: bool = True

# Optional, mainly for simulation validation.
# Should point to simulation_truth_nodes.csv with columns such as:
# node_index, metabolite, truth_abundance, truth_topology_event, truth_any_event
TRUTH_FILE: Optional[str] = None


# ============================================================
# 1. Helpers
# ============================================================

def ensure_dir(path: str | Path) -> str:
    """Create a directory if it does not exist and return it as a string."""
    path = str(path)
    os.makedirs(path, exist_ok=True)
    return path


def now_string() -> str:
    """Timestamp string for run metadata."""
    return time.strftime("%Y%m%d_%H%M%S")


def safe_json_dump(obj: Dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as JSON with UTF-8 support."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def to_list_or_default(x: Optional[Sequence[str]], default: Sequence[str]) -> List[str]:
    """Convert Optional[Sequence[str]] to a list."""
    if x is None:
        return list(default)
    return list(x)


def find_original_lifecycle_file(original_dir: str, strategy: str = "younger_survives") -> str:
    """Find the original-label lifecycle file for a given persistence strategy."""
    candidate = os.path.join(original_dir, f"all_metabolite_lifecycles_{strategy}.csv")
    if not os.path.exists(candidate):
        raise FileNotFoundError(f"Cannot find original lifecycle file: {candidate}")
    return candidate


def score_detection(detected: Set[str], truth: Set[str], universe: Set[str]) -> Dict[str, float]:
    """Compute detection metrics against a ground-truth node set."""
    detected = set(detected)
    truth = set(truth)
    universe = set(universe)

    tp = len(detected & truth)
    fp = len(detected - truth)
    fn = len(truth - detected)
    tn = len(universe - detected - truth)

    if len(truth) == 0:
        precision = np.nan
        recall = np.nan
        f1 = np.nan
        jaccard = np.nan
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        jaccard = tp / len(detected | truth) if len(detected | truth) > 0 else 0.0

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "n_truth": len(truth),
        "n_detected": len(detected),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
        "fpr": fpr,
    }


# ============================================================
# 2. Original-label lightweight workflow
# ============================================================

def run_original_lightweight_workflow(
    csv_file: str,
    output_dir: str,
    control_label: str = "H",
    strategies: Optional[Sequence[str]] = None,
    top_n_percent: float = 1.0,
    network_method: str = "pearson",
    preprocess_log_transform: bool = True,
    preprocess_fill_missing: bool = True,
    preprocess_pseudo_value: str | float = "auto",
    preprocess_knn_neighbors: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the real iMATE workflow under original labels, but save only lifecycle.

    This replaces workflow.main_workflow() when a lightweight run is needed.
    """
    strategies = to_list_or_default(strategies, ["younger_survives"])

    original_dir = ensure_dir(os.path.join(output_dir, "original_lifecycle"))

    if verbose:
        print("\n" + "=" * 70)
        print("[Original workflow] Lightweight iMATE run")
        print("=" * 70)
        print(f"Input file: {csv_file}")
        print(f"Output dir: {original_dir}")
        print(f"Strategies: {strategies}")
        print(f"Top-N percent: {top_n_percent}")
        print(f"Network method: {network_method}")
        print(f"Preprocess log_transform: {preprocess_log_transform}")
        print(f"Preprocess fill_missing: {preprocess_fill_missing}")

    # 1. Load and preprocess.
    sample_names, labels, metabolite_data, _ = load_metabolomics_data(csv_file)
    labels = np.asarray(labels)
    processed_data = preprocess_metabolomics_data(
        metabolite_data,
        log_transform=preprocess_log_transform,
        fill_missing=preprocess_fill_missing,
        pseudo_value=preprocess_pseudo_value,
        knn_neighbors=preprocess_knn_neighbors,
    )

    # 2. Z-score and synchronize feature space.
    zscore_matrix, valid_metabolite_names = calculate_sample_zscore(
        processed_data,
        labels,
        control_label,
        return_valid_cols=True,
    )
    processed_data = processed_data.loc[:, valid_metabolite_names].copy()
    metabolite_names = valid_metabolite_names

    # 3. LIONESS single-sample networks.
    single_sample_networks = lioness_single_sample_networks(
        processed_data,
        labels,
        control_label,
        method=network_method,
        mode="control",
        verbose=verbose,
    )

    # Optional lightweight network statistics only.
    network_stats_df = get_network_statistics(single_sample_networks, sample_names, labels)
    network_stats_file = os.path.join(original_dir, "network_statistics.csv")
    network_stats_df.to_csv(network_stats_file, index=False)

    # 4. Top-N weighted networks. Do not save network matrices.
    weighted_networks, all_sorted_edges, network_stats = precompute_topn_networks(
        single_sample_networks,
        sample_names,
        metabolite_names,
        top_n_percent=top_n_percent,
        output_dir=None,
    )

    # 5. PH analysis. Do not save barcode/summary/intermediate files.
    results = analyze_all_samples_persistence(
        zscore_matrix=zscore_matrix,
        sample_names=sample_names,
        metabolite_names=metabolite_names,
        weighted_networks=weighted_networks,
        all_sorted_edges=all_sorted_edges,
        network_stats=network_stats,
        strategies=strategies,
        output_dir=None,
    )

    # 6. Save only lifecycle table.
    save_all_metabolite_lifecycles(
        results=results,
        sample_names=sample_names,
        labels=labels,
        output_dir=original_dir,
        perm_id=None,
    )

    return {
        "sample_names": sample_names,
        "labels": labels,
        "metabolite_names": metabolite_names,
        "processed_data": processed_data,
        "original_dir": original_dir,
        "network_stats_file": network_stats_file,
    }


# ============================================================
# 3. Single full-pipeline permutation
# ============================================================

def run_single_lightweight_permutation(
    sample_names: Sequence[str],
    processed_data: pd.DataFrame,
    permuted_labels: np.ndarray,
    perm_idx: int,
    permutation_lifecycle_dir: str,
    control_label: str = "H",
    strategies: Optional[Sequence[str]] = None,
    top_n_percent: float = 1.0,
    network_method: str = "pearson",
) -> Dict[str, int]:
    """
    One full-pipeline permutation.

    This mirrors permutation_test.py:
    label shuffle -> recompute Z-score -> feature sync -> rebuild LIONESS network
    -> rebuild Top-N network -> rerun PH -> save lifecycle.
    """
    strategies = to_list_or_default(strategies, ["younger_survives"])

    # 1. Recompute Z-score under permuted labels and synchronize features.
    zscore_matrix, valid_metabolite_names = calculate_sample_zscore(
        processed_data,
        permuted_labels,
        control_label,
        return_valid_cols=True,
    )
    processed_perm = processed_data.loc[:, valid_metabolite_names].copy()
    metabolite_names = valid_metabolite_names

    # 2. Rebuild single-sample networks under permuted labels.
    single_sample_networks = lioness_single_sample_networks(
        processed_perm,
        permuted_labels,
        control_label,
        method=network_method,
        mode="control",
        verbose=False,
    )

    # 3. Rebuild Top-N networks without saving matrix files.
    weighted_networks, all_sorted_edges, network_stats = precompute_topn_networks(
        single_sample_networks,
        sample_names,
        metabolite_names,
        top_n_percent=top_n_percent,
        output_dir=None,
    )

    # 4. Rerun PH.
    results = analyze_all_samples_persistence(
        zscore_matrix=zscore_matrix,
        sample_names=sample_names,
        metabolite_names=metabolite_names,
        weighted_networks=weighted_networks,
        all_sorted_edges=all_sorted_edges,
        network_stats=network_stats,
        strategies=strategies,
        output_dir=None,
    )

    # 5. Save only lifecycle table for this permutation.
    save_all_metabolite_lifecycles(
        results=results,
        sample_names=sample_names,
        labels=np.asarray(permuted_labels),
        output_dir=permutation_lifecycle_dir,
        perm_id=perm_idx,
    )

    return {
        "perm_idx": int(perm_idx),
        "n_features_after_trim": int(zscore_matrix.shape[1]),
        "n_group_control": int(np.sum(np.asarray(permuted_labels) == control_label)),
        "n_group_noncontrol": int(np.sum(np.asarray(permuted_labels) != control_label)),
    }


# ============================================================
# 4. Lightweight permutation workflow
# ============================================================

def run_lightweight_permutations(
    sample_names: Sequence[str],
    labels: np.ndarray,
    processed_data: pd.DataFrame,
    output_dir: str,
    n_permutations: int = 100,
    control_label: str = "H",
    strategies: Optional[Sequence[str]] = None,
    top_n_percent: float = 1.0,
    network_method: str = "pearson",
    random_seed: int = 42,
    save_every: int = 50,
    verbose: bool = True,
) -> Dict[str, str]:
    """Run lightweight full-pipeline permutations."""
    strategies = to_list_or_default(strategies, ["younger_survives"])

    permutation_dir = ensure_dir(os.path.join(output_dir, "permutation_test"))
    permutation_lifecycle_dir = ensure_dir(os.path.join(permutation_dir, "permutation_lifecycle"))

    rng = np.random.default_rng(random_seed)
    labels = np.asarray(labels)

    if verbose:
        print("\n" + "=" * 70)
        print("[Permutation workflow] Lightweight full-pipeline permutation")
        print("=" * 70)
        print(f"Permutation dir: {permutation_dir}")
        print(f"n_permutations: {n_permutations}")
        print(f"Top-N percent: {top_n_percent}")
        print(f"Network method: {network_method}")
        print(f"Strategies: {strategies}")

    records: List[Dict[str, int]] = []
    index_file = os.path.join(permutation_dir, "permutation_index.csv")

    for perm_idx in range(1, n_permutations + 1):
        if verbose and (perm_idx == 1 or perm_idx % save_every == 0 or perm_idx == n_permutations):
            print(f"  Permutation {perm_idx}/{n_permutations}")

        permuted_labels = rng.permutation(labels)

        rec = run_single_lightweight_permutation(
            sample_names=sample_names,
            processed_data=processed_data,
            permuted_labels=permuted_labels,
            perm_idx=perm_idx,
            permutation_lifecycle_dir=permutation_lifecycle_dir,
            control_label=control_label,
            strategies=strategies,
            top_n_percent=top_n_percent,
            network_method=network_method,
        )
        records.append(rec)

        if perm_idx == 1 or perm_idx % save_every == 0 or perm_idx == n_permutations:
            pd.DataFrame(records).to_csv(index_file, index=False)

    pd.DataFrame(records).to_csv(index_file, index=False)

    return {
        "permutation_dir": permutation_dir,
        "permutation_lifecycle_dir": permutation_lifecycle_dir,
        "permutation_index_file": index_file,
    }


# ============================================================
# 5. Distribution analysis
# ============================================================

def run_distribution_analysis(
    original_lifecycle_file: str,
    permutation_lifecycle_dir: str,
    output_dir: str,
    metrics: Optional[Sequence[str]] = None,
    disease_label: str = "C",
    healthy_label: str = "H",
    strategy: str = "younger_survives",
) -> Dict[str, Any]:
    """Run empirical permutation distribution analysis and BH-FDR."""
    metrics = to_list_or_default(
        metrics,
        ["zscore", "birth_edge_weight", "death_edge_weight", "persistence"],
    )

    distribution_dir = ensure_dir(os.path.join(output_dir, "distribution_analysis"))

    results = analyze_permutation_distribution(
        original_file=original_lifecycle_file,
        permutation_dir=permutation_lifecycle_dir,
        metrics=metrics,
        output_dir=distribution_dir,
        disease_label=disease_label,
        healthy_label=healthy_label,
        save_perm_diffs=False,
        strategy=strategy,
    )

    return {
        "distribution_dir": distribution_dir,
        "permutation_all_pvalues": os.path.join(distribution_dir, "permutation_all_pvalues.csv"),
        "permutation_distribution_summary": os.path.join(distribution_dir, "permutation_distribution_summary.csv"),
        "results": results,
    }


# ============================================================
# 6. Optional simulation truth evaluation
# ============================================================
def summarize_pvalue_minima(
    pvalues_file: str,
    output_dir: str,
    metrics: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """
    Summarize minimum raw p-values and FDR values for each metric.

    This diagnostic tells us whether:
    1. raw p-values are already weak -> simulation effect is weak or mismatched;
    2. raw p-values are strong but FDR is not -> permutation/FDR power is limiting.
    """
    if not os.path.exists(pvalues_file):
        return None

    metrics = to_list_or_default(
        metrics,
        ["zscore", "birth_edge_weight", "death_edge_weight", "persistence"],
    )

    df = pd.read_csv(pvalues_file, keep_default_na=False)
    if "node_name" not in df.columns:
        raise ValueError(f"node_name column not found in p-value table: {pvalues_file}")

    rows = []
    for metric in metrics:
        raw_col = f"{metric}_p_twotail"
        fdr_col = f"{metric}_p_twotail_fdr"
        sig_col = f"{metric}_sig_fdr_0.05"

        if raw_col not in df.columns:
            continue

        raw_p = pd.to_numeric(df[raw_col], errors="coerce")

        if fdr_col in df.columns:
            fdr = pd.to_numeric(df[fdr_col], errors="coerce")
        else:
            fdr = pd.Series(np.nan, index=df.index)

        min_raw_idx = raw_p.idxmin() if raw_p.notna().any() else None
        min_fdr_idx = fdr.idxmin() if fdr.notna().any() else None

        rows.append({
            "metric": metric,
            "n_nodes": int(raw_p.notna().sum()),

            "min_raw_p": float(raw_p.min(skipna=True)) if raw_p.notna().any() else np.nan,
            "min_raw_p_node": df.loc[min_raw_idx, "node_name"] if min_raw_idx is not None else np.nan,
            "n_raw_p_lt_0.05": int((raw_p < 0.05).sum()),
            "n_raw_p_lt_0.01": int((raw_p < 0.01).sum()),

            "min_fdr": float(fdr.min(skipna=True)) if fdr.notna().any() else np.nan,
            "min_fdr_node": df.loc[min_fdr_idx, "node_name"] if min_fdr_idx is not None else np.nan,
            "n_fdr_lt_0.05": int((fdr < 0.05).sum()) if fdr.notna().any() else 0,
            "n_fdr_lt_0.01": int((fdr < 0.01).sum()) if fdr.notna().any() else 0,

            "n_sig_fdr_0.05_flag": int(
                df[sig_col].astype(str).str.lower().isin(["true", "1"]).sum()
            ) if sig_col in df.columns else np.nan,
        })

    out_df = pd.DataFrame(rows)
    out_file = os.path.join(output_dir, "pvalue_min_summary.csv")
    out_df.to_csv(out_file, index=False)
    return out_file

def evaluate_against_truth(
    pvalues_file: str,
    truth_file: Optional[str],
    output_dir: str,
    fdr_alpha: float = 0.05,
    raw_p_alpha: float = 0.05,
) -> Optional[str]:
    """
    Evaluate detected nodes against simulation truth using both raw p and FDR.

    Expected truth file columns:
        metabolite
        truth_abundance
        truth_birth_event
        truth_death_event
        truth_topology_event
        truth_any_event

    Output:
        truth_evaluation.csv

    It includes two detection rules:
        detection_rule = raw_p_0.05
        detection_rule = fdr_0.05
    """
    if truth_file is None or not os.path.exists(truth_file):
        return None

    if not os.path.exists(pvalues_file):
        raise FileNotFoundError(f"Cannot find p-value table: {pvalues_file}")

    pval_df = pd.read_csv(pvalues_file, keep_default_na=False)
    truth_df = pd.read_csv(truth_file, keep_default_na=False)

    if "node_name" not in pval_df.columns:
        raise ValueError(f"node_name column not found in {pvalues_file}")
    if "metabolite" not in truth_df.columns:
        raise ValueError(f"metabolite column not found in {truth_file}")

    universe = set(truth_df["metabolite"].astype(str))

    def truth_set(col: str) -> Set[str]:
        if col not in truth_df.columns:
            return set()
        return set(
            truth_df.loc[
                truth_df[col].astype(str).str.lower().isin(["true", "1"]),
                "metabolite",
            ].astype(str)
        )

    def detected_by_metric(metric: str, rule: str) -> Set[str]:
        if rule == "raw_p":
            col = f"{metric}_p_twotail"
            if col not in pval_df.columns:
                return set()
            values = pd.to_numeric(pval_df[col], errors="coerce")
            return set(pval_df.loc[values < raw_p_alpha, "node_name"].astype(str))

        if rule == "fdr":
            col = f"{metric}_p_twotail_fdr"
            if col in pval_df.columns:
                values = pd.to_numeric(pval_df[col], errors="coerce")
                return set(pval_df.loc[values < fdr_alpha, "node_name"].astype(str))

            flag_col = f"{metric}_sig_fdr_0.05"
            if flag_col in pval_df.columns:
                return set(
                    pval_df.loc[
                        pval_df[flag_col].astype(str).str.lower().isin(["true", "1"]),
                        "node_name",
                    ].astype(str)
                )

            return set()

        raise ValueError(f"Unknown detection rule: {rule}")

    rows = []

    detection_rules = [
        (f"raw_p_{raw_p_alpha}", "raw_p"),
        (f"fdr_{fdr_alpha}", "fdr"),
    ]

    for rule_name, rule in detection_rules:
        detected_z = detected_by_metric("zscore", rule)
        detected_birth = detected_by_metric("birth_edge_weight", rule)
        detected_death = detected_by_metric("death_edge_weight", rule)
        detected_persistence = detected_by_metric("persistence", rule)

        detected_topology = detected_birth | detected_death | detected_persistence
        detected_combined = detected_z | detected_topology

        eval_plan = [
            # Main abundance validation
            (
                "Abundance",
                detected_z,
                "truth_abundance",
                truth_set("truth_abundance"),
            ),

            # Metric-specific topology validation
            (
                "Birth",
                detected_birth,
                "truth_birth_event",
                truth_set("truth_birth_event"),
            ),
            (
                "Death",
                detected_death,
                "truth_death_event",
                truth_set("truth_death_event"),
            ),

            # Persistence is retained as a secondary topology metric.
            # It is evaluated against the topology-event union because
            # Persistence = Birth - Death does not have an independent event truth here.
            (
                "Persistence",
                detected_persistence,
                "truth_topology_event",
                truth_set("truth_topology_event"),
            ),

            # Union-level topology validation
            (
                "Topology_union_Birth_Death_Persistence",
                detected_topology,
                "truth_topology_event",
                truth_set("truth_topology_event"),
            ),

            # Mixed scenario validation
            (
                "Combined_union_Abundance_Topology",
                detected_combined,
                "truth_any_event",
                truth_set("truth_any_event"),
            ),
        ]

        for feature_source, detected, truth_type, truth in eval_plan:
            rec = {
                "detection_rule": rule_name,
                "feature_source": feature_source,
                "truth_type": truth_type,
                "fdr_alpha": fdr_alpha,
                "raw_p_alpha": raw_p_alpha,
            }
            rec.update(score_detection(detected, truth, universe))
            rows.append(rec)

    eval_df = pd.DataFrame(rows)
    out_file = os.path.join(output_dir, "truth_evaluation.csv")
    eval_df.to_csv(out_file, index=False)
    return out_file


# ============================================================
# 7. One-click lightweight pipeline
# ============================================================

def run_lightweight_imate_pipeline(
    csv_file: str,
    output_dir: str,
    control_label: str = "H",
    disease_label: str = "C",
    strategies: Optional[Sequence[str]] = None,
    top_n_percent: float = 1.0,
    network_method: str = "pearson",
    n_permutations: int = 1000,
    random_seed: int = 42,
    save_every: int = 50,
    metrics: Optional[Sequence[str]] = None,
    truth_file: Optional[str] = None,
    keep_permutation_lifecycles: bool = True,
    overwrite_output: bool = True,
    preprocess_log_transform: bool = True,
    preprocess_fill_missing: bool = True,
    preprocess_pseudo_value: str | float = "auto",
    preprocess_knn_neighbors: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the complete lightweight iMATE pipeline."""
    strategies = to_list_or_default(strategies, ["younger_survives"])
    metrics = to_list_or_default(
        metrics,
        ["zscore", "birth_edge_weight", "death_edge_weight", "persistence"],
    )

    if overwrite_output and os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    output_dir = ensure_dir(output_dir)

    start_time = time.time()

    run_config = {
        "csv_file": csv_file,
        "output_dir": output_dir,
        "control_label": control_label,
        "disease_label": disease_label,
        "strategies": strategies,
        "top_n_percent": top_n_percent,
        "network_method": network_method,
        "n_permutations": n_permutations,
        "random_seed": random_seed,
        "save_every": save_every,
        "metrics": metrics,
        "truth_file": truth_file,
        "keep_permutation_lifecycles": keep_permutation_lifecycles,
        "overwrite_output": overwrite_output,
        "preprocess_log_transform": preprocess_log_transform,
        "preprocess_fill_missing": preprocess_fill_missing,
        "preprocess_pseudo_value": preprocess_pseudo_value,
        "preprocess_knn_neighbors": preprocess_knn_neighbors,
        "timestamp": now_string(),
    }
    safe_json_dump(run_config, os.path.join(output_dir, "run_config.json"))

    # 1. Original workflow.
    original = run_original_lightweight_workflow(
        csv_file=csv_file,
        output_dir=output_dir,
        control_label=control_label,
        strategies=strategies,
        top_n_percent=top_n_percent,
        network_method=network_method,
        preprocess_log_transform=preprocess_log_transform,
        preprocess_fill_missing=preprocess_fill_missing,
        preprocess_pseudo_value=preprocess_pseudo_value,
        preprocess_knn_neighbors=preprocess_knn_neighbors,
        verbose=verbose,
    )

    if len(strategies) != 1:
        raise ValueError(
            "This lightweight entry currently expects one strategy at a time. "
            f"Received strategies={strategies}. Run separate jobs for multiple strategies."
        )

    strategy = strategies[0]
    original_lifecycle_file = find_original_lifecycle_file(original["original_dir"], strategy=strategy)

    # 2. Full-pipeline permutations.
    perm = run_lightweight_permutations(
        sample_names=original["sample_names"],
        labels=original["labels"],
        processed_data=original["processed_data"],
        output_dir=output_dir,
        n_permutations=n_permutations,
        control_label=control_label,
        strategies=strategies,
        top_n_percent=top_n_percent,
        network_method=network_method,
        random_seed=random_seed,
        save_every=save_every,
        verbose=verbose,
    )

    # 3. Distribution analysis and BH-FDR.
    dist = run_distribution_analysis(
        original_lifecycle_file=original_lifecycle_file,
        permutation_lifecycle_dir=perm["permutation_lifecycle_dir"],
        output_dir=output_dir,
        metrics=metrics,
        disease_label=disease_label,
        healthy_label=control_label,
        strategy=strategy,
    )

    # 4. Diagnostic p-value summary.
    pvalue_min_summary_file = summarize_pvalue_minima(
        pvalues_file=dist["permutation_all_pvalues"],
        output_dir=output_dir,
        metrics=metrics,
    )

    # 5. Optional simulation truth evaluation.
    truth_eval_file = evaluate_against_truth(
        pvalues_file=dist["permutation_all_pvalues"],
        truth_file=truth_file,
        output_dir=output_dir,
        fdr_alpha=0.05,
        raw_p_alpha=0.05,
    )

    # 5. Optional cleanup.
    if not keep_permutation_lifecycles:
        shutil.rmtree(perm["permutation_lifecycle_dir"], ignore_errors=True)

    elapsed = time.time() - start_time
    summary = {
        "status": "OK",
        "elapsed_sec": elapsed,
        "output_dir": output_dir,
        "original_lifecycle_file": original_lifecycle_file,
        "permutation_index_file": perm["permutation_index_file"],
        "permutation_lifecycle_dir": perm["permutation_lifecycle_dir"] if keep_permutation_lifecycles else "DELETED_AFTER_DISTRIBUTION_ANALYSIS",
        "distribution_dir": dist["distribution_dir"],
        "permutation_all_pvalues": dist["permutation_all_pvalues"],
        "permutation_distribution_summary": dist["permutation_distribution_summary"],
        "pvalue_min_summary_file": pvalue_min_summary_file,
        "truth_evaluation_file": truth_eval_file,
    }
    safe_json_dump(summary, os.path.join(output_dir, "run_summary.json"))

    if verbose:
        print("\n" + "=" * 70)
        print("Lightweight iMATE pipeline finished.")
        print(f"Output dir: {output_dir}")
        print(f"Main p-value table: {dist['permutation_all_pvalues']}")
        if truth_eval_file:
            print(f"Truth evaluation: {truth_eval_file}")
        print("=" * 70)

    return summary


# ============================================================
# 8. Main
# ============================================================

if __name__ == "__main__":
    run_lightweight_imate_pipeline(
        csv_file=CSV_FILE,
        output_dir=OUTPUT_DIR,
        control_label=CONTROL_LABEL,
        disease_label=DISEASE_LABEL,
        strategies=STRATEGIES,
        top_n_percent=TOP_N_PERCENT,
        network_method=NETWORK_METHOD,
        n_permutations=N_PERMUTATIONS,
        random_seed=RANDOM_SEED,
        save_every=SAVE_EVERY,
        metrics=METRICS,
        truth_file=TRUTH_FILE,
        keep_permutation_lifecycles=KEEP_PERMUTATION_LIFECYCLES,
        overwrite_output=OVERWRITE_OUTPUT,
        preprocess_log_transform=PREPROCESS_LOG_TRANSFORM,
        preprocess_fill_missing=PREPROCESS_FILL_MISSING,
        preprocess_pseudo_value=PREPROCESS_PSEUDO_VALUE,
        preprocess_knn_neighbors=PREPROCESS_KNN_NEIGHBORS,
        verbose=True,
    )
