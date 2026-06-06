# -*- coding: utf-8 -*-
"""
summarize_order_randomization_results.py

Purpose
-------
Summarize metabolite-order randomization robustness results.

Input:
    order_randomization_pipeline_results/
        order_000/distribution_analysis/permutation_all_pvalues.csv
        order_001/distribution_analysis/permutation_all_pvalues.csv
        ...

Output:
    order_randomization_summary/
        1_order_run_jaccard_summary.csv
        2_order_run_jaccard_summary_compact.csv
        3_selection_frequency_by_metabolite.csv
        4_selection_frequency_summary.csv
        5_effect_size_correlation_summary.csv
        6_original_significant_nodes.csv
        7_order_randomization_report_text.txt
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Set, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ============================================================
# 0. User settings
# ============================================================

PIPELINE_OUTPUT_ROOT = r"../results/order_randomization_pipeline_results"
OUTPUT_DIR = r"../results/order_randomization_summary"

FDR_ALPHA = 0.05

METRICS = [
    "zscore",
    "birth_edge_weight",
    "death_edge_weight",
    "persistence",
]

UNION_METRICS = {
    "birth_death_union": ["birth_edge_weight", "death_edge_weight"],
    "topology_union": ["birth_edge_weight", "death_edge_weight", "persistence"],
    "all_union": ["zscore", "birth_edge_weight", "death_edge_weight", "persistence"],
}

NODE_COL_CANDIDATES = ["node_name", "metabolite", "metabolite_id", "ID"]

# Common possible effect-size column suffixes.
EFFECT_SUFFIX_CANDIDATES = [
    "observed_diff",
    "obs_diff",
    "mean_diff",
    "median_diff",
    "effect",
    "stat",
]


# ============================================================
# 1. Helpers
# ============================================================

def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    script_dir = Path(__file__).resolve().parent
    return (script_dir / path).resolve()


def find_node_col(df: pd.DataFrame) -> str:
    for c in NODE_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(
        f"Cannot find node column. Tried: {NODE_COL_CANDIDATES}. "
        f"Available columns: {list(df.columns)}"
    )


def find_fdr_col(df: pd.DataFrame, metric: str) -> Optional[str]:
    candidates = [
        f"{metric}_p_twotail_fdr",
        f"{metric}_fdr",
        f"{metric}_qvalue",
        f"{metric}_q_value",
        f"{metric}_adj_p",
        f"{metric}_p_adj",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_raw_p_col(df: pd.DataFrame, metric: str) -> Optional[str]:
    candidates = [
        f"{metric}_p_twotail",
        f"{metric}_pvalue",
        f"{metric}_p_value",
        f"{metric}_p",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_effect_col(df: pd.DataFrame, metric: str) -> Optional[str]:
    candidates = []
    for suffix in EFFECT_SUFFIX_CANDIDATES:
        candidates.append(f"{metric}_{suffix}")

    # Also search loosely.
    loose = [
        c for c in df.columns
        if c.startswith(metric)
        and any(s in c.lower() for s in ["diff", "effect", "stat"])
        and "p_" not in c.lower()
        and "fdr" not in c.lower()
    ]

    for c in candidates + loose:
        if c in df.columns:
            return c

    return None


def get_sig_set(df: pd.DataFrame, node_col: str, metric: str, fdr_alpha: float) -> Set[str]:
    fdr_col = find_fdr_col(df, metric)

    if fdr_col is not None:
        fdr = pd.to_numeric(df[fdr_col], errors="coerce")
        return set(df.loc[fdr < fdr_alpha, node_col].astype(str))

    # Fallback: use boolean flag if available.
    flag_candidates = [
        f"{metric}_sig_fdr_0.05",
        f"{metric}_sig",
        f"{metric}_significant",
    ]
    for c in flag_candidates:
        if c in df.columns:
            flag = df[c].astype(str).str.lower().isin(["true", "1", "yes"])
            return set(df.loc[flag, node_col].astype(str))

    raise ValueError(f"Cannot find FDR/significance column for metric: {metric}")


def jaccard(a: Set[str], b: Set[str]) -> float:
    a = set(a)
    b = set(b)
    union = a | b
    if len(union) == 0:
        return np.nan
    return len(a & b) / len(union)


def load_pvalue_tables(root: Path) -> Dict[int, pd.DataFrame]:
    tables = {}

    order_dirs = sorted(root.glob("order_*"))
    if not order_dirs:
        raise FileNotFoundError(f"No order_xxx folders found under: {root}")

    for order_dir in order_dirs:
        if not order_dir.is_dir():
            continue

        try:
            run_id = int(order_dir.name.split("_")[1])
        except Exception:
            continue

        pval_file = order_dir / "distribution_analysis" / "permutation_all_pvalues.csv"
        if not pval_file.exists():
            print(f"[Warning] Missing p-value file: {pval_file}")
            continue

        df = pd.read_csv(pval_file, keep_default_na=False)
        tables[run_id] = df

    if 0 not in tables:
        raise FileNotFoundError(
            "Cannot find baseline order_000/distribution_analysis/permutation_all_pvalues.csv"
        )

    return tables


def get_all_metric_sets(df: pd.DataFrame, node_col: str, fdr_alpha: float) -> Dict[str, Set[str]]:
    sets = {}

    for metric in METRICS:
        sets[metric] = get_sig_set(df, node_col, metric, fdr_alpha)

    for union_name, members in UNION_METRICS.items():
        union_set = set()
        for m in members:
            union_set |= sets[m]
        sets[union_name] = union_set

    return sets


# ============================================================
# 2. Jaccard summary
# ============================================================

def summarize_jaccard(
    tables: Dict[int, pd.DataFrame],
    output_dir: Path,
    fdr_alpha: float,
) -> pd.DataFrame:
    baseline = tables[0]
    node_col = find_node_col(baseline)
    baseline_sets = get_all_metric_sets(baseline, node_col, fdr_alpha)

    rows = []
    for run_id, df in sorted(tables.items()):
        node_col_run = find_node_col(df)
        run_sets = get_all_metric_sets(df, node_col_run, fdr_alpha)

        for metric_name, base_set in baseline_sets.items():
            run_set = run_sets[metric_name]

            rows.append({
                "run_id": run_id,
                "is_baseline": run_id == 0,
                "metric": metric_name,
                "n_sig_baseline": len(base_set),
                "n_sig_run": len(run_set),
                "n_intersection": len(base_set & run_set),
                "n_union": len(base_set | run_set),
                "jaccard_vs_baseline": jaccard(base_set, run_set),
            })

    out = pd.DataFrame(rows)
    out_file = output_dir / "1_order_run_jaccard_summary.csv"
    out.to_csv(out_file, index=False)

    compact = (
        out.loc[out["run_id"] != 0]
        .groupby("metric", as_index=False)
        .agg(
            n_runs=("run_id", "count"),
            baseline_n_sig=("n_sig_baseline", "first"),
            mean_n_sig_run=("n_sig_run", "mean"),
            sd_n_sig_run=("n_sig_run", "std"),
            mean_intersection=("n_intersection", "mean"),
            mean_jaccard=("jaccard_vs_baseline", "mean"),
            sd_jaccard=("jaccard_vs_baseline", "std"),
            min_jaccard=("jaccard_vs_baseline", "min"),
            max_jaccard=("jaccard_vs_baseline", "max"),
        )
    )

    compact_file = output_dir / "2_order_run_jaccard_summary_compact.csv"
    compact.to_csv(compact_file, index=False)

    return out


# ============================================================
# 3. Selection frequency
# ============================================================

def summarize_selection_frequency(
    tables: Dict[int, pd.DataFrame],
    output_dir: Path,
    fdr_alpha: float,
) -> pd.DataFrame:
    baseline = tables[0]
    node_col = find_node_col(baseline)

    all_nodes = sorted(set(baseline[node_col].astype(str)))
    randomized_run_ids = [rid for rid in sorted(tables.keys()) if rid != 0]
    n_randomized = len(randomized_run_ids)

    baseline_sets = get_all_metric_sets(baseline, node_col, fdr_alpha)

    rows = []
    for node in all_nodes:
        rec = {"node_name": node}

        for metric in list(METRICS) + list(UNION_METRICS.keys()):
            rec[f"{metric}_sig_baseline"] = node in baseline_sets[metric]

            count = 0
            for rid in randomized_run_ids:
                df = tables[rid]
                node_col_run = find_node_col(df)
                run_sets = get_all_metric_sets(df, node_col_run, fdr_alpha)
                if node in run_sets[metric]:
                    count += 1

            rec[f"{metric}_selection_count"] = count
            rec[f"{metric}_selection_frequency"] = count / n_randomized if n_randomized > 0 else np.nan

        rows.append(rec)

    out = pd.DataFrame(rows)
    out_file = output_dir / "3_selection_frequency_by_metabolite.csv"
    out.to_csv(out_file, index=False)

    # Summary only for baseline-significant nodes.
    summary_rows = []
    for metric in list(METRICS) + list(UNION_METRICS.keys()):
        base_col = f"{metric}_sig_baseline"
        freq_col = f"{metric}_selection_frequency"

        subset = out.loc[out[base_col] == True].copy()

        if subset.empty:
            summary_rows.append({
                "metric": metric,
                "n_baseline_sig": 0,
                "mean_selection_frequency": np.nan,
                "median_selection_frequency": np.nan,
                "min_selection_frequency": np.nan,
                "n_freq_ge_0.90": 0,
                "prop_freq_ge_0.90": np.nan,
                "n_freq_ge_0.80": 0,
                "prop_freq_ge_0.80": np.nan,
            })
        else:
            freq = pd.to_numeric(subset[freq_col], errors="coerce")
            summary_rows.append({
                "metric": metric,
                "n_baseline_sig": int(subset.shape[0]),
                "mean_selection_frequency": float(freq.mean()),
                "median_selection_frequency": float(freq.median()),
                "min_selection_frequency": float(freq.min()),
                "n_freq_ge_0.90": int((freq >= 0.90).sum()),
                "prop_freq_ge_0.90": float((freq >= 0.90).mean()),
                "n_freq_ge_0.80": int((freq >= 0.80).sum()),
                "prop_freq_ge_0.80": float((freq >= 0.80).mean()),
            })

    summary = pd.DataFrame(summary_rows)
    summary_file = output_dir / "4_selection_frequency_summary.csv"
    summary.to_csv(summary_file, index=False)

    return out


# ============================================================
# 4. Effect-size correlation
# ============================================================

def summarize_effect_size_correlation(
    tables: Dict[int, pd.DataFrame],
    output_dir: Path,
) -> pd.DataFrame:
    baseline = tables[0]
    node_col = find_node_col(baseline)

    rows = []

    for metric in METRICS:
        base_effect_col = find_effect_col(baseline, metric)
        base_fdr_col = find_fdr_col(baseline, metric)
        base_p_col = find_raw_p_col(baseline, metric)

        for run_id, df in sorted(tables.items()):
            if run_id == 0:
                continue

            node_col_run = find_node_col(df)

            merged = baseline[[node_col]].copy()
            merged = merged.rename(columns={node_col: "node_name"})

            # Add baseline columns.
            if base_effect_col is not None:
                merged = merged.merge(
                    baseline[[node_col, base_effect_col]].rename(
                        columns={node_col: "node_name", base_effect_col: "baseline_effect"}
                    ),
                    on="node_name",
                    how="left",
                )

            if base_fdr_col is not None:
                merged = merged.merge(
                    baseline[[node_col, base_fdr_col]].rename(
                        columns={node_col: "node_name", base_fdr_col: "baseline_fdr"}
                    ),
                    on="node_name",
                    how="left",
                )

            if base_p_col is not None:
                merged = merged.merge(
                    baseline[[node_col, base_p_col]].rename(
                        columns={node_col: "node_name", base_p_col: "baseline_p"}
                    ),
                    on="node_name",
                    how="left",
                )

            # Add run columns.
            run_effect_col = find_effect_col(df, metric)
            run_fdr_col = find_fdr_col(df, metric)
            run_p_col = find_raw_p_col(df, metric)

            if run_effect_col is not None:
                merged = merged.merge(
                    df[[node_col_run, run_effect_col]].rename(
                        columns={node_col_run: "node_name", run_effect_col: "run_effect"}
                    ),
                    on="node_name",
                    how="left",
                )

            if run_fdr_col is not None:
                merged = merged.merge(
                    df[[node_col_run, run_fdr_col]].rename(
                        columns={node_col_run: "node_name", run_fdr_col: "run_fdr"}
                    ),
                    on="node_name",
                    how="left",
                )

            if run_p_col is not None:
                merged = merged.merge(
                    df[[node_col_run, run_p_col]].rename(
                        columns={node_col_run: "node_name", run_p_col: "run_p"}
                    ),
                    on="node_name",
                    how="left",
                )

            rec = {
                "run_id": run_id,
                "metric": metric,
                "effect_col_found": base_effect_col is not None and run_effect_col is not None,
                "fdr_col_found": base_fdr_col is not None and run_fdr_col is not None,
                "p_col_found": base_p_col is not None and run_p_col is not None,
            }

            if "baseline_effect" in merged.columns and "run_effect" in merged.columns:
                x = pd.to_numeric(merged["baseline_effect"], errors="coerce")
                y = pd.to_numeric(merged["run_effect"], errors="coerce")
                mask = x.notna() & y.notna()
                if mask.sum() >= 3:
                    rho, pval = spearmanr(x[mask], y[mask])
                else:
                    rho, pval = np.nan, np.nan
                rec["effect_spearman_rho"] = rho
                rec["effect_spearman_p"] = pval
            else:
                rec["effect_spearman_rho"] = np.nan
                rec["effect_spearman_p"] = np.nan

            if "baseline_fdr" in merged.columns and "run_fdr" in merged.columns:
                x = pd.to_numeric(merged["baseline_fdr"], errors="coerce")
                y = pd.to_numeric(merged["run_fdr"], errors="coerce")
                mask = x.notna() & y.notna()
                if mask.sum() >= 3:
                    rho, pval = spearmanr(x[mask], y[mask])
                else:
                    rho, pval = np.nan, np.nan
                rec["fdr_spearman_rho"] = rho
                rec["fdr_spearman_p"] = pval
            else:
                rec["fdr_spearman_rho"] = np.nan
                rec["fdr_spearman_p"] = np.nan

            if "baseline_p" in merged.columns and "run_p" in merged.columns:
                x = pd.to_numeric(merged["baseline_p"], errors="coerce")
                y = pd.to_numeric(merged["run_p"], errors="coerce")
                mask = x.notna() & y.notna()
                if mask.sum() >= 3:
                    rho, pval = spearmanr(x[mask], y[mask])
                else:
                    rho, pval = np.nan, np.nan
                rec["raw_p_spearman_rho"] = rho
                rec["raw_p_spearman_p"] = pval
            else:
                rec["raw_p_spearman_rho"] = np.nan
                rec["raw_p_spearman_p"] = np.nan

            rows.append(rec)

    out = pd.DataFrame(rows)
    out_file = output_dir / "5_effect_size_correlation_summary.csv"
    out.to_csv(out_file, index=False)

    compact = (
        out.groupby("metric", as_index=False)
        .agg(
            n_runs=("run_id", "count"),
            mean_effect_rho=("effect_spearman_rho", "mean"),
            sd_effect_rho=("effect_spearman_rho", "std"),
            mean_fdr_rho=("fdr_spearman_rho", "mean"),
            sd_fdr_rho=("fdr_spearman_rho", "std"),
            mean_raw_p_rho=("raw_p_spearman_rho", "mean"),
            sd_raw_p_rho=("raw_p_spearman_rho", "std"),
        )
    )

    compact.to_csv(output_dir / "5b_effect_size_correlation_compact.csv", index=False)

    return out


# ============================================================
# 5. Original significant nodes
# ============================================================

def save_original_significant_nodes(
    tables: Dict[int, pd.DataFrame],
    output_dir: Path,
    fdr_alpha: float,
) -> pd.DataFrame:
    baseline = tables[0]
    node_col = find_node_col(baseline)

    rows = []
    for metric in METRICS:
        sig = get_sig_set(baseline, node_col, metric, fdr_alpha)
        for node in sorted(sig):
            rows.append({
                "metric": metric,
                "node_name": node,
            })

    # Add unions.
    baseline_sets = get_all_metric_sets(baseline, node_col, fdr_alpha)
    for metric in UNION_METRICS:
        for node in sorted(baseline_sets[metric]):
            rows.append({
                "metric": metric,
                "node_name": node,
            })

    out = pd.DataFrame(rows)
    out_file = output_dir / "6_original_significant_nodes.csv"
    out.to_csv(out_file, index=False)
    return out


# ============================================================
# 6. Report text
# ============================================================

def write_report_text(output_dir: Path) -> None:
    jaccard_file = output_dir / "2_order_run_jaccard_summary_compact.csv"
    selection_file = output_dir / "4_selection_frequency_summary.csv"
    corr_file = output_dir / "5b_effect_size_correlation_compact.csv"

    lines = []
    lines.append("Order-randomization robustness summary")
    lines.append("=" * 60)
    lines.append("")

    if jaccard_file.exists():
        jdf = pd.read_csv(jaccard_file)
        lines.append("[Jaccard similarity versus original-order analysis]")
        for _, r in jdf.iterrows():
            lines.append(
                f"{r['metric']}: baseline n={int(r['baseline_n_sig'])}, "
                f"mean Jaccard={r['mean_jaccard']:.3f} ± {r['sd_jaccard']:.3f}, "
                f"range={r['min_jaccard']:.3f}–{r['max_jaccard']:.3f}"
            )
        lines.append("")

    if selection_file.exists():
        sdf = pd.read_csv(selection_file)
        lines.append("[Selection frequency among original significant nodes]")
        for _, r in sdf.iterrows():
            if int(r["n_baseline_sig"]) == 0:
                lines.append(f"{r['metric']}: no original significant nodes.")
            else:
                lines.append(
                    f"{r['metric']}: n={int(r['n_baseline_sig'])}, "
                    f"mean frequency={r['mean_selection_frequency']:.3f}, "
                    f"median={r['median_selection_frequency']:.3f}, "
                    f"proportion ≥0.90={r['prop_freq_ge_0.90']:.3f}"
                )
        lines.append("")

    if corr_file.exists():
        cdf = pd.read_csv(corr_file)
        lines.append("[Spearman correlation of node-level statistics]")
        for _, r in cdf.iterrows():
            effect = r.get("mean_effect_rho", np.nan)
            fdr = r.get("mean_fdr_rho", np.nan)
            rawp = r.get("mean_raw_p_rho", np.nan)
            lines.append(
                f"{r['metric']}: effect rho={effect:.3f}, "
                f"FDR rho={fdr:.3f}, raw-p rho={rawp:.3f}"
            )
        lines.append("")

    report_file = output_dir / "7_order_randomization_report_text.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# 7. Main
# ============================================================

def main() -> None:
    root = resolve_path(PIPELINE_OUTPUT_ROOT)
    output_dir = resolve_path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("Summarizing order-randomization robustness results")
    print("=" * 80)
    print(f"Pipeline output root: {root}")
    print(f"Summary output dir: {output_dir}")
    print(f"FDR alpha: {FDR_ALPHA}")
    print("=" * 80)

    tables = load_pvalue_tables(root)
    print(f"Loaded {len(tables)} order runs.")
    print(f"Run IDs: {sorted(tables.keys())[:10]} ... {sorted(tables.keys())[-5:]}")

    summarize_jaccard(tables, output_dir, FDR_ALPHA)
    summarize_selection_frequency(tables, output_dir, FDR_ALPHA)
    summarize_effect_size_correlation(tables, output_dir)
    save_original_significant_nodes(tables, output_dir, FDR_ALPHA)
    write_report_text(output_dir)

    print("\nFinished summarizing order-randomization robustness results.")
    print(f"Output dir: {output_dir}")
    print("Main files:")
    print("  1_order_run_jaccard_summary.csv")
    print("  2_order_run_jaccard_summary_compact.csv")
    print("  3_selection_frequency_by_metabolite.csv")
    print("  4_selection_frequency_summary.csv")
    print("  5_effect_size_correlation_summary.csv")
    print("  5b_effect_size_correlation_compact.csv")
    print("  6_original_significant_nodes.csv")
    print("  7_order_randomization_report_text.txt")


if __name__ == "__main__":
    main()