# -*- coding: utf-8 -*-
"""
make_order_randomization_inputs.py

Purpose
-------
Construct metabolite-order randomization input files for iMATE robustness analysis.

This script does NOT change abundance values, sample order, or group labels.
It only changes the order of metabolite columns. Each generated CSV can be used
as direct input to lightweight_imate_pipeline.py.

Recommended workflow
--------------------
1) Put this script in your project/script folder.
2) Set INPUT_CSV and NAME_MAPPING_XLSX below.
3) Run this script to generate:
   - order_000_original.csv
   - order_001_seed_*.csv, order_002_seed_*.csv, ...
   - per-run column mapping files
   - order_randomization_manifest.csv
4) Use lightweight_imate_pipeline.run_lightweight_imate_pipeline() to run
   each generated CSV.
5) Compare significant nodes after mapping by node_name/metabolite ID.

Author note
-----------
This is an input-order sensitivity analysis, not a biological perturbation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# User settings
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_CSV = str(PROJECT_DIR / "CRCdata" / "CRC_data.csv")
NAME_MAPPING_XLSX = str(PROJECT_DIR / "CRCdata" / "name_mapping.xlsx")   # optional; set to "" if not needed
OUTPUT_DIR = str(PROJECT_DIR / "results" / "order_randomization_inputs")

N_ORDER_RUNS = 50
BASE_SEED = 20260518

SAMPLE_COL = "Sample"
GROUP_COL = "Group"

# If None, features are inferred as all columns except SAMPLE_COL and GROUP_COL.
FEATURE_COLS: Optional[List[str]] = None

# Save an unchanged baseline file for convenience.
SAVE_ORIGINAL_ORDER = True

# ============================================================
# 0.1 Pipeline settings: run main iMATE pipeline automatically
# ============================================================

RUN_PIPELINE = True

# Folder containing lightweight_imate_pipeline.py and its dependent modules.
# If this script is placed in the same folder as lightweight_imate_pipeline.py,
# keep this as "."
PROJECT_CODE_DIR = str(PROJECT_DIR)

# Output folder for all pipeline runs.
PIPELINE_OUTPUT_ROOT = str(PROJECT_DIR / "results" / "order_randomization_pipeline_results")

PIPELINE_N_PERMUTATIONS = 1000     # test: 100; formal: 500 or 1000
PIPELINE_CONTROL_LABEL = "H"
PIPELINE_DISEASE_LABEL = "C"
PIPELINE_TOP_N_PERCENT = 1.0
PIPELINE_NETWORK_METHOD = "pearson"
PIPELINE_RANDOM_SEED = 42
PIPELINE_SAVE_EVERY = 50

# To save disk space, keep this False.
PIPELINE_KEEP_PERMUTATION_LIFECYCLES = False

# If True, each order_xxx output folder will be overwritten.
PIPELINE_OVERWRITE_OUTPUT = True

# ============================================================
# Helpers
# ============================================================

def infer_columns(
    df: pd.DataFrame,
    sample_col: str = "Sample",
    group_col: str = "Group",
    feature_cols: Optional[List[str]] = None,
) -> Tuple[List[str], str, str]:
    """Infer metabolite feature columns."""
    if sample_col not in df.columns:
        raise ValueError(f"Cannot find sample column: {sample_col}")
    if group_col not in df.columns:
        raise ValueError(f"Cannot find group column: {group_col}")

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in [sample_col, group_col]]
    else:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Some feature columns are missing from input CSV: {missing[:10]}")

    if len(feature_cols) < 2:
        raise ValueError("Need at least two metabolite feature columns.")

    return feature_cols, sample_col, group_col


def read_name_mapping(name_mapping_xlsx: str) -> Optional[pd.DataFrame]:
    """Read optional metabolite annotation table."""
    if not name_mapping_xlsx:
        return None

    path = Path(name_mapping_xlsx)
    if not path.exists():
        print(f"[Warning] Name mapping file not found, skip annotation: {path}")
        return None

    mapping = pd.read_excel(path)
    if "ID" not in mapping.columns:
        print("[Warning] Name mapping table has no 'ID' column, skip annotation.")
        return None

    keep_cols = [c for c in ["ID", "Metabolites", "Metabolites_name", "KEGGID"] if c in mapping.columns]
    mapping = mapping[keep_cols].copy()
    mapping["ID"] = mapping["ID"].astype(str)
    return mapping


def save_mapping_table(
    feature_cols: List[str],
    shuffled_cols: List[str],
    out_file: Path,
    run_id: int,
    seed: int,
    name_mapping: Optional[pd.DataFrame] = None,
) -> None:
    """Save original-to-shuffled column mapping."""
    rows = []
    original_position = {m: i for i, m in enumerate(feature_cols)}

    for new_pos, met in enumerate(shuffled_cols):
        rows.append({
            "run_id": run_id,
            "seed": seed,
            "permuted_position_0based": new_pos,
            "original_position_0based": original_position[met],
            "metabolite_id": met,
        })

    map_df = pd.DataFrame(rows)

    if name_mapping is not None:
        map_df = map_df.merge(
            name_mapping,
            left_on="metabolite_id",
            right_on="ID",
            how="left",
        )

    map_df.to_csv(out_file, index=False)


def build_one_order_file(
    df: pd.DataFrame,
    sample_col: str,
    group_col: str,
    shuffled_cols: List[str],
    out_csv: Path,
) -> None:
    """Save a CSV with metabolite columns in shuffled order."""
    out_df = df[[sample_col, group_col] + shuffled_cols].copy()
    out_df.to_csv(out_csv, index=False)

def resolve_path(path_like: str) -> str:
    """
    Resolve a path relative to this script file.

    This avoids path errors caused by running the script from a different
    working directory.
    """
    path = Path(path_like)

    if path.is_absolute():
        return str(path)

    script_dir = Path(__file__).resolve().parent
    return str((script_dir / path).resolve())

def make_order_randomization_inputs(
    input_csv: str,
    output_dir: str,
    name_mapping_xlsx: str = "",
    n_order_runs: int = 50,
    base_seed: int = 20260518,
    sample_col: str = "Sample",
    group_col: str = "Group",
    feature_cols: Optional[List[str]] = None,
    save_original_order: bool = True,
) -> pd.DataFrame:
    """Generate input CSVs with randomized metabolite column order."""
    input_csv = str(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    feature_cols, sample_col, group_col = infer_columns(
        df=df,
        sample_col=sample_col,
        group_col=group_col,
        feature_cols=feature_cols,
    )
    name_mapping = read_name_mapping(name_mapping_xlsx)

    manifest_rows = []

    # Save original-order baseline input.
    if save_original_order:
        original_csv = output_dir / "order_000_original.csv"
        original_map = output_dir / "order_000_original_column_mapping.csv"
        build_one_order_file(df, sample_col, group_col, feature_cols, original_csv)
        save_mapping_table(
            feature_cols=feature_cols,
            shuffled_cols=feature_cols,
            out_file=original_map,
            run_id=0,
            seed=base_seed,
            name_mapping=name_mapping,
        )
        manifest_rows.append({
            "run_id": 0,
            "seed": base_seed,
            "is_original_order": True,
            "input_csv": str(original_csv),
            "column_mapping_csv": str(original_map),
            "n_samples": int(df.shape[0]),
            "n_features": int(len(feature_cols)),
        })

    # Save randomized-order inputs.
    for run_id in range(1, n_order_runs + 1):
        seed = base_seed + run_id
        rng = np.random.default_rng(seed)

        shuffled_cols = list(rng.permutation(feature_cols))

        # Very unlikely, but avoid accidentally matching the original order.
        if shuffled_cols == feature_cols:
            shuffled_cols = shuffled_cols[::-1]

        out_csv = output_dir / f"order_{run_id:03d}_seed_{seed}.csv"
        out_map = output_dir / f"order_{run_id:03d}_seed_{seed}_column_mapping.csv"

        build_one_order_file(df, sample_col, group_col, shuffled_cols, out_csv)
        save_mapping_table(
            feature_cols=feature_cols,
            shuffled_cols=shuffled_cols,
            out_file=out_map,
            run_id=run_id,
            seed=seed,
            name_mapping=name_mapping,
        )

        manifest_rows.append({
            "run_id": run_id,
            "seed": seed,
            "is_original_order": False,
            "input_csv": str(out_csv),
            "column_mapping_csv": str(out_map),
            "n_samples": int(df.shape[0]),
            "n_features": int(len(feature_cols)),
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_file = output_dir / "order_randomization_manifest.csv"
    manifest.to_csv(manifest_file, index=False)

    config = {
        "input_csv": input_csv,
        "output_dir": str(output_dir),
        "name_mapping_xlsx": name_mapping_xlsx,
        "n_order_runs": n_order_runs,
        "base_seed": base_seed,
        "sample_col": sample_col,
        "group_col": group_col,
        "n_samples": int(df.shape[0]),
        "n_features": int(len(feature_cols)),
        "feature_cols_preview": feature_cols[:10],
        "manifest_file": str(manifest_file),
    }
    with open(output_dir / "order_randomization_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print("\nFinished constructing order-randomized input files.")
    print(f"Output directory: {output_dir}")
    print(f"Manifest: {manifest_file}")
    print(f"Number of generated randomized inputs: {n_order_runs}")
    print(f"Samples: {df.shape[0]}; features: {len(feature_cols)}")

    return manifest


# ============================================================
# Optional: run lightweight iMATE pipeline for generated inputs
# ============================================================

def run_pipeline_for_manifest(
    manifest_csv: str,
    project_code_dir: str,
    output_root: str,
    n_permutations: int = 1000,
    control_label: str = "H",
    disease_label: str = "C",
    top_n_percent: float = 1.0,
    network_method: str = "pearson",
    random_seed: int = 42,
    save_every: int = 50,
    keep_permutation_lifecycles: bool = False,
    overwrite_output: bool = True,
) -> pd.DataFrame:
    """
    Run lightweight_imate_pipeline for each generated input CSV.

    Put this script in your project environment where all required modules exist,
    or set project_code_dir to the folder containing lightweight_imate_pipeline.py
    and its dependencies.
    """
    import sys

    project_code_dir = str(project_code_dir)
    if project_code_dir not in sys.path:
        sys.path.insert(0, project_code_dir)

    from lightweight_imate_pipeline import run_lightweight_imate_pipeline

    manifest = pd.read_csv(manifest_csv)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    run_records = []
    for _, row in manifest.iterrows():
        run_id = int(row["run_id"])
        input_csv = str(row["input_csv"])

        case_output_dir = output_root / f"order_{run_id:03d}"
        print("\n" + "=" * 80)
        print(f"Running order-randomization pipeline: run_id={run_id}")
        print(f"Input CSV: {input_csv}")
        print(f"Output: {case_output_dir}")
        print("=" * 80)

        try:
            summary = run_lightweight_imate_pipeline(
                csv_file=input_csv,
                output_dir=str(case_output_dir),
                control_label=control_label,
                disease_label=disease_label,
                strategies=("younger_survives",),
                top_n_percent=top_n_percent,
                network_method=network_method,
                n_permutations=n_permutations,
                random_seed=random_seed,
                save_every=save_every,
                metrics=("zscore", "birth_edge_weight", "death_edge_weight", "persistence"),
                truth_file=None,
                keep_permutation_lifecycles=keep_permutation_lifecycles,
                overwrite_output=overwrite_output,
                verbose=True,
            )
            status = "OK"
            err = ""
        except Exception as e:
            summary = {}
            status = "ERROR"
            err = repr(e)

        rec = {
            "run_id": run_id,
            "input_csv": input_csv,
            "output_dir": str(case_output_dir),
            "status": status,
            "error_message": err,
        }
        rec.update({k: summary.get(k, "") for k in [
            "elapsed_sec",
            "original_lifecycle_file",
            "permutation_all_pvalues",
            "permutation_distribution_summary",
        ]})
        run_records.append(rec)

        pd.DataFrame(run_records).to_csv(output_root / "order_pipeline_run_status.csv", index=False)

    status_df = pd.DataFrame(run_records)
    status_df.to_csv(output_root / "order_pipeline_run_status.csv", index=False)
    return status_df

def main() -> None:
    """
    One-click execution.

    This function does two things automatically:
    1. Construct metabolite-order randomized input CSV files.
    2. Run lightweight_imate_pipeline.py for each generated input file.

    No command-line arguments are required.
    Modify only the parameters in Section 0.
    """

    # Resolve paths relative to this script.
    input_csv = resolve_path(INPUT_CSV)
    name_mapping_xlsx = resolve_path(NAME_MAPPING_XLSX) if NAME_MAPPING_XLSX else ""
    output_dir = resolve_path(OUTPUT_DIR)
    project_code_dir = resolve_path(PROJECT_CODE_DIR)
    pipeline_output_root = resolve_path(PIPELINE_OUTPUT_ROOT)

    print("\n" + "=" * 80)
    print("Order-randomization robustness analysis: one-click run")
    print("=" * 80)
    print(f"Input CSV: {input_csv}")
    print(f"Name mapping XLSX: {name_mapping_xlsx if name_mapping_xlsx else 'None'}")
    print(f"Order input output dir: {output_dir}")
    print(f"N order-randomized runs: {N_ORDER_RUNS}")
    print(f"Run pipeline: {RUN_PIPELINE}")
    if RUN_PIPELINE:
        print(f"Project code dir: {project_code_dir}")
        print(f"Pipeline output root: {pipeline_output_root}")
        print(f"Pipeline permutations: {PIPELINE_N_PERMUTATIONS}")
        print(f"Network method: {PIPELINE_NETWORK_METHOD}")
        print(f"Top-N percent: {PIPELINE_TOP_N_PERCENT}")
    print("=" * 80)

    # Step 1. Generate original-order and randomized-order input CSV files.
    make_order_randomization_inputs(
        input_csv=input_csv,
        output_dir=output_dir,
        name_mapping_xlsx=name_mapping_xlsx,
        n_order_runs=N_ORDER_RUNS,
        base_seed=BASE_SEED,
        sample_col=SAMPLE_COL,
        group_col=GROUP_COL,
        feature_cols=FEATURE_COLS,
        save_original_order=SAVE_ORIGINAL_ORDER,
    )

    manifest_csv = Path(output_dir) / "order_randomization_manifest.csv"

    # Step 2. Run the complete lightweight iMATE pipeline for each input CSV.
    if RUN_PIPELINE:
        print("\n" + "=" * 80)
        print("Start running lightweight iMATE pipeline for all order-randomized inputs")
        print("=" * 80)

        status_df = run_pipeline_for_manifest(
            manifest_csv=str(manifest_csv),
            project_code_dir=project_code_dir,
            output_root=pipeline_output_root,
            n_permutations=PIPELINE_N_PERMUTATIONS,
            control_label=PIPELINE_CONTROL_LABEL,
            disease_label=PIPELINE_DISEASE_LABEL,
            top_n_percent=PIPELINE_TOP_N_PERCENT,
            network_method=PIPELINE_NETWORK_METHOD,
            random_seed=PIPELINE_RANDOM_SEED,
            save_every=PIPELINE_SAVE_EVERY,
            keep_permutation_lifecycles=PIPELINE_KEEP_PERMUTATION_LIFECYCLES,
            overwrite_output=PIPELINE_OVERWRITE_OUTPUT,
        )

        status_file = Path(pipeline_output_root) / "order_pipeline_run_status.csv"

        print("\n" + "=" * 80)
        print("Finished order-randomization robustness analysis.")
        print(f"Pipeline status file: {status_file}")
        print(f"Number of runs: {len(status_df)}")
        print(f"Number of OK runs: {(status_df['status'] == 'OK').sum()}")
        print(f"Number of ERROR runs: {(status_df['status'] == 'ERROR').sum()}")
        print("=" * 80)

    else:
        print("\nFinished constructing order-randomized input files only.")
        print(f"Manifest: {manifest_csv}")
        print("RUN_PIPELINE is False, so the iMATE pipeline was not executed.")

if __name__ == "__main__":
    main()
