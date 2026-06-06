# -*- coding: utf-8 -*-
"""
Downstream feature-set validation for iMATE
===========================================

Purpose
-------
This script does NOT develop a diagnostic CRC classifier.
It uses simple classifiers as a downstream validation assay to test whether
metabolites selected by topology-derived criteria contain complementary
CRC-related information relative to abundance-derived metabolites.

Design
------
1. Classification input is the same abundance/concentration matrix.
2. Three predefined metabolite sets are compared:
   - Abundance-derived: zscore sheet
   - Topology-derived: birth_edge_weight ∪ death_edge_weight ∪ persistence
   - Feature union: Abundance-derived ∪ Topology-derived
3. Missing-value imputation, scaling, model tuning, and fitting are performed
   inside the cross-validation loop to avoid preprocessing/tuning leakage.
4. Feature sets are fixed from the upstream iMATE analysis. Therefore, results
   should be interpreted as feature-set complementarity validation, not as an
   unbiased prospective diagnostic model evaluation.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")


# ============================================================
# 1. User configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "CRCdata" / "CRC_data.csv"
SIG_XLSX = PROJECT_DIR / "results" / "CRC" / "significant_Met" / "significant_metabolites_annotated.xlsx"

OUT_DIR = Path(
    PROJECT_DIR / "results" / "CRC" / "ML_classification"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHEET_ABUNDANCE = "zscore"
SHEET_BIRTH = "birth_edge_weight"
SHEET_DEATH = "death_edge_weight"
SHEET_PERSISTENCE = "persistence"

METABOLITE_COLUMN_CANDIDATES = [
    "node_name",
    "Met_ID",
    "metabolite",
    "Metabolite",
    "name",
    "Name",
    "feature",
    "Feature",
]

GROUP_COLUMN_CANDIDATES = ["Group", "Label", "group", "label", "Class", "class"]

RANDOM_STATE = 42
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 4
N_JOBS = -1

USE_INNER_GRID_SEARCH = True


# ============================================================
# 2. Helper functions
# ============================================================

def find_first_existing_column(df: pd.DataFrame, candidates: Iterable[str], context: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"No valid {context} column found. Tried: {list(candidates)}. "
        f"Available columns: {list(df.columns)}"
    )


def read_metabolite_sheet(xlsx_path: Path, sheet_name: str) -> List[str]:
    try:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    except ValueError:
        print(f"[Warning] Sheet not found: {sheet_name}. Treated as empty.")
        return []

    if df.empty:
        print(f"[Info] Sheet is empty: {sheet_name}.")
        return []

    met_col = find_first_existing_column(
        df,
        METABOLITE_COLUMN_CANDIDATES,
        f"metabolite column in sheet {sheet_name}",
    )

    mets = (
        df[met_col]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", np.nan)
        .dropna()
        .drop_duplicates()
        .tolist()
    )
    return mets


def unique_sorted(items: Iterable[str]) -> List[str]:
    return sorted(
        set(
            [
                str(x).strip()
                for x in items
                if pd.notna(x) and str(x).strip() != ""
            ]
        )
    )


def normalize_group_labels(y_raw: pd.Series) -> pd.Series:
    """
    Encode CRC/Cancer as 1 and Healthy/Control as 0.
    """
    y_str = y_raw.astype(str).str.strip()

    mapping = {}
    for val in sorted(y_str.unique()):
        v = val.lower()

        if v in {"c", "crc", "cancer", "case", "tumor", "tumour", "1"}:
            mapping[val] = 1
        elif v in {"h", "healthy", "control", "normal", "n", "0"}:
            mapping[val] = 0
        else:
            raise ValueError(
                f"Unrecognized group label: {val!r}. "
                "Please map it manually in normalize_group_labels()."
            )

    return y_str.map(mapping).astype(int)


def filter_available_metabolites(
    data: pd.DataFrame,
    metabolites: List[str],
    set_name: str,
) -> List[str]:
    available = [m for m in metabolites if m in data.columns]
    missing = sorted(set(metabolites) - set(available))

    print(f"\n[{set_name}] requested metabolites: {len(metabolites)}")
    print(f"[{set_name}] available in abundance matrix: {len(available)}")

    if missing:
        print(f"[{set_name}] missing metabolites ignored: {len(missing)}")
        print("  First missing examples:", missing[:10])

    if len(available) == 0:
        raise ValueError(f"No available metabolites for feature set: {set_name}")

    return available


def get_score_for_auc(estimator: Pipeline, X_test: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X_test)[:, 1]

    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X_test)

    return estimator.predict(X_test)


def make_models_and_grids() -> Dict[str, Tuple[Pipeline, Dict[str, list]]]:
    common_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]

    models = {
        "Logistic Regression": (
            Pipeline(
                common_steps
                + [
                    (
                        "model",
                        LogisticRegression(
                            solver="liblinear",
                            max_iter=5000,
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
            {
                "model__C": [0.01, 0.1, 1, 10, 100],
                "model__penalty": ["l1", "l2"],
                "model__class_weight": [None, "balanced"],
            },
        ),

        "Random Forest": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            n_jobs=N_JOBS,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [300, 500],
                "model__max_depth": [None, 3, 5, 8],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", "log2", None],
                "model__class_weight": [None, "balanced"],
            },
        ),

        "SVM": (
            Pipeline(
                common_steps
                + [
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            probability=False,
                            random_state=RANDOM_STATE,
                        ),
                    )
                ]
            ),
            {
                "model__C": [0.01, 0.1, 1, 10, 100],
                "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "model__class_weight": [None, "balanced"],
            },
        ),
    }

    return models


def evaluate_one_feature_set(
    X: pd.DataFrame,
    y: pd.Series,
    feature_set_name: str,
    models_and_grids: Dict[str, Tuple[Pipeline, Dict[str, list]]],
) -> pd.DataFrame:

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    inner_cv = StratifiedKFold(
        n_splits=N_INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []

    for model_name, (pipe, grid) in models_and_grids.items():
        print(f"\nEvaluating: {feature_set_name} | {model_name}")

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            if USE_INNER_GRID_SEARCH:
                search = GridSearchCV(
                    estimator=clone(pipe),
                    param_grid=grid,
                    scoring="roc_auc",
                    cv=inner_cv,
                    n_jobs=N_JOBS,
                    refit=True,
                    verbose=0,
                )

                search.fit(X_train, y_train)

                best_estimator = search.best_estimator_
                best_params = search.best_params_
                inner_best_auc = search.best_score_

            else:
                best_estimator = clone(pipe)
                best_estimator.fit(X_train, y_train)
                best_params = {}
                inner_best_auc = np.nan

            y_pred = best_estimator.predict(X_test)
            y_score = get_score_for_auc(best_estimator, X_test)

            row = {
                "Feature set": feature_set_name,
                "Model": model_name,
                "Fold": fold_idx,
                "n_features": X.shape[1],
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
                "Recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
                "F1 score": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_score),
                "Inner best ROC-AUC": inner_best_auc,
                "Best params": str(best_params),
            }

            rows.append(row)

            print(
                f"  fold {fold_idx}: "
                f"AUC={row['ROC-AUC']:.3f}, "
                f"Acc={row['Accuracy']:.3f}, "
                f"F1={row['F1 score']:.3f}"
            )

    return pd.DataFrame(rows)


def summarize_fold_results(fold_df: pd.DataFrame):
    metric_cols = ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"]

    summary = (
        fold_df.groupby(["Feature set", "Model"])
        .agg(
            n_features=("n_features", "first"),
            **{f"{m}_mean": (m, "mean") for m in metric_cols},
            **{f"{m}_sd": (m, "std") for m in metric_cols},
        )
        .reset_index()
    )

    formatted = summary[["Feature set", "Model", "n_features"]].copy()

    for m in metric_cols:
        formatted[m] = summary.apply(
            lambda r: f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_sd']:.3f}",
            axis=1,
        )

    return summary, formatted


def plot_auc_bare(summary: pd.DataFrame, out_dir: Path) -> None:
    rcParams["font.family"] = "Times New Roman"
    rcParams["font.size"] = 12
    rcParams["axes.linewidth"] = 0.8
    rcParams["xtick.major.width"] = 0.8
    rcParams["ytick.major.width"] = 0.8
    rcParams["pdf.fonttype"] = 42
    rcParams["ps.fonttype"] = 42

    show_axis_labels = False
    show_xtick_labels = True
    show_ytick_labels = True
    show_legend = True
    show_value_labels = False
    show_grid = True

    models = ["Logistic Regression", "Random Forest", "SVM"]
    feature_sets = ["Abundance-derived", "Topology-derived", "Feature union"]

    feature_set_labels = {
        "Abundance-derived": "Abundance",
        "Topology-derived": "Topology",
        "Feature union": "Union",
    }

    feature_set_colors = {
        "Abundance-derived": "#F6BA98",
        "Topology-derived": "#92CEBA",
        "Feature union": "#FCEFCA",
    }

    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=300)

    x = np.arange(len(models))
    bar_width = 0.22
    offsets = [-bar_width, 0, bar_width]

    for i, fs in enumerate(feature_sets):
        sub = summary[summary["Feature set"] == fs].copy()
        sub = sub.set_index("Model").reindex(models).reset_index()

        for j, model in enumerate(models):
            row = sub[sub["Model"] == model]

            if row.empty or pd.isna(row["ROC-AUC_mean"].values[0]):
                continue

            auc_mean = row["ROC-AUC_mean"].values[0]
            auc_sd = row["ROC-AUC_sd"].values[0]
            pos = x[j] + offsets[i]

            ax.bar(
                pos,
                auc_mean,
                width=bar_width,
                color=feature_set_colors[fs],
                edgecolor="#333333",
                linewidth=0.7,
                alpha=0.9,
                label=feature_set_labels[fs] if j == 0 else None,
            )

            ax.errorbar(
                pos,
                auc_mean,
                yerr=auc_sd,
                fmt="none",
                ecolor="#333333",
                elinewidth=0.8,
                capsize=2.2,
                capthick=0.8,
                zorder=3,
            )

            if show_value_labels:
                ax.text(
                    pos,
                    auc_mean + auc_sd + 0.003,
                    f"{auc_mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

    if show_axis_labels:
        ax.set_xlabel("Model")
        ax.set_ylabel("ROC-AUC")
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")

    ax.set_xticks(x)

    if show_xtick_labels:
        ax.set_xticklabels(["LR", "RF", "SVM"], fontsize=12)
    else:
        ax.set_xticklabels([])

    auc_min = float(summary["ROC-AUC_mean"].min())
    y_min = max(0.50, np.floor((auc_min - 0.05) * 20) / 20)
    ax.set_ylim(y_min, 1.00)

    ax.tick_params(axis="both", labelsize=12, length=3, width=0.8)

    if not show_ytick_labels:
        ax.tick_params(axis="y", labelleft=False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    if show_grid:
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.18)
    else:
        ax.grid(False)

    ax.set_axisbelow(True)

    if show_legend:
        ax.legend(frameon=False, fontsize=9, loc="lower right")

    fig.tight_layout()

    fig.savefig(
        out_dir / "auc_comparison_bare.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        out_dir / "auc_comparison_bare.pdf",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


# ============================================================
# 3. Main
# ============================================================

def main() -> None:
    print("=" * 80)
    print("Downstream validation of abundance-derived and topology-derived metabolite sets")
    print("=" * 80)
    print("This is a feature-set complementarity analysis, not diagnostic model development.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH.resolve()}")

    if not SIG_XLSX.exists():
        raise FileNotFoundError(f"Significant-metabolite file not found: {SIG_XLSX.resolve()}")

    data = pd.read_csv(DATA_PATH, index_col=0)

    print(f"\nLoaded abundance matrix: {DATA_PATH}")
    print(f"Data shape: {data.shape}")

    group_col = find_first_existing_column(data, GROUP_COLUMN_CANDIDATES, "group label")
    print(f"Group column: {group_col}")

    y = normalize_group_labels(data[group_col])

    print("Group counts after encoding, 0=Healthy/control, 1=CRC/case:")
    print(y.value_counts().sort_index())

    abundance_mets = read_metabolite_sheet(SIG_XLSX, SHEET_ABUNDANCE)
    birth_mets = read_metabolite_sheet(SIG_XLSX, SHEET_BIRTH)
    death_mets = read_metabolite_sheet(SIG_XLSX, SHEET_DEATH)
    persistence_mets = read_metabolite_sheet(SIG_XLSX, SHEET_PERSISTENCE)

    abundance_mets = unique_sorted(abundance_mets)
    topology_mets = unique_sorted(birth_mets + death_mets + persistence_mets)
    union_mets = unique_sorted(abundance_mets + topology_mets)

    feature_sets_requested = {
        "Abundance-derived": abundance_mets,
        "Topology-derived": topology_mets,
        "Feature union": union_mets,
    }

    feature_sets_available = {
        name: filter_available_metabolites(data, mets, name)
        for name, mets in feature_sets_requested.items()
    }

    feature_summary_rows = []

    for name, mets in feature_sets_available.items():
        feature_summary_rows.append(
            {
                "Feature set": name,
                "Requested n": len(feature_sets_requested[name]),
                "Available n": len(mets),
                "Metabolites": "; ".join(mets),
            }
        )

    feature_summary = pd.DataFrame(feature_summary_rows)

    feature_summary.to_csv(
        OUT_DIR / "feature_set_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with pd.ExcelWriter(OUT_DIR / "used_feature_lists.xlsx") as writer:
        for name, mets in feature_sets_available.items():
            pd.DataFrame({"metabolite": mets}).to_excel(
                writer,
                sheet_name=name[:31],
                index=False,
            )

    print("\nFeature-set summary:")
    print(feature_summary[["Feature set", "Requested n", "Available n"]].to_string(index=False))

    models_and_grids = make_models_and_grids()

    all_fold_results = []

    for feature_set_name, mets in feature_sets_available.items():
        X = data[mets].copy()

        fold_df = evaluate_one_feature_set(
            X,
            y,
            feature_set_name,
            models_and_grids,
        )

        all_fold_results.append(fold_df)

    fold_results = pd.concat(all_fold_results, ignore_index=True)

    summary, formatted = summarize_fold_results(fold_results)

    fold_results.to_csv(
        OUT_DIR / "classification_fold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT_DIR / "classification_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    formatted.to_csv(
        OUT_DIR / "classification_summary_formatted.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 80)
    print("Formatted summary for SI/table")
    print("=" * 80)
    print(formatted.to_string(index=False))

    plot_auc_bare(summary, OUT_DIR)

    print("\nSaved outputs:")

    for p in [
        OUT_DIR / "feature_set_summary.csv",
        OUT_DIR / "used_feature_lists.xlsx",
        OUT_DIR / "classification_fold_results.csv",
        OUT_DIR / "classification_summary.csv",
        OUT_DIR / "classification_summary_formatted.csv",
        OUT_DIR / "auc_comparison_bare.png",
        OUT_DIR / "auc_comparison_bare.pdf",
    ]:
        print(" -", p)

    print("\nInterpretation reminder:")
    print(
        "These results compare predefined metabolite sets on the same abundance matrix. "
        "They support downstream feature-set complementarity, not prospective diagnostic performance."
    )


if __name__ == "__main__":
    main()
