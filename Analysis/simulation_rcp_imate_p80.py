# -*- coding: utf-8 -*-
"""
RCP-iMATE simulation calling the lightweight pipeline, nH = nC = 80, p = 80
================================================================

Core design
-----------
This script replaces the old artificial block-correlation simulation with an
real-data-constrained positive-definite covariance perturbation model (RCP-Sim).

Main ideas:
1. Use a real metabolomics concentration matrix only to estimate realistic
   constraints in log10 abundance space:
      - abundance range
      - feature-wise mean and SD
      - shrinkage covariance / correlation structure
      - empirical correlation modules

2. Generate synthetic datasets at a controlled size:
      n_H = 80, n_C = 80, p = 80

3. Guarantee mathematically valid covariance matrices:
      Sigma_H = empirical shrinkage covariance, projected to SPD if needed
      Sigma_C = Sigma_H + gamma * u u^T
   Since gamma * u u^T is positive semi-definite, Sigma_C remains SPD if
   Sigma_H is SPD.

4. Define topology truth at two levels:
      - design truth: nodes directly selected for covariance perturbation
      - PH-event truth: nodes whose design-state Birth/Death events change

5. Save simulation input, truth tables, and diagnostics for each case.
6. Run detection only by calling lightweight_imate_pipeline.run_lightweight_imate_pipeline().

Expected input real CSV
-----------------------
A concentration-like metabolomics matrix with one sample column, one group
column, and numeric metabolite columns. The included CRC_data.csv has:
    Sample, Group, Met 1, ..., Met 113

Expected iMATE input output
----------------------------
The simulated CSV uses:
    sample_id, label, Met_001, ..., Met_080

If RUN_PIPELINE = True  # True: immediately call your lightweight pipeline with permutations, this script calls:
    lightweight_imate_pipeline.run_lightweight_imate_pipeline()

Put this script in the same folder as lightweight_imate_pipeline.py or edit
PROJECT_DIR accordingly.

Author: generated for iMATE simulation redesign
"""

from __future__ import annotations

import os
import json
import sys
import time
import shutil
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional, Any

import numpy as np
import pandas as pd

from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

try:
    from sklearn.covariance import LedoitWolf
except Exception as e:
    LedoitWolf = None
    warnings.warn(f"sklearn LedoitWolf is unavailable: {repr(e)}")

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

try:
    from lightweight_imate_pipeline import run_lightweight_imate_pipeline
except Exception:
    run_lightweight_imate_pipeline = None


# ============================================================
# 0. Paths and batch settings
# ============================================================

# Real CRC concentration matrix. Change this to your local file.
REAL_CRC_CSV = PROJECT_DIR / "CRCdata" / "CRC_data.csv"

SIM_ROOT = PROJECT_DIR / "results" / "simulation_RCP_iMATE_p80_test"

SIM_INPUT_DIR = SIM_ROOT / "simulated_input"
SIM_TRUTH_DIR = SIM_ROOT / "truth"
SIM_DIAG_DIR = SIM_ROOT / "diagnostics"
SIM_PIPELINE_DIR = SIM_ROOT / "pipeline_outputs"


SAMPLE_COL_OUT = "sample_id"
LABEL_COL_OUT = "label"
CONTROL_LABEL = "H"
DISEASE_LABEL = "C"

# Set False only when you want to generate and inspect simulation datasets without permutation testing.
# Detection is NOT reimplemented here; when True, the script calls run_lightweight_imate_pipeline().
RUN_PIPELINE = True  # True: immediately call your lightweight pipeline with permutations

N_PERMUTATIONS = 100  # debug can be 100; final manuscript run can be 1000 or 2000
SEEDS = [10, 20, 30, 40]  # final manuscript run can use [10, 20, 30, 40, 50] or more
SCENARIOS = [
    # "NO_PERTURBATION",
    # "ABUNDANCE_SHIFT",
    "TOPOLOGY_REWIRE",
    "MIXED_SHIFT_REWIRE",
]

STRATEGIES = ("younger_survives",)
TOP_N_PERCENT = 1.0
NETWORK_METHOD = "pearson"
RANDOM_SEED_FOR_PIPELINE = 42
SAVE_EVERY = 10
KEEP_PERMUTATION_LIFECYCLES = False

# Output control
# "table_only": recommended for routine runs. Keeps only two analysis tables plus configs/status.
# "debug": keeps temporary per-case input/truth/pipeline outputs for inspection.
SAVE_MODE = "table_only"  # choose: "table_only" or "debug"
KEEP_CASE_FILES = SAVE_MODE == "debug"
KEEP_PIPELINE_OUTPUTS = SAVE_MODE == "debug"

OVERWRITE_CASE_OUTPUT = True
OVERWRITE_SIM_ROOT = False


# ============================================================
# 1. Simulation configuration
# ============================================================

@dataclass
class SimulationConfig:
    # Controlled simulation size
    n_H: int = 80
    n_C: int = 80
    p: int = 80

    # Empirical feature selection
    # "variance_stratified": remove extremely low/high SD features, then sample p.
    # "top_sd": choose p features with largest empirical SD.
    # "first_p": use first p numeric columns after filtering positive features.
    feature_selection: str = "variance_stratified"
    sd_filter_low_q: float = 0.05
    sd_filter_high_q: float = 0.95

    # Empirical range constraint in log10 space
    winsorize_log_values: bool = True
    log_clip_low_q: float = 0.005
    log_clip_high_q: float = 0.995

    # Module construction from empirical correlation
    n_modules: int = 5
    topology_module_index: Optional[int] = None  # None = choose randomly among modules
    empirical_constraint_seed: int = 2026  # 固定特征集和经验背景
    perturbation_seed: int = 2027 # 固定扰动节点和方向
   
    # Abundance perturbation
    n_abundance_nodes: int = 12
    abundance_effect_sd: float = 0.80  # delta_j = this * empirical SD_j
    abundance_up_fraction: float = 0.65

    # Topology perturbation by low-rank covariance update
    n_topology_design_nodes: int = 12
    topology_gamma: float = 0.75
    # MIXED uses slightly weaker covariance effect to avoid unrealistic over-detection
    mixed_topology_gamma: float = 0.55
    # "antiphase" changes correlation ranking more strongly than simple positive co-activation.
    topology_sign_mode: str = "antiphase"  # choose: "positive" or "antiphase"

    # MIXED overlap between abundance design nodes and topology design nodes
    mixed_forced_overlap_nodes: int = 3
    mixed_abundance_effect_sd: float = 0.60

    # PH-event truth threshold.
    # threshold = max(min_ph_event_shift, background_quantile)
    ph_truth_background_q: float = 0.975
    min_ph_event_shift: float = 0.015

    # Numerical stabilization
    min_eigval: float = 1e-6
    max_condition_number_warning: float = 1e5


# ============================================================
# 2. General helpers
# ============================================================

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_json_dump(obj: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def now_string() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def metabolite_names(p: int) -> List[str]:
    return [f"Met_{i + 1:03d}" for i in range(p)]


SCENARIO_ALIASES = {
    "NULL": "NO_PERTURBATION",
    "NO_PERTURBATION": "NO_PERTURBATION",
    "ABUNDANCE_ONLY": "ABUNDANCE_SHIFT",
    "ABUNDANCE_SHIFT": "ABUNDANCE_SHIFT",
    "REWIRE": "TOPOLOGY_REWIRE",
    "TOPOLOGY_REWIRE": "TOPOLOGY_REWIRE",
    "MIXED": "MIXED_SHIFT_REWIRE",
    "MIXED_SHIFT_REWIRE": "MIXED_SHIFT_REWIRE",
}


def normalize_scenario_name(scenario: str) -> str:
    scenario = str(scenario).upper()
    if scenario not in SCENARIO_ALIASES:
        raise ValueError(f"Unsupported scenario: {scenario}")
    return SCENARIO_ALIASES[scenario]


def scenario_has_abundance_shift(scenario: str) -> bool:
    scenario = normalize_scenario_name(scenario)
    return scenario in {"ABUNDANCE_SHIFT", "MIXED_SHIFT_REWIRE"}


def scenario_has_topology_rewire(scenario: str) -> bool:
    scenario = normalize_scenario_name(scenario)
    return scenario in {"TOPOLOGY_REWIRE", "MIXED_SHIFT_REWIRE"}


def detect_columns(df: pd.DataFrame) -> Tuple[str, str, List[str]]:
    """Detect sample, group, and numeric metabolite columns."""
    lower = {c.lower(): c for c in df.columns}

    sample_col = None
    for cand in ["sample", "sample_id", "sampleid", "id"]:
        if cand in lower:
            sample_col = lower[cand]
            break

    group_col = None
    for cand in ["group", "label", "class", "phenotype"]:
        if cand in lower:
            group_col = lower[cand]
            break

    if group_col is None:
        raise ValueError("Cannot detect group/label column. Expected e.g. Group or label.")

    numeric_cols = [
        c for c in df.columns
        if c not in {sample_col, group_col} and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(numeric_cols) == 0:
        raise ValueError("No numeric metabolite columns detected.")

    if sample_col is None:
        sample_col = "__sample_id__"
        df[sample_col] = [f"real_{i+1:03d}" for i in range(len(df))]

    return sample_col, group_col, numeric_cols


def nearest_spd_cov(Sigma: np.ndarray, min_eigval: float = 1e-6) -> np.ndarray:
    """Project a symmetric covariance matrix to SPD by eigenvalue flooring."""
    S = np.asarray(Sigma, dtype=float)
    S = (S + S.T) / 2.0

    vals, vecs = eigh(S)
    vals = np.clip(vals, min_eigval, None)
    S2 = vecs @ np.diag(vals) @ vecs.T
    S2 = (S2 + S2.T) / 2.0
    return S2


def cov_to_corr(Sigma: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))
    R = Sigma / np.outer(d, d)
    R = np.clip(R, -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    return R


def matrix_eig_summary(Sigma: np.ndarray) -> Dict[str, float]:
    vals = np.linalg.eigvalsh((Sigma + Sigma.T) / 2.0)
    min_eig = float(vals.min())
    max_eig = float(vals.max())
    cond = float(max_eig / max(min_eig, 1e-300))
    return {
        "min_eig": min_eig,
        "max_eig": max_eig,
        "condition_number": cond,
    }


def corr_quantiles(R: np.ndarray, prefix: str) -> Dict[str, float]:
    iu = np.triu_indices_from(R, k=1)
    vals = R[iu]
    qs = [0.01, 0.05, 0.50, 0.95, 0.99]
    return {f"{prefix}_corr_q{int(q*100):02d}": float(np.quantile(vals, q)) for q in qs}


def log_value_quantiles(Z: np.ndarray, prefix: str) -> Dict[str, float]:
    vals = np.asarray(Z).reshape(-1)
    qs = [0.001, 0.005, 0.01, 0.05, 0.50, 0.95, 0.99, 0.995, 0.999]
    return {f"{prefix}_log_q{str(q).replace('.', '_')}": float(np.quantile(vals, q)) for q in qs}


def edge_rank_change_summary(
    R_H: np.ndarray,
    R_C: np.ndarray,
    topology_nodes: Set[int],
    top_k_frac: float = 0.10,
) -> Dict[str, float]:
    """Summarize whether covariance perturbation changes edge weights and edge ranks.

    PH on the complete graph is driven by descending edge-weight order.
    Therefore, this diagnostic reports both absolute correlation shifts and
    rank shifts, separately for edges touching topology-design nodes and
    background edges.
    """
    p = R_H.shape[0]
    iu = np.triu_indices(p, k=1)
    u_idx, v_idx = iu

    w_H = R_H[iu].astype(float)
    w_C = R_C[iu].astype(float)
    abs_diff = np.abs(w_C - w_H)

    topo = np.zeros(p, dtype=bool)
    if topology_nodes:
        topo[list(topology_nodes)] = True
    design_edge_mask = topo[u_idx] | topo[v_idx]

    # Rank 1 = strongest edge in descending filtration.
    rank_H = pd.Series(w_H).rank(ascending=False, method="average").to_numpy()
    rank_C = pd.Series(w_C).rank(ascending=False, method="average").to_numpy()
    rank_shift_abs = np.abs(rank_C - rank_H)

    top_k = max(1, int(len(w_H) * top_k_frac))
    top_H = set(np.argsort(-w_H)[:top_k])
    top_C = set(np.argsort(-w_C)[:top_k])
    top_union = top_H | top_C
    top_jaccard = len(top_H & top_C) / len(top_union) if top_union else np.nan

    def safe_mean(x: np.ndarray) -> float:
        return float(np.mean(x)) if x.size > 0 else np.nan

    out = {
        "n_edges_total": int(len(w_H)),
        "n_edges_touching_topology_design_nodes": int(design_edge_mask.sum()),
        "mean_abs_corr_shift_design_edges": safe_mean(abs_diff[design_edge_mask]),
        "mean_abs_corr_shift_background_edges": safe_mean(abs_diff[~design_edge_mask]),
        "q95_abs_corr_shift_design_edges": float(np.quantile(abs_diff[design_edge_mask], 0.95)) if design_edge_mask.any() else np.nan,
        "q95_abs_corr_shift_background_edges": float(np.quantile(abs_diff[~design_edge_mask], 0.95)) if (~design_edge_mask).any() else np.nan,
        "mean_rank_shift_design_edges": safe_mean(rank_shift_abs[design_edge_mask]),
        "mean_rank_shift_background_edges": safe_mean(rank_shift_abs[~design_edge_mask]),
        "q95_rank_shift_design_edges": float(np.quantile(rank_shift_abs[design_edge_mask], 0.95)) if design_edge_mask.any() else np.nan,
        "q95_rank_shift_background_edges": float(np.quantile(rank_shift_abs[~design_edge_mask], 0.95)) if (~design_edge_mask).any() else np.nan,
        "top10pct_edge_jaccard_HC": float(top_jaccard),
    }
    return out


# ============================================================
# 3. Empirical constraint estimation
# ============================================================

def load_empirical_constraints(
    real_csv: str | Path,
    config: SimulationConfig,
    seed: int,
) -> Dict[str, Any]:
    """
    Estimate empirical log10 abundance constraints from the real matrix.

    Returns selected features, empirical mean, shrinkage covariance, SD, modules,
    and log-range constraints.
    """
    if LedoitWolf is None:
        raise ImportError("sklearn.covariance.LedoitWolf is required for this script.")

    real_csv = Path(real_csv)
    if not real_csv.exists():
        raise FileNotFoundError(f"REAL_CRC_CSV does not exist: {real_csv}")

    rng = np.random.default_rng(seed) 
    df = pd.read_csv(real_csv)
    sample_col, group_col, numeric_cols = detect_columns(df)

    X_real_all = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    X_real_all = X_real_all.replace([np.inf, -np.inf], np.nan)

    # Keep features with positive finite values in all samples.
    valid_cols = []
    for c in numeric_cols:
        x = X_real_all[c].to_numpy(dtype=float)
        if np.all(np.isfinite(x)) and np.all(x > 0):
            valid_cols.append(c)

    if len(valid_cols) < config.p:
        raise ValueError(
            f"Only {len(valid_cols)} positive complete numeric features available, "
            f"but p={config.p} was requested."
        )

    Z_all = np.log10(X_real_all[valid_cols].to_numpy(dtype=float))
    feature_sd_all = Z_all.std(axis=0, ddof=1)

    # Feature selection
    if config.feature_selection == "first_p":
        selected_idx = np.arange(config.p)

    elif config.feature_selection == "top_sd":
        selected_idx = np.argsort(feature_sd_all)[::-1][:config.p]

    elif config.feature_selection == "variance_stratified":
        low = np.quantile(feature_sd_all, config.sd_filter_low_q)
        high = np.quantile(feature_sd_all, config.sd_filter_high_q)
        candidate_idx = np.where((feature_sd_all >= low) & (feature_sd_all <= high))[0]
        if len(candidate_idx) < config.p:
            # fallback: choose from all valid features except extremely small SD
            candidate_idx = np.where(feature_sd_all > 1e-8)[0]
        selected_idx = rng.choice(candidate_idx, size=config.p, replace=False)

    else:
        raise ValueError(f"Unknown feature_selection: {config.feature_selection}")

    selected_idx = np.array(selected_idx, dtype=int)
    selected_real_features = [valid_cols[i] for i in selected_idx]
    sim_names = metabolite_names(config.p)

    Z_sel = Z_all[:, selected_idx]
    mu = Z_sel.mean(axis=0)
    empirical_sd = Z_sel.std(axis=0, ddof=1)

    # Shrinkage covariance in log10 abundance space.
    lw = LedoitWolf().fit(Z_sel)
    Sigma0 = nearest_spd_cov(lw.covariance_, config.min_eigval)

    # Build empirical modules from shrinkage correlation using hierarchical ordering.
    R0 = cov_to_corr(Sigma0)
    dist = 1.0 - np.abs(R0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z_link = linkage(condensed, method="average")
    order = leaves_list(Z_link)

    modules: Dict[int, int] = {}
    chunks = np.array_split(order, config.n_modules)
    for m, chunk in enumerate(chunks):
        for idx in chunk:
            modules[int(idx)] = int(m)

    module_rows = []
    for j, sim_name in enumerate(sim_names):
        module_rows.append({
            "node_index": j,
            "metabolite": sim_name,
            "real_feature": selected_real_features[j],
            "module": modules[j],
            "empirical_log_mean": float(mu[j]),
            "empirical_log_sd": float(empirical_sd[j]),
        })
    module_df = pd.DataFrame(module_rows)

    log_low = float(np.quantile(Z_all, config.log_clip_low_q))
    log_high = float(np.quantile(Z_all, config.log_clip_high_q))

    return {
        "real_df": df,
        "sample_col": sample_col,
        "group_col": group_col,
        "valid_real_features": valid_cols,
        "selected_real_features": selected_real_features,
        "sim_names": sim_names,
        "Z_all": Z_all,
        "Z_sel": Z_sel,
        "mu": mu,
        "empirical_sd": empirical_sd,
        "Sigma0": Sigma0,
        "R0": R0,
        "modules": modules,
        "module_df": module_df,
        "log_clip_low": log_low,
        "log_clip_high": log_high,
    }


# ============================================================
# 4. PH event extraction on design correlation matrices
# ============================================================

class UnionFind:
    def __init__(self, p: int):
        self.parent = list(range(p))
        self.active = np.zeros(p, dtype=bool)
        self.birth = np.full(p, np.nan, dtype=float)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def activate(self, x: int, w: float) -> None:
        if not self.active[x]:
            self.active[x] = True
            self.birth[x] = w
            self.parent[x] = x

    def union_younger_survives(self, a: int, b: int) -> Optional[int]:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return None

        ba = self.birth[ra]
        bb = self.birth[rb]

        # Descending edge-weight filtration.
        # Larger birth weight is considered younger here.
        if (ba > bb) or (ba == bb and ra > rb):
            survivor, dying = ra, rb
        else:
            survivor, dying = rb, ra

        self.parent[dying] = survivor
        return dying


def group_reference_ph_events(W: np.ndarray, names: List[str]) -> pd.DataFrame:
    """0D PH event extraction with younger_survives on a complete weighted graph."""
    p = W.shape[0]
    edges = [(i, j, float(W[i, j])) for i in range(p) for j in range(i + 1, p)]
    edges.sort(key=lambda x: x[2], reverse=True)

    uf = UnionFind(p)
    death = np.full(p, np.nan, dtype=float)

    for u, v, w in edges:
        uf.activate(u, w)
        uf.activate(v, w)
        dying = uf.union_younger_survives(u, v)
        if dying is not None:
            death[dying] = w

    min_w = min(e[2] for e in edges)
    death[np.isnan(death)] = min_w

    birth = uf.birth.copy()
    return pd.DataFrame({
        "node_index": np.arange(p),
        "metabolite": names,
        "birth_edge_weight": birth,
        "death_edge_weight": death,
        "persistence": birth - death,
    })

def define_ph_event_truth(
    R_H: np.ndarray,
    R_C: np.ndarray,
    names: List[str],
    design_topology_nodes: Set[int],
    config: SimulationConfig,
) -> Tuple[Set[int], pd.DataFrame, Dict[str, float]]:
    """
    Define topology PH-event truth from design-state Birth/Death shifts.

    Truth definitions:
        truth_birth_event:
            nodes whose design-state Birth event changes beyond threshold.

        truth_death_event:
            nodes whose design-state Death event changes beyond threshold.

        truth_topology_event:
            union of truth_birth_event and truth_death_event.

    The threshold is adaptive:
        theta = max(min_ph_event_shift, background q of non-design node shifts)
    """
    ev_H = group_reference_ph_events(R_H, names)
    ev_C = group_reference_ph_events(R_C, names)

    df = ev_H.merge(ev_C, on=["node_index", "metabolite"], suffixes=("_H", "_C"))

    df["birth_diff"] = df["birth_edge_weight_C"] - df["birth_edge_weight_H"]
    df["death_diff"] = df["death_edge_weight_C"] - df["death_edge_weight_H"]
    df["persistence_diff"] = df["persistence_C"] - df["persistence_H"]

    df["birth_diff_abs"] = df["birth_diff"].abs()
    df["death_diff_abs"] = df["death_diff"].abs()
    df["persistence_diff_abs"] = df["persistence_diff"].abs()

    df["design_topology"] = df["node_index"].isin(design_topology_nodes)

    # Background shifts are estimated from non-design topology nodes.
    bg = df.loc[
        ~df["design_topology"],
        ["birth_diff_abs", "death_diff_abs"]
    ].to_numpy().reshape(-1)

    if len(bg) == 0:
        bg_q = config.min_ph_event_shift
    else:
        bg_q = float(np.quantile(bg, config.ph_truth_background_q))

    theta = max(config.min_ph_event_shift, bg_q)

    # Metric-specific PH-event truth
    df["truth_birth_event"] = df["birth_diff_abs"] >= theta
    df["truth_death_event"] = df["death_diff_abs"] >= theta

    # Topology-event truth remains the Birth/Death union.
    # Persistence is deliberately not included as the main topology truth because
    # coordinated Birth/Death shifts can cancel in Persistence.
    df["truth_topology_event"] = (
        df["truth_birth_event"] |
        df["truth_death_event"]
    )

    # Design-to-event bridge diagnostics. These are essential because
    # topology-design nodes are perturbation targets, whereas PH-event nodes are
    # the actual objects evaluated by iMATE.
    df["is_design_and_birth_event"] = df["design_topology"] & df["truth_birth_event"]
    df["is_design_and_death_event"] = df["design_topology"] & df["truth_death_event"]
    df["is_design_and_topology_event"] = df["design_topology"] & df["truth_topology_event"]

    n_design = int(df["design_topology"].sum())
    n_topo_event = int(df["truth_topology_event"].sum())
    n_design_topo_overlap = int(df["is_design_and_topology_event"].sum())

    truth_nodes = set(
        df.loc[df["truth_topology_event"], "node_index"].astype(int)
    )

    threshold_info = {
        "ph_event_threshold": float(theta),
        "ph_event_background_quantile": float(bg_q),
        "ph_event_min_threshold": float(config.min_ph_event_shift),
        "n_truth_birth_event": int(df["truth_birth_event"].sum()),
        "n_truth_death_event": int(df["truth_death_event"].sum()),
        "n_truth_topology_event": int(df["truth_topology_event"].sum()),
        "n_design_topology_nodes": int(n_design),
        "n_design_birth_event_overlap": int(df["is_design_and_birth_event"].sum()),
        "n_design_death_event_overlap": int(df["is_design_and_death_event"].sum()),
        "n_design_topology_event_overlap": int(n_design_topo_overlap),
        "design_to_topology_event_rate": float(n_design_topo_overlap / n_design) if n_design > 0 else np.nan,
        "topology_event_from_design_rate": float(n_design_topo_overlap / n_topo_event) if n_topo_event > 0 else np.nan,
    }

    return truth_nodes, df, threshold_info


# ============================================================
# 5. Perturbation design
# ============================================================

def module_to_nodes(modules: Dict[int, int]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for node, m in modules.items():
        out.setdefault(m, []).append(node)
    return out


def choose_abundance_nodes(
    p: int,
    n_nodes: int,
    rng: np.random.Generator,
    exclude: Optional[Set[int]] = None,
    forced_include: Optional[Set[int]] = None,
) -> Set[int]:
    exclude = exclude or set()
    forced_include = forced_include or set()

    candidates = [i for i in range(p) if i not in exclude and i not in forced_include]
    rng.shuffle(candidates)

    need = max(0, n_nodes - len(forced_include))
    chosen = set(forced_include) | set(candidates[:need])
    return set(list(chosen)[:n_nodes])


def choose_topology_nodes(
    modules: Dict[int, int],
    n_nodes: int,
    rng: np.random.Generator,
    forced_include: Optional[Set[int]] = None,
    preferred_module: Optional[int] = None,
) -> Tuple[Set[int], Dict[str, Any]]:
    forced_include = forced_include or set()
    m2n = module_to_nodes(modules)

    # Select a module large enough to hold the topology perturbation.
    candidate_modules = [
        m for m, nodes in m2n.items()
        if len(nodes) >= max(3, min(n_nodes, len(nodes)))
    ]

    if preferred_module is not None and preferred_module in m2n:
        chosen_module = preferred_module
    else:
        chosen_module = int(rng.choice(candidate_modules))

    module_nodes = list(m2n[chosen_module])
    rng.shuffle(module_nodes)

    chosen = set(module_nodes[:n_nodes])
    for x in forced_include:
        chosen.add(int(x))

    # Keep size controlled: preserve forced nodes and fill from module.
    if len(chosen) > n_nodes:
        forced = set(forced_include)
        nonforced = list(chosen - forced)
        rng.shuffle(nonforced)
        chosen = forced | set(nonforced[: max(0, n_nodes - len(forced))])

    info = {
        "topology_module": int(chosen_module),
        "topology_design_nodes": sorted(chosen),
    }
    return chosen, info


def make_low_rank_perturbation_vector(
    p: int,
    topology_nodes: Set[int],
    empirical_sd: np.ndarray,
    sign_mode: str = "positive",
) -> np.ndarray:
    """
    Build u for Sigma_C = Sigma_H + gamma * u u^T.

    u_j is scaled by empirical SD_j so covariance perturbation is in the
    empirical log10-abundance scale.
    """
    u = np.zeros(p, dtype=float)
    nodes = sorted(topology_nodes)
    if len(nodes) == 0:
        return u

    if sign_mode == "positive":
        signs = np.ones(len(nodes))
    elif sign_mode == "antiphase":
        signs = np.ones(len(nodes))
        signs[len(nodes)//2:] = -1.0
    else:
        raise ValueError(f"Unknown sign_mode: {sign_mode}")

    for node, sgn in zip(nodes, signs):
        u[node] = sgn * empirical_sd[node]

    # Normalize to avoid perturbation magnitude depending only on module size.
    norm = np.sqrt(np.sum(u[nodes] ** 2))
    if norm > 0:
        u = u / norm * np.sqrt(np.mean(empirical_sd[nodes] ** 2) * len(nodes))

    return u


def apply_abundance_shift(
    mu: np.ndarray,
    abundance_nodes: Set[int],
    empirical_sd: np.ndarray,
    effect_sd: float,
    up_fraction: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, pd.DataFrame]:
    mu_C = mu.copy()
    rows = []

    for node in sorted(abundance_nodes):
        direction = 1 if rng.random() < up_fraction else -1
        delta = direction * effect_sd * empirical_sd[node]
        mu_C[node] += delta
        rows.append({
            "node_index": int(node),
            "abundance_delta_log10": float(delta),
            "abundance_direction": "up" if direction > 0 else "down",
            "abundance_effect_sd": float(effect_sd),
        })

    return mu_C, pd.DataFrame(rows)


# ============================================================
# 6. Generate one simulated dataset
# ============================================================

def generate_one_simulated_dataset(
    scenario: str,
    seed: int,
    real_csv: str | Path,
    config: SimulationConfig,
) -> Dict[str, Any]:
    scenario = normalize_scenario_name(scenario)

    sample_rng = np.random.default_rng(seed)  # 每个 seed 生成一个新的模拟数据集
    design_rng = np.random.default_rng(config.perturbation_seed) #design_rng：固定扰动设计

    constraints = load_empirical_constraints(
        real_csv=real_csv,
        config=config,
        seed=config.empirical_constraint_seed,
    )
    names = constraints["sim_names"]
    p = config.p

    mu_H = constraints["mu"].copy()
    mu_C = constraints["mu"].copy()
    Sigma_H = constraints["Sigma0"].copy()
    Sigma_C = constraints["Sigma0"].copy()
    empirical_sd = constraints["empirical_sd"]
    modules = constraints["modules"]

    abundance_nodes: Set[int] = set()
    topology_design_nodes: Set[int] = set()
    perturbation_rows = []

    # 1) Choose abundance design nodes
    if scenario_has_abundance_shift(scenario):
        abundance_nodes = choose_abundance_nodes(
            p=p,
            n_nodes=config.n_abundance_nodes,
            rng=design_rng,
        )

    # 2) Choose topology design nodes
    if scenario_has_topology_rewire(scenario):
        forced_overlap: Set[int] = set()
        if scenario == "MIXED_SHIFT_REWIRE" and len(abundance_nodes) > 0:
            tmp = list(abundance_nodes)
            design_rng.shuffle(tmp)
            forced_overlap = set(tmp[: config.mixed_forced_overlap_nodes])

        topology_design_nodes, topo_info = choose_topology_nodes(
            modules=modules,
            n_nodes=config.n_topology_design_nodes,
            rng=design_rng,
            forced_include=forced_overlap,
            preferred_module=config.topology_module_index,
        )
    else:
        topo_info = {"topology_module": None, "topology_design_nodes": []}

    # 3) Apply abundance shift in design mean
    abundance_delta_df = pd.DataFrame()
    if scenario_has_abundance_shift(scenario):
        effect_sd = (
            config.mixed_abundance_effect_sd
            if scenario == "MIXED_SHIFT_REWIRE"
            else config.abundance_effect_sd
        )
        mu_C, abundance_delta_df = apply_abundance_shift(
            mu=mu_H,
            abundance_nodes=abundance_nodes,
            empirical_sd=empirical_sd,
            effect_sd=effect_sd,
            up_fraction=config.abundance_up_fraction,
            rng=design_rng,
        )

    # 4) Apply positive-definite low-rank covariance perturbation
    perturbation_u = np.zeros(p)
    topology_gamma = 0.0
    if scenario_has_topology_rewire(scenario):
        topology_gamma = (
            config.mixed_topology_gamma
            if scenario == "MIXED_SHIFT_REWIRE"
            else config.topology_gamma
        )
        perturbation_u = make_low_rank_perturbation_vector(
            p=p,
            topology_nodes=topology_design_nodes,
            empirical_sd=empirical_sd,
            sign_mode=config.topology_sign_mode,
        )
        Sigma_C = Sigma_H + topology_gamma * np.outer(perturbation_u, perturbation_u)
        Sigma_C = nearest_spd_cov(Sigma_C, config.min_eigval)

        perturbation_rows.append({
            "perturbation_type": "low_rank_covariance",
            "topology_gamma": float(topology_gamma),
            "topology_module": topo_info["topology_module"],
            "n_topology_design_nodes": int(len(topology_design_nodes)),
            "topology_sign_mode": config.topology_sign_mode,
            "topology_design_nodes": ";".join(map(str, sorted(topology_design_nodes))),
        })

    # 5) Design-state PH event truth from correlation matrices
    R_H_design = cov_to_corr(Sigma_H)
    R_C_design = cov_to_corr(Sigma_C)

    if scenario_has_topology_rewire(scenario):
        topology_event_nodes, ph_event_df, threshold_info = define_ph_event_truth(
            R_H=R_H_design,
            R_C=R_C_design,
            names=names,
            design_topology_nodes=topology_design_nodes,
            config=config,
        )
    
    else:
        ph_event_df = group_reference_ph_events(R_H_design, names).rename(
            columns={
                "birth_edge_weight": "birth_edge_weight_H",
                "death_edge_weight": "death_edge_weight_H",
                "persistence": "persistence_H",
            }
        )
        ph_event_df["birth_edge_weight_C"] = ph_event_df["birth_edge_weight_H"]
        ph_event_df["death_edge_weight_C"] = ph_event_df["death_edge_weight_H"]
        ph_event_df["persistence_C"] = ph_event_df["persistence_H"]

        ph_event_df["birth_diff"] = 0.0
        ph_event_df["death_diff"] = 0.0
        ph_event_df["persistence_diff"] = 0.0

        ph_event_df["birth_diff_abs"] = 0.0
        ph_event_df["death_diff_abs"] = 0.0
        ph_event_df["persistence_diff_abs"] = 0.0

        ph_event_df["design_topology"] = False

        # Metric-specific PH-event truth should also exist in non-topology scenarios.
        ph_event_df["truth_birth_event"] = False
        ph_event_df["truth_death_event"] = False
        ph_event_df["truth_topology_event"] = False
        ph_event_df["is_design_and_birth_event"] = False
        ph_event_df["is_design_and_death_event"] = False
        ph_event_df["is_design_and_topology_event"] = False

        topology_event_nodes = set()

        threshold_info = {
            "ph_event_threshold": np.nan,
            "ph_event_background_quantile": np.nan,
            "ph_event_min_threshold": config.min_ph_event_shift,
            "n_truth_birth_event": 0,
            "n_truth_death_event": 0,
            "n_truth_topology_event": 0,
            "n_design_topology_nodes": 0,
            "n_design_birth_event_overlap": 0,
            "n_design_death_event_overlap": 0,
            "n_design_topology_event_overlap": 0,
            "design_to_topology_event_rate": np.nan,
            "topology_event_from_design_rate": np.nan,
        }

    # 6) Sample synthetic log10 abundance matrices
    Z_H = sample_rng.multivariate_normal(mean=mu_H, cov=Sigma_H, size=config.n_H)
    Z_C = sample_rng.multivariate_normal(mean=mu_C, cov=Sigma_C, size=config.n_C)

    # 7) Empirical range constraint in log10 space
    # Important: these are cell-level clipping counts, not feature counts.
    # With n=80 and p=80, 80 clipped cells means ~1.25% of matrix entries.
    n_clipped_cells_H = 0
    n_clipped_cells_C = 0
    clip_rate_cells_H = 0.0
    clip_rate_cells_C = 0.0
    n_clipped_features_H = 0
    n_clipped_features_C = 0
    max_clip_rate_per_feature_H = 0.0
    max_clip_rate_per_feature_C = 0.0

    if config.winsorize_log_values:
        low = constraints["log_clip_low"]
        high = constraints["log_clip_high"]

        clip_mask_H = (Z_H < low) | (Z_H > high)
        clip_mask_C = (Z_C < low) | (Z_C > high)

        n_clipped_cells_H = int(clip_mask_H.sum())
        n_clipped_cells_C = int(clip_mask_C.sum())
        clip_rate_cells_H = float(clip_mask_H.mean())
        clip_rate_cells_C = float(clip_mask_C.mean())

        feature_clip_rate_H = clip_mask_H.mean(axis=0)
        feature_clip_rate_C = clip_mask_C.mean(axis=0)
        n_clipped_features_H = int(np.sum(feature_clip_rate_H > 0))
        n_clipped_features_C = int(np.sum(feature_clip_rate_C > 0))
        max_clip_rate_per_feature_H = float(feature_clip_rate_H.max())
        max_clip_rate_per_feature_C = float(feature_clip_rate_C.max())

        Z_H = np.clip(Z_H, low, high)
        Z_C = np.clip(Z_C, low, high)

    X_H = np.power(10.0, Z_H)
    X_C = np.power(10.0, Z_C)

    X = np.vstack([X_H, X_C])
    labels = np.array([CONTROL_LABEL] * config.n_H + [DISEASE_LABEL] * config.n_C)
    sample_ids = [f"S{i + 1:03d}" for i in range(config.n_H + config.n_C)]

    input_df = pd.DataFrame(X, columns=names)
    input_df.insert(0, LABEL_COL_OUT, labels)
    input_df.insert(0, SAMPLE_COL_OUT, sample_ids)

    # 8) Truth node table
    birth_event_nodes = set(
        ph_event_df.loc[
            ph_event_df["truth_birth_event"].astype(bool),
            "node_index"
        ].astype(int)
    )

    death_event_nodes = set(
        ph_event_df.loc[
            ph_event_df["truth_death_event"].astype(bool),
            "node_index"
        ].astype(int)
    )

    topology_event_nodes = set(
        ph_event_df.loc[
            ph_event_df["truth_topology_event"].astype(bool),
            "node_index"
        ].astype(int)
    )

    truth_rows = []
    for j, met in enumerate(names):
        truth_rows.append({
            "node_index": int(j),
            "metabolite": met,
            "real_feature": constraints["selected_real_features"][j],
            "module": int(modules[j]),

            # Design-level truth
            "truth_abundance": bool(j in abundance_nodes),
            "truth_topology_design": bool(j in topology_design_nodes),

            # Metric-specific PH-event truth
            "truth_birth_event": bool(j in birth_event_nodes),
            "truth_death_event": bool(j in death_event_nodes),
            "truth_topology_event": bool(j in topology_event_nodes),

            # Overlap truth
            "truth_overlap_design": bool(
                (j in abundance_nodes) and (j in topology_design_nodes)
            ),
            "truth_overlap_birth_event": bool(
                (j in abundance_nodes) and (j in birth_event_nodes)
            ),
            "truth_overlap_death_event": bool(
                (j in abundance_nodes) and (j in death_event_nodes)
            ),
            "truth_overlap_event": bool(
                (j in abundance_nodes) and (j in topology_event_nodes)
            ),

            # Union truth
            "truth_any_design": bool(
                (j in abundance_nodes) or (j in topology_design_nodes)
            ),
            "truth_any_birth_event": bool(
                (j in abundance_nodes) or (j in birth_event_nodes)
            ),
            "truth_any_death_event": bool(
                (j in abundance_nodes) or (j in death_event_nodes)
            ),
            "truth_any_event": bool(
                (j in abundance_nodes) or (j in topology_event_nodes)
            ),
        })

    truth_node_df = pd.DataFrame(truth_rows)

    if not abundance_delta_df.empty:
        truth_node_df = truth_node_df.merge(
            abundance_delta_df[["node_index", "abundance_delta_log10", "abundance_direction"]],
            on="node_index",
            how="left",
        )
    else:
        truth_node_df["abundance_delta_log10"] = np.nan
        truth_node_df["abundance_direction"] = ""

    # 9) Diagnostics
    sample_R_H = np.corrcoef(Z_H, rowvar=False)
    sample_R_C = np.corrcoef(Z_C, rowvar=False)

    # Sample-level mean difference diagnostics. In TOPOLOGY_REWIRE, design means
    # are identical, so this quantifies random sampling imbalance only.
    sample_mean_diff_abs = np.abs(Z_C.mean(axis=0) - Z_H.mean(axis=0))

    # Bridge between design perturbation targets and PH-event truth nodes.
    design_event_overlap_nodes = topology_design_nodes & topology_event_nodes
    design_to_event_rate = (
        len(design_event_overlap_nodes) / len(topology_design_nodes)
        if len(topology_design_nodes) > 0 else np.nan
    )
    event_truth_from_design_rate = (
        len(design_event_overlap_nodes) / len(topology_event_nodes)
        if len(topology_event_nodes) > 0 else np.nan
    )

    diag = {
        "scenario": scenario,
        "seed": int(seed),
        "n_H": int(config.n_H),
        "n_C": int(config.n_C),
        "p": int(config.p),
        "n_abundance_nodes": int(len(abundance_nodes)),
        "n_topology_design_nodes": int(len(topology_design_nodes)),
        "n_topology_event_nodes": int(len(topology_event_nodes)),
        "n_birth_event_nodes": int(truth_node_df["truth_birth_event"].sum()),
        "n_death_event_nodes": int(truth_node_df["truth_death_event"].sum()),
        "n_overlap_design": int(truth_node_df["truth_overlap_design"].sum()),
        "n_overlap_birth_event": int(truth_node_df["truth_overlap_birth_event"].sum()),
        "n_overlap_death_event": int(truth_node_df["truth_overlap_death_event"].sum()),
        "n_overlap_event": int(truth_node_df["truth_overlap_event"].sum()),
        "topology_gamma": float(topology_gamma),
        "topology_sign_mode": config.topology_sign_mode,
        "winsorize_log_values": bool(config.winsorize_log_values),
        "log_clip_low": float(constraints["log_clip_low"]),
        "log_clip_high": float(constraints["log_clip_high"]),
        "n_clipped_cells_H": int(n_clipped_cells_H),
        "n_clipped_cells_C": int(n_clipped_cells_C),
        "clip_rate_cells_H": float(clip_rate_cells_H),
        "clip_rate_cells_C": float(clip_rate_cells_C),
        "n_clipped_features_H": int(n_clipped_features_H),
        "n_clipped_features_C": int(n_clipped_features_C),
        "max_clip_rate_per_feature_H": float(max_clip_rate_per_feature_H),
        "max_clip_rate_per_feature_C": float(max_clip_rate_per_feature_C),
        "sample_mean_diff_abs_mean": float(sample_mean_diff_abs.mean()),
        "sample_mean_diff_abs_max": float(sample_mean_diff_abs.max()),
        "sample_mean_diff_abs_q95": float(np.quantile(sample_mean_diff_abs, 0.95)),
        "n_design_to_ph_event_overlap": int(len(design_event_overlap_nodes)),
        "design_to_event_rate": float(design_to_event_rate),
        "event_truth_from_design_rate": float(event_truth_from_design_rate),
    }

    eig_H = matrix_eig_summary(Sigma_H)
    eig_C = matrix_eig_summary(Sigma_C)
    diag.update({f"Sigma_H_{k}": v for k, v in eig_H.items()})
    diag.update({f"Sigma_C_{k}": v for k, v in eig_C.items()})
    diag["Sigma_condition_ratio_C_over_H"] = float(
        eig_C["condition_number"] / max(eig_H["condition_number"], 1e-12)
    )
    diag["Sigma_C_condition_warning"] = bool(
        eig_C["condition_number"] > config.max_condition_number_warning
    )
    diag["Sigma_C_condition_ratio_warning"] = bool(
        diag["Sigma_condition_ratio_C_over_H"] > 2.0
    )

    diag.update(edge_rank_change_summary(
        R_H_design,
        R_C_design,
        topology_design_nodes,
        top_k_frac=0.10,
    ))
    diag.update(corr_quantiles(constraints["R0"], "design_H"))
    diag.update(corr_quantiles(R_C_design, "design_C"))
    diag.update(corr_quantiles(sample_R_H, "sample_H"))
    diag.update(corr_quantiles(sample_R_C, "sample_C"))
    diag.update(log_value_quantiles(constraints["Z_all"], "real_all"))
    diag.update(log_value_quantiles(np.vstack([Z_H, Z_C]), "sim"))
    diag.update(threshold_info)

    # Whether PH-event truth remains concentrated in the perturbed module.
    truth_topology_modules = truth_node_df.loc[
        truth_node_df["truth_topology_event"].astype(bool),
        "module",
    ]
    diag["n_truth_topology_modules"] = int(truth_topology_modules.nunique())
    diag["truth_topology_main_module_fraction"] = (
        float((truth_topology_modules == topo_info["topology_module"]).mean())
        if len(truth_topology_modules) > 0 and topo_info.get("topology_module") is not None
        else np.nan
    )

    if len(topology_event_nodes) > 0:
        ev_mask = ph_event_df["truth_topology_event"].astype(bool)
        bg_mask = ~ev_mask
        diag["mean_abs_birth_shift_truth_event"] = float(ph_event_df.loc[ev_mask, "birth_diff_abs"].mean())
        diag["mean_abs_death_shift_truth_event"] = float(ph_event_df.loc[ev_mask, "death_diff_abs"].mean())
        diag["mean_abs_birth_shift_nontruth"] = float(ph_event_df.loc[bg_mask, "birth_diff_abs"].mean())
        diag["mean_abs_death_shift_nontruth"] = float(ph_event_df.loc[bg_mask, "death_diff_abs"].mean())
    else:
        diag["mean_abs_birth_shift_truth_event"] = np.nan
        diag["mean_abs_death_shift_truth_event"] = np.nan
        diag["mean_abs_birth_shift_nontruth"] = float(ph_event_df["birth_diff_abs"].mean())
        diag["mean_abs_death_shift_nontruth"] = float(ph_event_df["death_diff_abs"].mean())

    diagnostics_df = pd.DataFrame([diag])

    perturbation_df = pd.DataFrame(perturbation_rows)
    if perturbation_df.empty:
        perturbation_df = pd.DataFrame([{
            "perturbation_type": "none",
            "topology_gamma": 0.0,
            "topology_module": "",
            "n_topology_design_nodes": 0,
            "topology_design_nodes": "",
        }])

    return {
        "scenario": scenario,
        "seed": seed,
        "input_df": input_df,
        "truth_node_df": truth_node_df,
        "ph_event_df": ph_event_df,
        "diagnostics_df": diagnostics_df,
        "module_df": constraints["module_df"],
        "perturbation_df": perturbation_df,
        "selected_real_features": constraints["selected_real_features"],
    }


# ============================================================
# 7. Run one case
# ============================================================

def summarize_truth(truth_node_df: pd.DataFrame) -> Dict[str, int]:
    def count_col(col: str) -> int:
        if col not in truth_node_df.columns:
            return 0
        return int(truth_node_df[col].astype(bool).sum())

    return {
        "n_truth_abundance": count_col("truth_abundance"),
        "n_truth_topology_design": count_col("truth_topology_design"),

        "n_truth_birth_event": count_col("truth_birth_event"),
        "n_truth_death_event": count_col("truth_death_event"),
        "n_truth_topology_event": count_col("truth_topology_event"),

        "n_truth_overlap_design": count_col("truth_overlap_design"),
        "n_truth_overlap_birth_event": count_col("truth_overlap_birth_event"),
        "n_truth_overlap_death_event": count_col("truth_overlap_death_event"),
        "n_truth_overlap_event": count_col("truth_overlap_event"),

        "n_truth_any_design": count_col("truth_any_design"),
        "n_truth_any_birth_event": count_col("truth_any_birth_event"),
        "n_truth_any_death_event": count_col("truth_any_death_event"),
        "n_truth_any_event": count_col("truth_any_event"),
    }


def collect_truth_evaluation(case_output_dir: Path, scenario: str, seed: int) -> Optional[pd.DataFrame]:
    eval_file = case_output_dir / "truth_evaluation.csv"
    if not eval_file.exists():
        return None

    df = pd.read_csv(eval_file, keep_default_na=False)
    df.insert(0, "scenario", scenario)
    df.insert(1, "seed", seed)
    return df


def summarize_evaluation(eval_long: pd.DataFrame) -> pd.DataFrame:
    if eval_long.empty:
        return pd.DataFrame()

    if "detection_rule" in eval_long.columns:
        group_cols = ["scenario", "detection_rule", "feature_source", "truth_type"]
    else:
        group_cols = ["scenario", "feature_source", "truth_type"]

    metric_cols = [
        "n_truth", "n_detected", "tp", "fp", "fn", "tn",
        "precision", "recall", "f1", "jaccard", "fpr",
    ]

    rows = []
    for keys, sub in eval_long.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_runs"] = int(len(sub))
        for col in metric_cols:
            if col in sub.columns:
                vals = pd.to_numeric(sub[col], errors="coerce")
                rec[f"{col}_mean"] = vals.mean(skipna=True)
                rec[f"{col}_sd"] = vals.std(skipna=True)
        rows.append(rec)

    return pd.DataFrame(rows)



# ============================================================
# 7b. Unified table builders
# ============================================================

def normalize_metric_name(metric: str) -> str:
    """Map pipeline p-value metric names to truth-evaluation feature_source names."""
    metric = str(metric)
    mapping = {
        "zscore": "Abundance",
        "birth_edge_weight": "Birth",
        "death_edge_weight": "Death",
        "persistence": "Persistence",
        "topology_union_birth_death_persistence": "Topology_union",
        "combined_union_zscore_birth_death": "Combined_union",
        "combined_union_zscore_birth_death_persistence": "Combined_union",
    }
    return mapping.get(metric, metric)


def add_case_keys_if_missing(df: pd.DataFrame, scenario: str, seed: int) -> pd.DataFrame:
    """Ensure a per-case pipeline table has scenario and seed columns exactly once."""
    out = df.copy()
    if "scenario" not in out.columns:
        out.insert(0, "scenario", scenario)
    else:
        out["scenario"] = scenario
    if "seed" not in out.columns:
        insert_at = 1 if "scenario" in out.columns else 0
        out.insert(insert_at, "seed", seed)
    else:
        out["seed"] = seed
    return out


def collect_pvalue_min_summary(case_output_dir: Path, scenario: str, seed: int) -> Optional[pd.DataFrame]:
    pmin_file = case_output_dir / "pvalue_min_summary.csv"
    if not pmin_file.exists():
        return None
    df = pd.read_csv(pmin_file, keep_default_na=False)
    return add_case_keys_if_missing(df, scenario, seed)


def build_case_detail_record(
    summary: Dict[str, Any],
    diagnostics_record: Optional[Dict[str, Any]],
    eval_df: Optional[pd.DataFrame],
    pmin_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Build one unified detail table for a single simulation case.

    One row = scenario × seed × detection_rule × feature_source × truth_type.
    This merges simulation design, diagnostics, truth evaluation, and p-value minima.
    """
    base = {
        "scenario": summary.get("scenario"),
        "seed": summary.get("seed"),
        "case_tag": summary.get("case_tag"),
        "status": summary.get("status"),
        "elapsed_sec": summary.get("elapsed_sec", np.nan),

        "n_truth_abundance": summary.get("n_truth_abundance", np.nan),
        "n_truth_topology_design": summary.get("n_truth_topology_design", np.nan),

        "n_truth_birth_event": summary.get("n_truth_birth_event", np.nan),
        "n_truth_death_event": summary.get("n_truth_death_event", np.nan),
        "n_truth_topology_event": summary.get("n_truth_topology_event", np.nan),

        "n_truth_overlap_design": summary.get("n_truth_overlap_design", np.nan),
        "n_truth_overlap_birth_event": summary.get("n_truth_overlap_birth_event", np.nan),
        "n_truth_overlap_death_event": summary.get("n_truth_overlap_death_event", np.nan),
        "n_truth_overlap_event": summary.get("n_truth_overlap_event", np.nan),

        "n_truth_any_design": summary.get("n_truth_any_design", np.nan),
        "n_truth_any_birth_event": summary.get("n_truth_any_birth_event", np.nan),
        "n_truth_any_death_event": summary.get("n_truth_any_death_event", np.nan),
        "n_truth_any_event": summary.get("n_truth_any_event", np.nan),
    }

    if diagnostics_record is not None:
        keep_diag_cols = [
            "n_H", "n_C", "p",
            "n_abundance_nodes",
            "n_topology_design_nodes",
            "n_topology_event_nodes",
            "n_birth_event_nodes",
            "n_death_event_nodes",
            "n_overlap_design",
            "n_overlap_birth_event",
            "n_overlap_death_event",
            "n_overlap_event",
            "topology_gamma",
            "topology_sign_mode",
            "n_clipped_cells_H",
            "n_clipped_cells_C",
            "clip_rate_cells_H",
            "clip_rate_cells_C",
            "n_clipped_features_H",
            "n_clipped_features_C",
            "max_clip_rate_per_feature_H",
            "max_clip_rate_per_feature_C",
            "sample_mean_diff_abs_mean",
            "sample_mean_diff_abs_max",
            "sample_mean_diff_abs_q95",
            "n_design_to_ph_event_overlap",
            "design_to_event_rate",
            "event_truth_from_design_rate",
            "Sigma_H_min_eig",
            "Sigma_C_min_eig",
            "Sigma_H_condition_number",
            "Sigma_C_condition_number",
            "Sigma_condition_ratio_C_over_H",
            "Sigma_C_condition_warning",
            "Sigma_C_condition_ratio_warning",
            "mean_abs_corr_shift_design_edges",
            "mean_abs_corr_shift_background_edges",
            "mean_rank_shift_design_edges",
            "mean_rank_shift_background_edges",
            "top10pct_edge_jaccard_HC",
            "n_truth_topology_modules",
            "truth_topology_main_module_fraction",
            "design_H_corr_q50",
            "design_C_corr_q50",
            "sample_H_corr_q50",
            "sample_C_corr_q50",
            "ph_event_threshold",
            "mean_abs_birth_shift_truth_event",
            "mean_abs_death_shift_truth_event",
            "mean_abs_birth_shift_nontruth",
            "mean_abs_death_shift_nontruth",
        ]
        for c in keep_diag_cols:
            base[c] = diagnostics_record.get(c, np.nan)

    if eval_df is None or eval_df.empty:
        return pd.DataFrame([base])

    out = eval_df.copy()
    out = add_case_keys_if_missing(out, base["scenario"], base["seed"])

    for k, v in base.items():
        if k not in {"scenario", "seed"}:
            out[k] = v

    if pmin_df is not None and not pmin_df.empty:
        pmin = add_case_keys_if_missing(pmin_df, base["scenario"], base["seed"])
        if "metric" in pmin.columns:
            pmin["feature_source"] = pmin["metric"].map(normalize_metric_name)

        keep_p_cols = [
            "scenario",
            "seed",
            "feature_source",
            "min_raw_p",
            "min_raw_p_node",
            "n_raw_p_lt_0.05",
            "n_raw_p_lt_0.01",
            "min_fdr",
            "min_fdr_node",
            "n_fdr_lt_0.05",
            "n_fdr_lt_0.01",
            "n_sig_fdr_0.05_flag",
        ]
        keep_p_cols = [c for c in keep_p_cols if c in pmin.columns]
        pmin = pmin[keep_p_cols].drop_duplicates(
            subset=["scenario", "seed", "feature_source"],
            keep="first",
        )
        out = out.merge(pmin, on=["scenario", "seed", "feature_source"], how="left")

    front_cols = [
        "scenario", "seed", "case_tag", "status", "elapsed_sec",
        "detection_rule", "feature_source", "truth_type",
        "fdr_alpha", "raw_p_alpha",
        "n_truth", "n_detected", "tp", "fp", "fn", "tn",
        "precision", "recall", "f1", "jaccard", "fpr",
        "min_raw_p", "min_raw_p_node", "n_raw_p_lt_0.05", "n_raw_p_lt_0.01",
        "min_fdr", "min_fdr_node", "n_fdr_lt_0.05", "n_fdr_lt_0.01",
        "n_sig_fdr_0.05_flag",
        "n_truth_abundance",
        "n_truth_topology_design",
        "n_truth_birth_event",
        "n_truth_death_event",
        "n_truth_topology_event",
        "n_truth_overlap_design",
        "n_truth_overlap_birth_event",
        "n_truth_overlap_death_event",
        "n_truth_overlap_event",
        "n_truth_any_design",
        "n_truth_any_birth_event",
        "n_truth_any_death_event",
        "n_truth_any_event",
        "n_H", "n_C", "p",
        "topology_gamma", "topology_sign_mode", "ph_event_threshold",
        "n_clipped_cells_H", "n_clipped_cells_C",
        "clip_rate_cells_H", "clip_rate_cells_C",
        "sample_mean_diff_abs_mean", "sample_mean_diff_abs_q95",
        "n_design_to_ph_event_overlap", "design_to_event_rate", "event_truth_from_design_rate",
        "mean_abs_corr_shift_design_edges", "mean_abs_corr_shift_background_edges",
        "mean_rank_shift_design_edges", "mean_rank_shift_background_edges",
        "top10pct_edge_jaccard_HC",
        "Sigma_H_min_eig", "Sigma_C_min_eig",
        "Sigma_H_condition_number", "Sigma_C_condition_number", "Sigma_condition_ratio_C_over_H",
    ]
    front_cols = [c for c in front_cols if c in out.columns]
    other_cols = [c for c in out.columns if c not in front_cols]
    return out[front_cols + other_cols]


def build_summary_table(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Build manuscript-ready summary table from simulation_detail_table.csv."""
    if detail_df.empty:
        return pd.DataFrame()

    df = detail_df.copy()
    if "detection_rule" in df.columns:
        df = df[df["detection_rule"].astype(str) == "fdr_0.05"].copy()

    metric_cols = [
        "n_truth", "n_detected", "tp", "fp", "fn", "tn",
        "precision", "recall", "f1", "jaccard", "fpr",
        "min_raw_p", "min_fdr",
        "n_raw_p_lt_0.05", "n_fdr_lt_0.05",
    ]
    group_cols = ["scenario", "feature_source", "truth_type"]

    rows = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_runs"] = int(sub[["scenario", "seed"]].drop_duplicates().shape[0])
        for col in metric_cols:
            if col in sub.columns:
                vals = pd.to_numeric(sub[col], errors="coerce")
                rec[f"{col}_mean"] = vals.mean(skipna=True)
                rec[f"{col}_sd"] = vals.std(skipna=True)
        rows.append(rec)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    scenario_order = {
        "NO_PERTURBATION": 0,
        "ABUNDANCE_SHIFT": 1,
        "TOPOLOGY_REWIRE": 2,
        "MIXED_SHIFT_REWIRE": 3,
    }
    feature_order = {
        "Abundance": 0,
        "Birth": 1,
        "Death": 2,
        "Persistence": 3,
        "Topology_union": 4,
        "Combined_union": 5,
    }
    out["_scenario_order"] = out["scenario"].map(scenario_order).fillna(99)
    out["_feature_order"] = out["feature_source"].map(feature_order).fillna(99)
    out = out.sort_values(["_scenario_order", "_feature_order", "truth_type"])
    return out.drop(columns=["_scenario_order", "_feature_order"])


def run_one_case(scenario: str, seed: int, config: SimulationConfig) -> Dict[str, Any]:
    scenario = normalize_scenario_name(scenario)
    case_tag = f"{scenario}_seed{seed}"

    work_dir = ensure_dir(SIM_ROOT / "_tmp_cases" / case_tag)
    input_dir = ensure_dir(work_dir / "input")
    truth_dir = ensure_dir(work_dir / "truth")
    case_output_dir = work_dir / "pipeline_output"

    if OVERWRITE_CASE_OUTPUT and case_output_dir.exists():
        shutil.rmtree(case_output_dir)
    ensure_dir(case_output_dir)

    print("\n" + "=" * 80)
    print(f"RCP-iMATE simulation case: {case_tag}")
    print("=" * 80)

    data = generate_one_simulated_dataset(
        scenario=scenario,
        seed=seed,
        real_csv=REAL_CRC_CSV,
        config=config,
    )

    input_csv = input_dir / f"{case_tag}.csv"
    truth_nodes_csv = truth_dir / "simulation_truth_nodes.csv"

    # Essential temporary files required by the existing pipeline.
    data["input_df"].to_csv(input_csv, index=False)
    data["truth_node_df"].to_csv(truth_nodes_csv, index=False)

    # Debug-only optional files.
    if KEEP_CASE_FILES:
        data["ph_event_df"].to_csv(truth_dir / "simulation_ph_event_truth_diagnostic.csv", index=False)
        data["module_df"].to_csv(truth_dir / "simulation_selected_feature_modules.csv", index=False)
        data["perturbation_df"].to_csv(truth_dir / "simulation_perturbation_design.csv", index=False)
        data["diagnostics_df"].to_csv(truth_dir / "simulation_diagnostics.csv", index=False)

    summary = {
        "scenario": scenario,
        "seed": int(seed),
        "case_tag": case_tag,
        "status": "GENERATED",
        "work_dir": str(work_dir),
        "input_csv": str(input_csv),
        "truth_nodes_csv": str(truth_nodes_csv),
        "case_output_dir": str(case_output_dir),
    }
    summary.update(summarize_truth(data["truth_node_df"]))
    summary["_diagnostics_record"] = data["diagnostics_df"].iloc[0].to_dict()

    if RUN_PIPELINE:
        if run_lightweight_imate_pipeline is None:
            raise ImportError(
                "RUN_PIPELINE=True but lightweight_imate_pipeline could not be imported. "
                "Put this script in the same folder as lightweight_imate_pipeline.py "
                "or set RUN_PIPELINE=False."
            )

        start = time.time()
        pipeline_summary = run_lightweight_imate_pipeline(
            csv_file=str(input_csv),
            output_dir=str(case_output_dir),
            control_label=CONTROL_LABEL,
            disease_label=DISEASE_LABEL,
            strategies=STRATEGIES,
            top_n_percent=TOP_N_PERCENT,
            network_method=NETWORK_METHOD,
            n_permutations=N_PERMUTATIONS,
            random_seed=RANDOM_SEED_FOR_PIPELINE,
            save_every=SAVE_EVERY,
            truth_file=str(truth_nodes_csv),
            keep_permutation_lifecycles=KEEP_PERMUTATION_LIFECYCLES,
            overwrite_output=True,
            verbose=True,
        )
        elapsed = time.time() - start

        summary["status"] = "OK"
        summary["elapsed_sec"] = float(elapsed)
        summary["permutation_all_pvalues"] = pipeline_summary.get("permutation_all_pvalues")
        summary["pvalue_min_summary_file"] = pipeline_summary.get("pvalue_min_summary_file")
        summary["truth_evaluation_file"] = pipeline_summary.get("truth_evaluation_file")

    return summary


# ============================================================
# 8. Batch run
# ============================================================

def run_batch() -> None:
    if OVERWRITE_SIM_ROOT and SIM_ROOT.exists():
        shutil.rmtree(SIM_ROOT)

    ensure_dir(SIM_ROOT)

    config = SimulationConfig()

    safe_json_dump(asdict(config), SIM_ROOT / "simulation_config.json")
    safe_json_dump({
        "real_crc_csv": str(REAL_CRC_CSV),
        "scenarios": [normalize_scenario_name(s) for s in SCENARIOS],
        "seeds": SEEDS,
        "run_pipeline": RUN_PIPELINE,
        "save_mode": SAVE_MODE,
        "n_permutations": N_PERMUTATIONS,
        "strategies": STRATEGIES,
        "top_n_percent": TOP_N_PERCENT,
        "network_method": NETWORK_METHOD,
        "timestamp": now_string(),
    }, SIM_ROOT / "batch_config.json")

    status_rows = []
    detail_frames = []

    run_status_file = SIM_ROOT / "simulation_run_status.csv"
    detail_table_file = SIM_ROOT / "simulation_detail_table.csv"
    summary_table_file = SIM_ROOT / "simulation_summary_table.csv"

    for scenario in SCENARIOS:
        scenario = normalize_scenario_name(scenario)
        for seed in SEEDS:
            start = time.time()
            summary: Optional[Dict[str, Any]] = None
            try:
                summary = run_one_case(scenario, seed, config)
                diagnostics_record = summary.pop("_diagnostics_record", None)

                eval_df = None
                pmin_df = None

                if RUN_PIPELINE:
                    eval_df = collect_truth_evaluation(Path(summary["case_output_dir"]), scenario, seed)

                    pmin_file = summary.get("pvalue_min_summary_file")
                    if pmin_file and os.path.exists(pmin_file):
                        pmin_df = pd.read_csv(pmin_file, keep_default_na=False)
                        pmin_df = add_case_keys_if_missing(pmin_df, scenario, seed)
                    else:
                        pmin_df = collect_pvalue_min_summary(Path(summary["case_output_dir"]), scenario, seed)

                case_detail = build_case_detail_record(
                    summary=summary,
                    diagnostics_record=diagnostics_record,
                    eval_df=eval_df,
                    pmin_df=pmin_df,
                )
                detail_frames.append(case_detail)

                status = {
                    "scenario": scenario,
                    "seed": seed,
                    "status": summary.get("status", "OK"),
                    "elapsed_sec": float(time.time() - start),
                    "error": "",
                }

                # Remove temporary case files unless debug mode.
                if not KEEP_CASE_FILES:
                    work_dir = summary.get("work_dir")
                    if work_dir and os.path.exists(work_dir):
                        shutil.rmtree(work_dir, ignore_errors=True)

            except Exception as e:
                status = {
                    "scenario": scenario,
                    "seed": seed,
                    "status": "ERROR",
                    "elapsed_sec": float(time.time() - start),
                    "error": repr(e),
                }
                print(f"[ERROR] scenario={scenario}, seed={seed}: {repr(e)}")

                # If a partially created work directory exists, remove it in table_only mode.
                if summary is not None and not KEEP_CASE_FILES:
                    work_dir = summary.get("work_dir")
                    if work_dir and os.path.exists(work_dir):
                        shutil.rmtree(work_dir, ignore_errors=True)

            status_rows.append(status)
            pd.DataFrame(status_rows).to_csv(run_status_file, index=False)

            if detail_frames:
                detail_df = pd.concat(detail_frames, ignore_index=True)
                detail_df.to_csv(detail_table_file, index=False)
                build_summary_table(detail_df).to_csv(summary_table_file, index=False)

    # Remove empty temporary root if table_only mode was used.
    tmp_root = SIM_ROOT / "_tmp_cases"
    if not KEEP_CASE_FILES and tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n" + "=" * 80)
    print("RCP-iMATE simulation batch finished.")
    print(f"Run status:       {run_status_file}")
    print(f"Detail table:     {detail_table_file}")
    print(f"Summary table:    {summary_table_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_batch()
