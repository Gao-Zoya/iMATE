# -*- coding: utf-8 -*-
# @Time    : 2026/03/14
# @Author  : GS
# @File    : persistence_stats_tests.py
# @Description : 基于持续同调结果的单个 lifecycle 文件上的传统统计检验与多重校正
#
# 输入：all_metabolite_lifecycles_younger_survives.csv
# 输出：*_stats_tests.csv（原始数据 + 宽表统计检验结果列）
#
# 检验内容（每个代谢物，4 个指标）：
#   - Mann-Whitney U 检验（双侧）
#   - 组内标签置换检验（双侧，基于均值差）
#   - BH-FDR 多重校正

import os
import sys
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 公共工具：BH-FDR 校正（供本文件及 permutation_distribution_analysis 导入）
# ============================================================
def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    finite_mask = np.isfinite(pvals)
    finite_p = pvals[finite_mask]
    m = finite_p.size

    if m == 0:
        return qvals
    if m == 1:
        qvals[finite_mask] = finite_p
        return qvals

    order = np.argsort(finite_p)
    ranked = finite_p[order]
    bh = ranked * m / np.arange(1, m + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)

    finite_q = np.empty_like(bh)
    finite_q[order] = bh
    qvals[finite_mask] = finite_q
    return qvals


# ============================================================
# 组内标签置换检验
# ============================================================
def permutation_test_two_groups(
    x: np.ndarray,
    y: np.ndarray,
    n_permutations: int = 1000,
    random_state: int = 42,
) -> float:
    rng = np.random.default_rng(random_state)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    if x.size == 0 or y.size == 0:
        return np.nan

    observed_diff = np.mean(x) - np.mean(y)
    pooled = np.concatenate([x, y])
    n_x = x.size

    count = 0
    for _ in range(n_permutations):
        permuted = rng.permutation(pooled)
        diff = np.mean(permuted[:n_x]) - np.mean(permuted[n_x:])
        if abs(diff) >= abs(observed_diff):
            count += 1

    return (count + 1) / (n_permutations + 1)


# ============================================================
# 单指标两组统计检验
# ============================================================
def compute_group_stats(
    df: pd.DataFrame,
    value_col: str,
    group_col: str = "label",
    control_label: str = "H",
    n_permutations: int = 1000,
    filter_isolated: bool = False,
) -> pd.DataFrame:
    results = []
    for node_name, sub in df.groupby("node_name"):
        if filter_isolated and "is_isolated" in sub.columns:
            sub = sub[~sub["is_isolated"].astype(bool)]
        if sub.empty:
            continue
        ctrl = sub[sub[group_col] == control_label][value_col].astype(float).values
        case = sub[sub[group_col] != control_label][value_col].astype(float).values
        ctrl = ctrl[~np.isnan(ctrl)]; case = case[~np.isnan(case)]
        if ctrl.size == 0 or case.size == 0:
            continue
        try:
            u_stat, p_mw = stats.mannwhitneyu(ctrl, case, alternative="two-sided")
        except ValueError:
            u_stat, p_mw = np.nan, np.nan
        p_perm = permutation_test_two_groups(ctrl, case, n_permutations=n_permutations)
        results.append({"node_name": node_name, "metric": value_col,
                        "u_stat": u_stat, "p_mw": p_mw, "p_perm": p_perm})

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        for p_col in ["p_mw", "p_perm"]:
            raw_p = result_df[p_col].values
            result_df[f"{p_col}_fdr"] = (
                benjamini_hochberg(raw_p) if np.isfinite(raw_p).sum() > 1 else np.nan
            )
    if not result_df.empty:
        result_df["sig_mw_fdr_0.05"] = result_df["p_mw_fdr"] < 0.05
        result_df["sig_perm_fdr_0.05"] = result_df["p_perm_fdr"] < 0.05
    return result_df


# ============================================================
# 主流程
# ============================================================
def run_persistence_stats_pipeline(
    input_csv: str,
    output_csv: str = None,
    control_label: str = "H",
    group_col: str = "label",
    n_permutations: int = 1000,
) -> Dict[str, pd.DataFrame]:
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"输入文件不存在: {input_csv}")

    df = pd.read_csv(input_csv)
    required_cols = ["node_name", group_col, "zscore",
                     "birth_edge_weight", "death_edge_weight", "persistence", "is_isolated"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"输入文件缺少必要列: {col}")

    df_work = df[required_cols].copy()
    df_work["is_isolated"] = df_work["is_isolated"].astype(bool)

    filter_map = {
        "zscore": False, "birth_edge_weight": True,
        "death_edge_weight": True, "persistence": True,
    }
    per_metric_dfs: Dict[str, pd.DataFrame] = {}
    all_results = []

    for col in ["zscore", "birth_edge_weight", "death_edge_weight", "persistence"]:
        print(f"  检验指标: {col} ...")
        metric_df = compute_group_stats(
            df_work, value_col=col, group_col=group_col,
            control_label=control_label, n_permutations=n_permutations,
            filter_isolated=filter_map[col],
        )
        per_metric_dfs[col] = metric_df
        all_results.append(metric_df)

    # 透视成宽表
    long_stats = pd.concat(all_results, axis=0, ignore_index=True)
    wide_parts = []
    for val_col in ["p_mw", "p_mw_fdr", "p_perm", "p_perm_fdr"]:
        if val_col not in long_stats.columns:
            continue
        part = long_stats.pivot_table(
            index="node_name", columns="metric", values=val_col,
            aggfunc="first", observed=True,
        )
        part.columns.name = None
        part.rename(columns={c: f"{c}_{val_col}" for c in part.columns}, inplace=True)
        wide_parts.append(part)

    if wide_parts:
        stats_wide = pd.concat(wide_parts, axis=1).reset_index()
    else:
        stats_wide = pd.DataFrame(columns=["node_name"])

    assert len(df) == len(df_work), "行数不一致，请检查输入文件"
    df_out = df.copy()
    merged_full = df_out.merge(stats_wide, on="node_name", how="left")

    if output_csv is None:
        in_dir, in_name = os.path.split(input_csv)
        base, _ = os.path.splitext(in_name)
        output_csv = os.path.join(in_dir, f"{base}_stats_tests.csv")

    merged_full.to_csv(output_csv, index=False)
    print(f"\n统计检验结果已保存至: {output_csv}")
    print(f"共 {len(merged_full)} 行记录，{len(merged_full.columns)} 列")
    return per_metric_dfs


# ============================================================
if __name__ == "__main__":
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        project_dir,
        "results",
        "CRC",
        "original_lifecycle",
        "all_metabolite_lifecycles_younger_survives.csv",
    )
    run_persistence_stats_pipeline(
        input_csv=input_path, control_label="H",
        group_col="label", n_permutations=1000,
    )
