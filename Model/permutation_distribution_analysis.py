# -*- coding: utf-8 -*-
# @Time    : 2026/03/14
# @Author  : GS
# @File    : permutation_distribution_analysis.py
# @Description : 置换分布分析 —— 计算真实组间差值在置换零分布中的经验p值
#
# 前置条件：
#   1. workflow.py 已运行，生成：
#      all_metabolite_lifecycles_younger_survives.csv
#   2. permutation_test.py（1000次）已运行，生成：
#      permutation_lifecycle/all_metabolite_lifecycles_perm_????_younger_survives.csv
#    生成 *_stats_tests.csv 版本，并设置 use_stats_tests=True）
#
# 输出文件（在 output_dir 下）：
#   permutation_distribution_{metric}.csv     逐节点经验p值
#   permutation_all_pvalues.csv               所有指标汇总宽表
#   permutation_distribution_summary.csv      各指标显著节点数摘要
#   permutation_consistent_significant_nodes.csv  跨指标一致显著节点
#   metric_distributions/                     各类图表

import os
import sys
from glob import glob

import numpy as np
import pandas as pd
from scipy import stats

from persistence_stats_tests import benjamini_hochberg


# ============================================================
# 数据加载
# ============================================================
def infer_strategy_from_path(path: str) -> str:
    """Infer persistence strategy from a lifecycle file path."""
    filename = os.path.basename(path)
    for strategy in ("older_survives", "younger_survives"):
        if strategy in filename:
            return strategy
    return "younger_survives"


def load_lifecycle_files(permutation_dir: str, strategy: str = "younger_survives") -> dict:
    """加载所有置换的生命周期文件。

    文件名格式：
        all_metabolite_lifecycles_perm_????_younger_survives.csv
    """
    pattern = os.path.join(
        permutation_dir,
        f'all_metabolite_lifecycles_perm_????_{strategy}.csv'
    )
    files = sorted(glob(pattern))
    perm_data = {}
    for f in files:
        parts = os.path.basename(f).replace('.csv', '').split('_')
        try:
            perm_id = int(parts[4])
        except (ValueError, IndexError):
            continue
        perm_data[perm_id] = pd.read_csv(f)

    print(f"加载了 {len(perm_data)} 个置换结果文件（目录：{permutation_dir}）")
    if len(perm_data) == 0:
        print("  警告：未找到匹配文件，请确认路径和文件名格式。")
        available = sorted(glob(os.path.join(
            permutation_dir,
            'all_metabolite_lifecycles_perm_????_*.csv',
        )))
        if available:
            examples = ', '.join(os.path.basename(f) for f in available[:3])
            print(f"  Found {len(available)} lifecycle files, but none matched strategy='{strategy}'. Examples: {examples}")
    return perm_data


def load_original_lifecycle(original_file: str) -> pd.DataFrame:
    if not os.path.exists(original_file):
        raise FileNotFoundError(f"原始结果文件不存在: {original_file}")
    df = pd.read_csv(original_file)
    print(f"加载原始结果文件: {original_file}")
    print(f"  行数: {len(df)}, 代谢物数: {df['node_name'].nunique()}")
    return df


# ============================================================
# 核心统计计算
# ============================================================
def _group_mean_diff(df, value_col, group_col='label',
                     disease_label='C', healthy_label='H') -> pd.Series:
    """每个节点的组间均值差（疾病 - 健康）。"""
    d_mean = df[df[group_col] == disease_label].groupby('node_name')[value_col].mean()
    h_mean = df[df[group_col] == healthy_label].groupby('node_name')[value_col].mean()
    return d_mean - h_mean


# ============================================================
# 主分析函数
# ============================================================
def analyze_permutation_distribution(
    original_file: str,
    permutation_dir: str,
    metrics: list = None,
    output_dir: str = None,
    disease_label: str = 'C',
    healthy_label: str = 'H',
    save_perm_diffs: bool = False,
    strategy: str = None,
) -> dict:
    """分析置换零分布，计算真实值的经验p值。

    Parameters
    ----------
    original_file : str
        真实标签的生命周期文件（或其 _stats_tests 版本）。
    permutation_dir : str
        置换 lifecycle 文件所在目录。
    metrics : list
        分析指标，默认 ['zscore', 'birth_edge_weight', 'death_edge_weight']。
    output_dir : str
        输出目录，默认与 permutation_dir 同级的 distribution_analysis 子目录。
    disease_label : str  健康组标签，默认 'C'。
    healthy_label : str  对照组标签，默认 'H'。
    Returns
    -------
    dict : {metric: {'analysis': DataFrame, 'perm_diffs': DataFrame,
                     'original_diff': Series}}
    """
    if metrics is None:
        metrics = ['zscore', 'birth_edge_weight', 'death_edge_weight', 'persistence']

    if output_dir is None:
        output_dir = permutation_dir
    os.makedirs(output_dir, exist_ok=True)

    original_df = load_original_lifecycle(original_file)
    if strategy is None:
        strategy = infer_strategy_from_path(original_file)
    perm_data = load_lifecycle_files(permutation_dir, strategy=strategy)

    if len(perm_data) == 0:
        print("错误：未找到置换结果文件，分析终止。")
        return {}

    # 检查所需指标列是否存在
    for metric in metrics:
        if metric not in original_df.columns:
            raise ValueError(
                f"原始文件中不存在列 '{metric}'，当前可用列：{list(original_df.columns)}"
            )

    perm_ids  = sorted(perm_data.keys())
    n_perms   = len(perm_ids)
    all_nodes = sorted(original_df['node_name'].unique())

    print(f"\n分析参数: 置换次数={n_perms}, 代谢物数={len(all_nodes)}, 指标={metrics}")

    results = {}

    for metric in metrics:
        print(f"\n{'='*60}\n分析指标: {metric}\n{'='*60}")

        original_diff = _group_mean_diff(
            original_df, metric, disease_label=disease_label, healthy_label=healthy_label)

        # 置换差值矩阵：index=node_name, columns=perm_id
        perm_diffs = pd.DataFrame(index=all_nodes, columns=perm_ids, dtype=float)
        for perm_id in perm_ids:
            diff = _group_mean_diff(
                perm_data[perm_id], metric,
                disease_label=disease_label, healthy_label=healthy_label)
            perm_diffs[perm_id] = diff.reindex(all_nodes)

        analysis_results = []
        for node in all_nodes:
            if node not in original_diff.index:
                continue
            obs_diff    = original_diff[node]
            perm_values = perm_diffs.loc[node].dropna().values
            if len(perm_values) == 0:
                continue

            perm_mean   = np.mean(perm_values)
            perm_std    = np.std(perm_values)
            perm_median = np.median(perm_values)

            # 双尾经验p值
            n_extreme   = np.sum(np.abs(perm_values) >= np.abs(obs_diff))
            empirical_p = (n_extreme + 1) / (n_perms + 1)

            # 单尾经验p值
            if obs_diff > 0:
                p_onetail = (np.sum(perm_values >= obs_diff) + 1) / (n_perms + 1)
            else:
                p_onetail = (np.sum(perm_values <= obs_diff) + 1) / (n_perms + 1)

            percentile = stats.percentileofscore(perm_values, obs_diff)
            z_score    = (obs_diff - perm_mean) / perm_std if perm_std > 0 else 0.0
            direction  = 'up' if obs_diff > 0 else ('down' if obs_diff < 0 else 'none')

            analysis_results.append({
                'node_name':            node,
                'observed_diff':        obs_diff,
                'direction':            direction,
                'perm_mean':            perm_mean,
                'perm_std':             perm_std,
                'perm_median':          perm_median,
                'perm_min':             np.min(perm_values),
                'perm_max':             np.max(perm_values),
                'percentile':           percentile,
                'z_score':              z_score,
                'empirical_p_twotail':  empirical_p,
                'empirical_p_onetail':  p_onetail,
            })

        result_df = pd.DataFrame(analysis_results).sort_values(
            'empirical_p_twotail').reset_index(drop=True)

        # BH-FDR 校正
        for p_col in ['empirical_p_twotail', 'empirical_p_onetail']:
            raw_p = result_df[p_col].values
            result_df[f'{p_col}_fdr'] = (
                benjamini_hochberg(raw_p) if np.isfinite(raw_p).sum() > 1 else np.nan)

        # 显著性标记列
        result_df['sig_fdr_0.05'] = result_df['empirical_p_twotail_fdr'] < 0.05
        result_df['sig_fdr_0.01'] = result_df['empirical_p_twotail_fdr'] < 0.01
        result_df['sig_up_fdr']   = result_df['sig_fdr_0.05'] & (result_df['observed_diff'] > 0)
        result_df['sig_down_fdr'] = result_df['sig_fdr_0.05'] & (result_df['observed_diff'] < 0)
        print(f"  显著节点数 (FDR<0.05): {result_df['sig_fdr_0.05'].sum()}")
        print(f"  显著节点数 (FDR<0.01): {result_df['sig_fdr_0.01'].sum()}")
        print(f"\n  最显著的10个节点:")
        print(result_df.head(10)[
            ['node_name', 'observed_diff', 'perm_mean',
             'percentile', 'z_score', 'empirical_p_twotail']
        ].to_string(index=False))

        # 保存逐节点结果
        out_file = os.path.join(output_dir, f'permutation_distribution_{metric}.csv')
        result_df.to_csv(out_file, index=False)
        print(f"\n  结果已保存: {out_file}")

        # 可选：保存置换差值矩阵（默认关闭，体积大）
        if save_perm_diffs:
            diffs_file = os.path.join(output_dir, f'permutation_diffs_{metric}.csv')
            perm_diffs.to_csv(diffs_file)
            print(f"  置换差值矩阵已保存: {diffs_file}")

        results[metric] = {
            'analysis':      result_df,
            'perm_diffs':    perm_diffs,
            'original_diff': original_diff,
        }

    # 汇总摘要 + 绘图
    _generate_summary(results, output_dir)
    # _identify_consistent_significant_nodes(results, output_dir)
    # _plot_distributions(results, output_dir)
    # _plot_volcano(results, output_dir)
    # _plot_percentile_heatmap(results, output_dir)

    return results


# ============================================================
# 汇总文件
# ============================================================
def _generate_summary(results: dict, output_dir: str):
    # 各指标显著节点数摘要
    summary_rows = []
    for metric, data in results.items():
        df = data['analysis']
        summary_rows.append({
            'metric':                   metric,
            'n_nodes':                  len(df),
            'n_sig_fdr_0.05':           int(df['sig_fdr_0.05'].sum()),
            'n_sig_fdr_0.01':           int(df['sig_fdr_0.01'].sum()),
            'mean_abs_observed_diff':   df['observed_diff'].abs().mean(),
            'mean_abs_perm_diff':       df['perm_mean'].abs().mean(),
            'mean_percentile':          df['percentile'].mean(),
            'mean_abs_zscore':          df['z_score'].abs().mean(),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_file = os.path.join(output_dir, 'permutation_distribution_summary.csv')
    summary_df.to_csv(summary_file, index=False)
    print(f"\n{'='*60}\n综合摘要\n{'='*60}")
    print(summary_df.to_string(index=False))
    print(f"\n摘要已保存: {summary_file}")

    # 所有指标汇总P值宽表（每节点一行）
    all_nodes = sorted({
        node
        for data in results.values()
        for node in data['analysis']['node_name']
    })

    combined: dict = {'node_name': all_nodes}
    for metric, data in results.items():
        df = data['analysis'].set_index('node_name')
        col_map = [
            ('observed_diff',           f'{metric}_observed_diff'),
            ('perm_mean',               f'{metric}_perm_mean'),
            ('empirical_p_twotail',     f'{metric}_p_twotail'),
            ('empirical_p_twotail_fdr', f'{metric}_p_twotail_fdr'),
            ('empirical_p_onetail',     f'{metric}_p_onetail'),
            ('empirical_p_onetail_fdr', f'{metric}_p_onetail_fdr'),
            ('percentile',              f'{metric}_percentile'),
            ('z_score',                 f'{metric}_zscore'),
            ('direction',               f'{metric}_direction'),
            ('sig_fdr_0.05',            f'{metric}_sig_fdr_0.05'),
            ('sig_up_fdr',              f'{metric}_sig_up_fdr'),
            ('sig_down_fdr',            f'{metric}_sig_down_fdr'),
        ]
        for src, dst in col_map:
            if src in df.columns:
                combined[dst] = [df.loc[n, src] if n in df.index else np.nan for n in all_nodes]

    combined_df = pd.DataFrame(combined)
    sig_cols = [c for c in combined_df.columns if c.endswith('_sig_fdr_0.05')]
    up_cols  = [c for c in combined_df.columns if c.endswith('_sig_up_fdr')]
    dn_cols  = [c for c in combined_df.columns if c.endswith('_sig_down_fdr')]
    combined_df['n_sig_metrics'] = combined_df[sig_cols].sum(axis=1)
    combined_df['n_sig_up']      = combined_df[up_cols].sum(axis=1)
    combined_df['n_sig_down']    = combined_df[dn_cols].sum(axis=1)
    combined_df.sort_values('n_sig_metrics', ascending=False, inplace=True)

    pvalues_file = os.path.join(output_dir, 'permutation_all_pvalues.csv')
    combined_df.to_csv(pvalues_file, index=False)
    print(f"汇总P值文件已保存: {pvalues_file}")

    n_metrics = len(results)
    print(f"\n显著节点统计 (p<0.05):")
    for n in range(n_metrics, 0, -1):
        print(f"  在 {n} 个及以上指标中显著: {(combined_df['n_sig_metrics'] >= n).sum()} 个节点")
    print(f"  显著上调节点数: {(combined_df['n_sig_up'] > 0).sum()}")
    print(f"  显著下调节点数: {(combined_df['n_sig_down'] > 0).sum()}")

# ============================================================
if __name__ == "__main__":
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    run_dir = os.path.join(project_dir, "results", "CRC")
    permutation_dir = os.path.join(run_dir, "permutation_test", "permutation_lifecycle")
    original_file = os.path.join(run_dir, "original_lifecycle", "all_metabolite_lifecycles_younger_survives.csv")
    output_dir = os.path.join(run_dir, "distribution_analysis")

    results = analyze_permutation_distribution(
        original_file=original_file,
        permutation_dir=permutation_dir,
        metrics=['zscore', 'birth_edge_weight', 'death_edge_weight', 'persistence'],
        output_dir=output_dir,
        disease_label='C',
        healthy_label='H',
        save_perm_diffs=False,
    )

    if results:
        print("\n" + "=" * 60 + "\n分析完成！\n" + "=" * 60)
