# -*- coding: utf-8 -*-
# @Time    : 2026/3/8
# @Author  : GS / revised with architecture cleanup
# @File    : permutation_test.py
# @Description:
# 完整流程置换检验：
#   1) 打乱标签
#   2) 以置换后的 control_label 重新计算 Z-score
#   3) 用裁剪后的相同特征空间重新构建 LIONESS 单样本网络
#   4) 重新预计算 Top-N 加权网络
#   5) 重新执行持续同调分析
#   6) 保存每次置换的结果文件
#
# 这份脚本与当前 workflow.py 主流程保持一致：
#   preprocess -> calculate_sample_zscore(return_valid_cols=True)
#   -> feature sync trim -> lioness_single_sample_networks
#   -> precompute_topn_networks -> analyze_all_samples_persistence

import os
from datetime import datetime

import numpy as np
import pandas as pd

from data_loader import (
    load_metabolomics_data,
    preprocess_metabolomics_data,
)
from zscore_calculator import calculate_sample_zscore
from network_builder import lioness_single_sample_networks
from persistence import (
    precompute_topn_networks,
    analyze_all_samples_persistence,save_all_metabolite_lifecycles
)
# =========================================================
# 工具函数
# =========================================================
def setup_permutation_output_dirs(base_dir: str) -> dict:
    """创建置换检验输出目录结构"""
    dirs = {
        "base": base_dir,
        "permutation_labels": os.path.join(base_dir, "permutation_labels"),
        "permutation_lifecycle": os.path.join(base_dir, "permutation_lifecycle"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


def save_permuted_labels(sample_names, original_labels, permuted_labels, perm_idx, out_dir):
    """保存某次置换的标签映射"""
    df = pd.DataFrame({
        "sample_name": sample_names,
        "original_label": original_labels,
        "permuted_label": permuted_labels,
    })
    out_file = os.path.join(out_dir, f"permutation_labels_{perm_idx:04d}.csv")
    df.to_csv(out_file, index=False)
    return out_file

# =========================================================
# 单次置换
# =========================================================
def single_permutation_run(
    # csv_file, 
    sample_names,
    processed_data,
    permuted_labels,
    control_label="H",
    top_n_percent=0.10,
    strategies=("older_survives", "younger_survives"),
    network_method="ledoitwolf",
    verbose=False,
):
    """
    单次完整流程置换：
    重新计算 Z-score -> 同步裁剪特征 -> 重新构网 -> 重新 PH
    """
    # 1) 读取与预处理
    # sample_names, _, metabolite_data, _ = load_metabolomics_data(csv_file)
    # processed_data = preprocess_metabolomics_data(metabolite_data)

    # 2) 用置换后的标签重新计算 Z-score，并同步裁剪特征空间
    zscore_matrix, valid_metabolite_names = calculate_sample_zscore(
        processed_data,
        permuted_labels,
        control_label,
        return_valid_cols=True
    )
    processed_data = processed_data.loc[:, valid_metabolite_names].copy()
    metabolite_names = valid_metabolite_names

    # 3) 重新构建单样本网络（与主流程一致）
    single_sample_networks = lioness_single_sample_networks(
        processed_data,
        permuted_labels,
        control_label,
        method=network_method,
        mode="control",
        verbose=verbose
    )

    # 4) 重新预计算 Top-N 网络（与主流程一致）
    weighted_networks, all_sorted_edges, network_stats = precompute_topn_networks(
        single_sample_networks,
        sample_names,
        metabolite_names,
        top_n_percent=top_n_percent,
        output_dir=None,   # 置换时不为每轮保存中间 Top-N 网络文件，避免文件过多
    )

    # 5) 持续同调分析（与主流程一致）
    results = analyze_all_samples_persistence(
        zscore_matrix=zscore_matrix,
        sample_names=sample_names,
        metabolite_names=metabolite_names,
        weighted_networks=weighted_networks,
        all_sorted_edges=all_sorted_edges,
        network_stats=network_stats,
        strategies=list(strategies),
        output_dir=None,   # 置换时不保存主流程那套默认输出，统一由本脚本另存
    )

    return {
        "sample_names": sample_names,
        "labels": np.asarray(permuted_labels),
        "metabolite_names": metabolite_names,
        "zscore_matrix": zscore_matrix,
        "networks": single_sample_networks,
        "weighted_networks": weighted_networks,
        "sorted_edges": all_sorted_edges,
        "network_stats": network_stats,
        "persistence_results": results,
    }


# =========================================================
# 多次置换主流程
# =========================================================
def permutation_workflow(
    csv_file,
    n_permutations=1000,
    control_label="H",
    output_dir="permutation_results",
    top_n_percent=0.10,
    strategies=("older_survives", "younger_survives"),
    network_method="pearson",
    random_seed=42,
    verbose=True,
    save_every=50,
):
    """
    完整流程置换检验主函数

    Parameters
    ----------
    csv_file : str
        输入数据文件
    n_permutations : int
        置换次数
    control_label : str
        置换后用于重新定义参考组的标签名称
    output_dir : str
        输出目录前缀
    top_n_percent : float
        Top-N 边保留比例
    strategies : tuple/list
        持续同调合并策略
    random_seed : int
        随机种子
    verbose : bool
        是否打印详细日志
    save_every : int
        每多少轮打印一次阶段性进度

    Returns
    -------
    permutation_index_df : pd.DataFrame
        每轮置换的元信息索引表
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{output_dir}_{timestamp}"
    dirs = setup_permutation_output_dirs(output_dir)

    # # 读取原始标签，仅用于置换与保存映射
    # sample_names, original_labels, _, _ = load_metabolomics_data(csv_file)
    # original_labels = np.asarray(original_labels)
    
    sample_names, original_labels, metabolite_data, _ = load_metabolomics_data(csv_file)
    original_labels = np.asarray(original_labels)
    processed_data = preprocess_metabolomics_data(metabolite_data)

    rng = np.random.default_rng(random_seed)

    print("=" * 70)
    print("完整流程置换检验")
    print("=" * 70)
    print(f"输入文件: {csv_file}")
    print(f"输出目录: {output_dir}")
    print(f"置换次数: {n_permutations}")
    print(f"Top-N边比例: {top_n_percent:.3f}")
    print(f"合并策略: {list(strategies)}")
    print(f"随机种子: {random_seed}")

    permutation_index_records = []

    for perm_idx in range(1, n_permutations + 1):
        if verbose and (perm_idx == 1 or perm_idx % save_every == 0):
            print("\n" + "-" * 70)
            print(f"[Permutation {perm_idx}/{n_permutations}]")
            print("-" * 70)

        permuted_labels = rng.permutation(original_labels)

        # 保存置换标签
        label_file = save_permuted_labels(
            sample_names=sample_names,
            original_labels=original_labels,
            permuted_labels=permuted_labels,
            perm_idx=perm_idx,
            out_dir=dirs["permutation_labels"]
        )

        # 单次完整流程置换
        run_out = single_permutation_run(
            sample_names=sample_names,
            processed_data=processed_data,
            permuted_labels=permuted_labels,
            control_label=control_label,
            top_n_percent=top_n_percent,
            strategies=strategies,
            network_method=network_method,
            verbose=False,
        )

        results = run_out["persistence_results"]

        # 保存本轮结果
        save_all_metabolite_lifecycles(
            results=results,
            sample_names=run_out["sample_names"],
            labels=run_out["labels"],
            output_dir=dirs["permutation_lifecycle"],
            perm_id=perm_idx
        )

        permutation_index_records.append({
            "perm_idx": perm_idx,
            "label_file": os.path.basename(label_file),
            "n_samples": len(run_out["labels"]),
            "n_features_after_trim": int(run_out["zscore_matrix"].shape[1]),
            "n_group_control": int(np.sum(run_out["labels"] == control_label)),
            "n_group_noncontrol": int(np.sum(run_out["labels"] != control_label)),
            "strategies": ",".join(strategies),
            "top_n_percent": top_n_percent,
            "network_method": network_method,
        })

    permutation_index_df = pd.DataFrame(permutation_index_records)
    permutation_index_file = os.path.join(output_dir, "permutation_index.csv")
    permutation_index_df.to_csv(permutation_index_file, index=False)

    print("\n" + "=" * 70)
    print("置换检验完成")
    print(f"结果目录: {output_dir}")
    print(f"索引文件: {permutation_index_file}")
    print("=" * 70)

    return permutation_index_df


if __name__ == "__main__":
    
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_file = os.path.join(project_dir, "CRCdata", "CRC_data.csv")
    results = permutation_workflow(
        csv_file=csv_file,
        n_permutations=1000, # 置换次数
        control_label="H",
        output_dir=os.path.join(project_dir, "results", "CRC", "permutation_test_1000"),
        top_n_percent=1.0,  # 保留100%的边
        strategies=["younger_survives"],
        network_method="pearson",
        random_seed=42,
        verbose=True,
        save_every=10,
    )
    

    '''
network_method支持:
        - 'pearson'        : 普通 Pearson 相关
        - 'spearman'       : Spearman 秩相关
        - 'ledoitwolf'     : LedoitWolf shrinkage covariance -> correlation
        - 'oas'            : OAS shrinkage covariance -> correlation
        - 'pearson_shrink' : 简单 shrinkage Pearson correlation 
        '''
