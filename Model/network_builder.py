# -*- coding: utf-8 -*-
# @Time    : 2025/12/15
# @Author  : GS 
# @File    : network_builder.py
# @Description : LIONESS 单样本网络构建模块

import numpy as np
import pandas as pd
import os
import warnings

try:
    from sklearn.covariance import LedoitWolf, OAS
except Exception:
    LedoitWolf = None
    OAS = None


def _shrinkage_cov_corr(data_array, estimator: str = "ledoitwolf"):
    X = np.asarray(data_array, dtype=float)
    if X.ndim != 2:
        raise ValueError("data_array 必须是二维数组")
    n_samples, n_features = X.shape
    if n_samples <= 1 or n_features == 0:
        return np.zeros((n_features, n_features), dtype=float)

    if estimator == "oas":
        if OAS is None:
            raise ImportError("sklearn 未安装或无法导入，无法使用 OAS shrinkage")
        cov = OAS(assume_centered=False).fit(X).covariance_
    else:
        if LedoitWolf is None:
            raise ImportError("sklearn 未安装或无法导入，无法使用 LedoitWolf shrinkage")
        cov = LedoitWolf(assume_centered=False).fit(X).covariance_

    std = np.sqrt(np.diag(cov))
    std[std == 0] = 1.0
    corr = cov / np.outer(std, std)
    return corr

def _shrinkage_pearson_corr(data_array, alpha=None):
    X = np.asarray(data_array, dtype=float)
    if X.ndim != 2:
        raise ValueError("data_array 必须是二维数组")
    n_samples, n_features = X.shape
    if n_samples <= 1 or n_features == 0:
        return np.zeros((n_features, n_features), dtype=float)
    Xc = X - X.mean(axis=0, keepdims=True)
    denom = max(n_samples - 1, 1)
    S = np.dot(Xc.T, Xc) / denom
    var = np.diag(S)
    if alpha is None:
        alpha = n_features / (denom + n_features)
        alpha = float(np.clip(alpha, 0.0, 1.0))
    T = np.diag(var)
    cov = (1.0 - alpha) * S + alpha * T
    std = np.sqrt(np.diag(cov))
    std[std == 0] = 1.0
    corr = cov / np.outer(std, std)
    return corr

def _compute_reference_corr(data_array, columns, method):
    """
    统一计算参考相关矩阵，并做必要的数值清理。

    Parameters
    ----------
    data_array : np.ndarray
        shape = (n_samples, n_features)
    columns : list-like
        特征名，用于 Spearman 时构建 DataFrame
    method : str
        支持:
        - 'pearson'        : 普通 Pearson 相关
        - 'spearman'       : Spearman 秩相关
        - 'ledoitwolf'     : LedoitWolf shrinkage covariance -> correlation
        - 'oas'            : OAS shrinkage covariance -> correlation
        - 'pearson_shrink' : 简单 shrinkage Pearson correlation

    Returns
    -------
    corr : np.ndarray
        shape = (n_features, n_features)
        对称、对角为 0、NaN 已清理
    """
    if method == "spearman":
        df = pd.DataFrame(data_array, columns=columns)
        corr = df.corr(method="spearman").values

    elif method == "pearson":
        corr = np.corrcoef(data_array.T)

    elif method == "ledoitwolf":
        try:
            corr = _shrinkage_cov_corr(data_array, estimator="ledoitwolf")
        except Exception:
            warnings.warn("LedoitWolf 不可用，回退到 pearson_shrink", RuntimeWarning)
            corr = _shrinkage_pearson_corr(data_array)
    elif method == "oas":
        try:
            corr = _shrinkage_cov_corr(data_array, estimator="oas")
        except Exception:
            corr = _shrinkage_pearson_corr(data_array)

    elif method == "pearson_shrink":
        corr = _shrinkage_pearson_corr(data_array)

    else:
        raise ValueError(f"Unsupported method: {method}")

    corr = np.asarray(corr, dtype=float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    corr = (corr + corr.T) / 2.0
    return corr

def lioness_single_sample_networks(
        data,
        labels=None,
        control_label='H',
        method='pearson',
        mode='all',
        verbose=True
    ):
    """
    使用 LIONESS 方法构建单样本网络。

    Parameters
    ----------
    data : pd.DataFrame
        行 = 样本，列 = 代谢物
    labels : array-like or None
        每个样本的标签；mode='control' 时必需
    control_label : str
        对照组标签
    method : str
        - 'pearson'
        - 'spearman'
        - 'ledoitwolf'
        - 'oas'
        - 'pearson_shrink'
    mode : str
        - 'all'     : 基于全部样本做 leave-one-out
        - 'control' : 基于对照组参考网络
    verbose : bool

    Returns
    -------
    single_networks : dict
        key = sample index
        value = shape (p, p) 的单样本网络矩阵
    """
    valid_methods = {"pearson", "spearman", "ledoitwolf", "oas", "pearson_shrink"}
    if method not in valid_methods:
        raise ValueError(
            f"Unsupported method: {method}. "
            f"Choose from {sorted(valid_methods)}"
        )

    if mode not in {"all", "control"}:
        raise ValueError("mode must be 'all' or 'control'")

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    all_data = data.values
    N, P = all_data.shape

    if verbose:
        print(f"\n=== 构建单样本网络 ===")
        print(f"样本数: {N}, 代谢物数: {P}")
        print(f"方法: {method}")
        print(f"模式: {mode}")

    # ========== Mode 1: 基于全部样本 ==========
    if mode == 'all':
        all_corr = _compute_reference_corr(all_data, data.columns, method)
        single_networks = {}

        for i in range(N):
            loo_data = np.delete(all_data, i, axis=0)
            loo_corr = _compute_reference_corr(loo_data, data.columns, method)

            # LIONESS
            W_i = N * all_corr - (N - 1) * loo_corr
            W_i = np.asarray(W_i, dtype=float)
            W_i = np.nan_to_num(W_i, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(W_i, 0.0)
            W_i = (W_i + W_i.T) / 2.0

            single_networks[i] = W_i

            if verbose and (i + 1) % max(1, N // 10) == 0:
                print(f"  进度: {i+1}/{N}")

    # ========== Mode 2: 基于对照组 ==========
    else:
        if labels is None:
            raise ValueError("mode='control' 时 labels 不能为空")

        labels = np.asarray(labels)
        control_mask = (labels == control_label)

        if control_mask.sum() < 2:
            raise ValueError("对照组样本数不足，至少需要 2 个样本")

        control_data = all_data[control_mask]
        n_control = control_data.shape[0]

        if verbose:
            print(f"对照组标签: {control_label}")
            print(f"对照组样本数: {n_control}")
            print(f"非对照组样本数: {N - n_control}")

        control_corr = _compute_reference_corr(control_data, data.columns, method)
        single_networks = {}

        for i in range(N):
            is_control = control_mask[i]

            if is_control:
                # 对照样本：从对照组 leave-one-out
                control_indices = np.where(control_mask)[0]
                idx_in_control = np.where(control_indices == i)[0][0]

                loo_control_data = np.delete(control_data, idx_in_control, axis=0)
                loo_corr = _compute_reference_corr(loo_control_data, data.columns, method)

                W_i = n_control * control_corr - (n_control - 1) * loo_corr

            else:
                # 非对照样本：加入对照组形成 augmented reference
                augmented_data = np.vstack([control_data, all_data[i:i+1]])
                aug_corr = _compute_reference_corr(augmented_data, data.columns, method)

                W_i = (n_control + 1) * aug_corr - n_control * control_corr

            W_i = np.asarray(W_i, dtype=float)
            W_i = np.nan_to_num(W_i, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(W_i, 0.0)
            W_i = (W_i + W_i.T) / 2.0

            single_networks[i] = W_i

            if verbose and (i + 1) % max(1, N // 10) == 0:
                print(f"  进度: {i+1}/{N}")

    if verbose:
        print(f"\n=== 单样本网络构建完成 ===")

        # 统计边权范围
        all_weights = []
        for i in range(N):
            w = single_networks[i]
            upper = w[np.triu_indices_from(w, k=1)]
            all_weights.extend(upper)

        all_weights = np.array(all_weights, dtype=float)
        abs_weights = np.abs(all_weights)

        # print(f"边权统计:")
        # print(f"  最小值: {all_weights.min():.4f}")
        # print(f"  最大值: {all_weights.max():.4f}")
        # print(f"  绝对值均值: {abs_weights.mean():.4f}")
        # print(f"  绝对值中位数: {np.median(abs_weights):.4f}")
        # print(f"  超出[-1,1]的边数: {(np.abs(all_weights) > 1).sum()} / {len(all_weights)}")

        if mode == 'control' and labels is not None:
            # 分组统计
            control_weights = []
            case_weights = []
            for i, net in single_networks.items():
                upper = net[np.triu_indices_from(net, k=1)]
                if control_mask[i]:
                    control_weights.extend(upper)
                else:
                    case_weights.extend(upper)
            
            if control_weights and case_weights:
                print(f"\n  对照组均值: {np.mean(control_weights):.4f} (std: {np.std(control_weights):.4f})")
                print(f"  病例组均值: {np.mean(case_weights):.4f} (std: {np.std(case_weights):.4f})")
    
    return single_networks


def save_networks(single_sample_networks, sample_names, metabolite_names, output_dir):
    """保存每个样本的网络矩阵到 csv 文件"""
    os.makedirs(output_dir, exist_ok=True)

    for idx, network in single_sample_networks.items():
        fout = os.path.join(output_dir, f"network_{sample_names[idx]}.csv")
        df = pd.DataFrame(network, index=metabolite_names, columns=metabolite_names)
        df.to_csv(fout)

    # print(f"\n已保存 {len(single_sample_networks)} 个单样本网络到: {output_dir}")

def load_networks(network_dir, sample_names):
    """读取保存的网络矩阵"""
    networks = {}

    for idx, name in enumerate(sample_names):
        fpath = os.path.join(network_dir, f"network_{name}.csv")
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, index_col=0)
            networks[idx] = df.values
        else:
            print(f"警告：未找到 {fpath}")

    # print(f"\n已加载 {len(networks)} 个单样本网络")
    return networks


def get_network_statistics(single_sample_networks, sample_names, labels):
    """统计每个样本网络的结构信息"""

    stats = []

    for idx, net in single_sample_networks.items():
        net = np.asarray(net, dtype=float)

        # 只统计上三角非对角元素，避免对角线和重复边
        upper_idx = np.triu_indices_from(net, k=1)
        upper_weights = net[upper_idx]
        upper_abs = np.abs(upper_weights)

        positive_weights = upper_weights[upper_weights > 0]
        negative_weights = upper_weights[upper_weights < 0]

        stat = {
            "sample_idx": idx,
            "sample_name": sample_names[idx],
            "label": labels[idx],

            "mean_abs_weight": upper_abs.mean() if upper_abs.size else 0.0,
            "median_abs_weight": np.median(upper_abs) if upper_abs.size else 0.0,
            "max_abs_weight": upper_abs.max() if upper_abs.size else 0.0,
            "min_abs_weight": upper_abs[upper_abs > 0].min() if np.any(upper_abs > 0) else 0.0,
            "std_abs_weight": upper_abs.std() if upper_abs.size else 0.0,

            "n_positive": int((upper_weights > 0).sum()),
            "n_negative": int((upper_weights < 0).sum()),

            "mean_positive_weight": positive_weights.mean() if positive_weights.size else 0.0,
            "mean_negative_weight": negative_weights.mean() if negative_weights.size else 0.0,
        }

        stats.append(stat)


    return pd.DataFrame(stats)
