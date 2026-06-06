# -*- coding: utf-8 -*-
# @Time    : 2025/11/25 
# @Author  : GS
# @File    : zscore_calculator.py
# @Description :  Z-score扰动得分计算模块

import pandas as pd
import numpy as np


def calculate_sample_zscore(data, labels, control_label='H', return_valid_cols=False):
    """
    以健康组为基准，计算每个样本中每个变量的 Z-score 扰动得分。

    Z-score = (X_sample - mean_control) / std_control

    Parameters
    ----------
    data : pd.DataFrame
        样本 × 代谢物矩阵
    labels : array-like
        样本标签
    control_label : str
        对照组标签
    return_valid_cols : bool
        是否返回保留下来的特征列名

    Returns
    -------
    zscore_matrix : pd.DataFrame
    valid_cols(optional) : list[str]
    """
    labels = np.asarray(labels)
    control_mask = (labels == control_label)

    n_control = int(control_mask.sum())
    if n_control < 2:
        raise ValueError(f"control_label={control_label} 的对照样本数不足，至少需要 2 个，当前为 {n_control}")

    control_data = data.loc[control_mask]

    print(f"\n健康组样本数: {control_mask.sum()}")

    # ddof=1 与 pandas std 默认样本标准差一致，写清楚更稳
    control_mean = control_data.mean(axis=0)
    control_std = control_data.std(axis=0, ddof=1)

    # 标准差为0的变量先置为 NaN，后面整体剔除
    control_std = control_std.replace(0, np.nan)

    zscore_matrix = (data - control_mean) / control_std

    # 移除全列均为 NaN 的特征
    valid_cols_mask = ~zscore_matrix.isnull().all(axis=0)
    zscore_matrix = zscore_matrix.loc[:, valid_cols_mask].copy()

    n_removed = (~valid_cols_mask).sum()
    if n_removed > 0:
        print(f"移除了 {n_removed} 个常数代谢物（标准差为0）")

    print(f"\n第二步完成：计算了 {zscore_matrix.shape[0]} 个样本的Z-score扰动得分")
    print(f"有效代谢物数量: {zscore_matrix.shape[1]}")
    print(f"Z-score范围: [{zscore_matrix.min().min():.2f}, {zscore_matrix.max().max():.2f}]")

    if return_valid_cols:
        return zscore_matrix, zscore_matrix.columns.tolist()
    return zscore_matrix


def save_zscore_matrix(zscore_matrix, sample_names, labels, output_file):
    """
    保存 Z-score 矩阵
    """
    df_output = zscore_matrix.copy()
    df_output.insert(0, 'Sample', sample_names)
    df_output.insert(1, 'Label', labels)
    df_output.to_csv(output_file, index=False)
    print(f"\n已保存Z-score矩阵: {output_file}")
