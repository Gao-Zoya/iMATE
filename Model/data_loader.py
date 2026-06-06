# -*- coding: utf-8 -*-
# @Time    : 2025/11/25 
# @Author  : GS
# @File    : data_loader.py
# @Description :  数据加载和预处理模块

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

def load_metabolomics_data(csv_file):
    """
    读取代谢组学CSV文件

    csv_file : str
        CSV文件路径，格式要求：
        第一列：样本名
        第二列：标签（ 'healthy', 'disease'）
        第三列开始：代谢物浓度数据
    
    """
    df = pd.read_csv(csv_file)
    sample_names = df.iloc[:, 0].values
    labels = df.iloc[:, 1].values
    metabolite_data = df.iloc[:, 2:]
    
    # print(f"\n样本数量: {len(sample_names)}")
    # print(f"代谢物数量: {metabolite_data.shape[1]}")
    # print(f"标签分布:\n{pd.Series(labels).value_counts()}")
    
    return sample_names, labels, metabolite_data, df

def preprocess_metabolomics_data(
    metabolite_data,
    log_transform=True,
    fill_missing=True,
    pseudo_value='auto',
    knn_neighbors=5
):
    """
    缺失值填充 + log10变换
    """

    df = metabolite_data.copy()

    # 步骤1：先转换为数值型
    # 非数值内容会被转为 NaN，然后统一由 KNN 填补
    df = df.apply(pd.to_numeric, errors='coerce')

    if df.notna().sum().sum() == 0:
        raise ValueError("代谢物矩阵全为空或无法转换为数值")

    # 步骤2：检查负值
    # 当前函数默认输入是非负浓度/峰面积数据
    min_val = np.nanmin(df.values)
    if log_transform and min_val < 0:
        raise ValueError("检测到负值，当前 preprocess_metabolomics_data 仅适用于非负浓度数据")

    # 步骤3：缺失值处理，使用 KNNImputer
    if fill_missing:
        missing_values = df.isnull().sum().sum()

        if missing_values > 0:
            imputer = KNNImputer(
                n_neighbors=knn_neighbors,
                weights="distance"
            )

            df_imputed = imputer.fit_transform(df)

            df = pd.DataFrame(
                df_imputed,
                index=df.index,
                columns=df.columns
            )

            print(f"检测到缺失值 {missing_values} 个，已使用 KNN 填补。")
        else:
            print("无缺失值。")

    # 再次检查是否仍有 NaN
    if df.isnull().sum().sum() > 0:
        raise ValueError("KNN 填补后仍存在缺失值，请检查是否存在整列缺失的代谢物。")

    # 步骤4：伪零修正 + log10 变换
    if log_transform:
        if pseudo_value == 'auto':
            positive_values = df.values[df.values > 0]

            if positive_values.size == 0:
                raise ValueError("未检测到正值，无法自动计算伪零修正值。")

            min_positive = np.min(positive_values)
            pseudo = min_positive / 2
        else:
            pseudo = float(pseudo_value)

        # 只要做 log，就统一加 pseudo，保持和你原代码逻辑一致
        df = df + pseudo
        print(f"已添加伪零修正值: {pseudo:.2e}")

        df_log = np.log10(df)

        if np.isinf(df_log.values).sum() > 0:
            raise ValueError("log10 变换后产生无穷值，请检查零值或负值处理。")

        print("已执行 log10 变换")
        return df_log

    else:
        print("跳过 log10 变换")
        return df


def save_processed_data(processed_data, sample_names, labels, output_file):
    """
    保存预处理后的数据
    """
    df_output = processed_data.copy()
    df_output.insert(0, 'Sample', sample_names)
    df_output.insert(1, 'Label', labels)
    df_output.to_csv(output_file, index=False)
    print(f"\n已保存预处理数据: {output_file}")