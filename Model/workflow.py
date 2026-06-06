# -*- coding: utf-8 -*-
# @Time    : 2026/3/8
# @Author  : GS
# @File    : workflow.py
# @Description: 完整工作流程,按边权重进行持续同调过滤,并保存过程文件


import os
from datetime import datetime

from data_loader import (
    load_metabolomics_data, 
    preprocess_metabolomics_data,
    save_processed_data
)
from zscore_calculator import (
    calculate_sample_zscore,
    save_zscore_matrix
)
from network_builder import (
    lioness_single_sample_networks,
    save_networks,
    get_network_statistics
)
from persistence import (
    precompute_topn_networks,
    analyze_all_samples_persistence,
    save_persistence_results,
    save_all_metabolite_lifecycles
)
from visualization import (
    plot_multiple_barcodes,
    plot_persistence_summary
)


def setup_output_directories(base_dir):
    """创建输出目录结构"""
    dirs = {
        'base': base_dir,
        'networks': os.path.join(base_dir, 'single_sample_networks'),
        'weighted_topn_networks': os.path.join(base_dir, 'weighted_topn_networks'),
        'metabolite_lifecycle': os.path.join(base_dir, 'metabolite_lifecycle'),
        'barcodes': os.path.join(base_dir, 'barcodes'),
    }
    
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    return dirs


def main_workflow(csv_file, control_label='H', 
                 output_dir='results', plot_samples=5, 
                 strategies=['older_survives', 'younger_survives'],
                 top_n_percent=0.10,
                 network_method='ledoitwolf',
                 verbose=True):
    """
    完整分析流程
    
    核心逻辑:
    1. 按边权重降序添加边
    2. 节点birth = 激活该节点的边权重
    3. 节点death = 导致合并的边权重
    4. 持续性 = birth_edge_weight - death_edge_weight
    5. Z-score仅作为节点属性保留
    
    Parameters:
    -----------
    csv_file : str
        输入的CSV文件路径
    control_label : str
        健康组的标签名称
    output_dir : str
        结果输出的根目录
    plot_samples : int
        绘制Barcode图的样本数量
    strategies : list
        要测试的合并策略列表
        - 'older_survives': birth更大的组件存活(更强的边)
        - 'younger_survives': birth更小的组件存活(更弱的边)
    top_n_percent : float
        保留的边的百分比(0.05-0.20推荐)
    verbose : bool
        是否显示详细进度
    
    Returns:
    --------
    results_dict : dict
        包含所有分析结果的字典
    """
    # 创建带时间戳的输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f"{output_dir}_{timestamp}"
    dirs = setup_output_directories(output_dir)
    
    print("="*70)
    print("代谢组学持续同调分析流程 ")
    print("="*70)
    print(f"\n输出目录: {output_dir}")
    print(f"策略: Top-N边 (保留前{top_n_percent*100:.1f}%的边,保留权重)")
    print(f"过滤方式: 按边权重降序添加边")
    print(f"节点生命周期: birth和death都基于边权重")
    print(f"Z-score: 仅作为节点属性保留")
    
    # ===== 第一步:读取和预处理数据 =====
    print("\n" + "="*70)
    print("[第一步] 数据读取和预处理")
    print("="*70)
    sample_names, labels, metabolite_data, _ = load_metabolomics_data(csv_file)
    processed_data = preprocess_metabolomics_data(metabolite_data)
    
    # 保存预处理后的数据
    processed_file = os.path.join(output_dir, 'preprocessed_data.csv')
    save_processed_data(processed_data, sample_names, labels, processed_file)
    
    # ===== 第二步:计算Z-score扰动得分 =====
    print("\n" + "="*70)
    print("[第二步] 计算单样本Z-score扰动得分")
    print("="*70)
    zscore_matrix, valid_metabolite_names = calculate_sample_zscore(
        processed_data,
        labels,
        control_label,
        return_valid_cols=True
    )
    processed_data = processed_data.loc[:, valid_metabolite_names].copy()
    metabolite_names = valid_metabolite_names
    # 保存Z-score矩阵
    zscore_file = os.path.join(output_dir, 'zscore_matrix.csv')
    save_zscore_matrix(zscore_matrix, sample_names, labels, zscore_file)
    
    # ===== 第三步:构建单样本网络 =====
    print("\n" + "="*70)
    print("[第三步] 使用LIONESS构建单样本网络")
    print("="*70)
    single_sample_networks = lioness_single_sample_networks(
        processed_data, labels, control_label, 
        method=network_method, mode='control', verbose=verbose
    )
    
    # 保存单样本网络
    save_networks(single_sample_networks, sample_names, metabolite_names, dirs['networks'])
    
    # 保存网络统计信息
    network_stats_df = get_network_statistics(single_sample_networks, sample_names, labels)
    network_stats_file = os.path.join(output_dir, 'network_statistics.csv')
    network_stats_df.to_csv(network_stats_file, index=False)
    print(f"\n保存网络统计: {network_stats_file}")
    
    # ===== 第三步B:预计算Top-N边网络(保留权重) =====
    print("\n" + "="*70)
    print("[第三步B] 预计算Top-N边网络(保留权重)")
    print("="*70)
    weighted_networks, all_sorted_edges, network_stats = precompute_topn_networks(
        single_sample_networks, sample_names, metabolite_names,
        top_n_percent=top_n_percent, output_dir=output_dir
    )
    
    # ===== 第四步:持续同调分析(按边权重过滤) =====
    print("\n" + "="*70)
    print("[第四步] 持续同调过滤分析(按边权重)")
    
    results = analyze_all_samples_persistence(
        zscore_matrix, sample_names, metabolite_names,
        weighted_networks, all_sorted_edges, network_stats,
        strategies=strategies,
        output_dir=output_dir
    )
    
    # 保存持续同调结果
    save_persistence_results(results, labels, output_dir)
    
    # 保存所有样本的代谢物生命周期汇总
    save_all_metabolite_lifecycles(results, sample_names, labels, output_dir, perm_id=None)
    
    # ===== 第五步:可视化 =====
    print("\n" + "="*70)
    print("[第五步] 可视化结果")
    print("="*70)
    
    # Barcode图
    for strategy in strategies:
        plot_multiple_barcodes(
            results, sample_names, labels,
            sample_indices=range(min(plot_samples, len(sample_names))),
            strategy=strategy,
            output_dir=output_dir
        )
        
    print("\n" + "="*70)
    print("分析完成!所有结果已保存到:", output_dir)
    print("="*70)
        
    return {
        'zscore_matrix': zscore_matrix,
        'networks': single_sample_networks,
        'weighted_networks': weighted_networks,
        'sorted_edges': all_sorted_edges,
        'persistence_results': results,
        'sample_names': sample_names,
        'labels': labels,
        'metabolite_names': metabolite_names,
        'output_dir': output_dir
    }