# -*- coding: utf-8 -*-
# @Time    : 2026/3/8
# @Author  : GS
# @File    : network_utils.py
# @Description: 提取Top-N边并保留权

import numpy as np
import pandas as pd
import os

def extract_topn_edges(network_matrix, top_n_percent=0.10, verbose=False):
    """
    提取权重绝对值最大的Top-N%边,保留原始权重,返回边列表(按权重降序排列)用于持续同调过滤
    """
    n_features = network_matrix.shape[0]
    
    # 验证输入
    if network_matrix.shape[0] != network_matrix.shape[1]:
        raise ValueError("network_matrix 必须是方阵")
    
    if not 0 < top_n_percent <= 1:
        raise ValueError("top_n_percent 必须在 (0, 1] 范围内")
    
    # 复制网络矩阵
    network = network_matrix.copy()
    np.fill_diagonal(network, 0)  # 移除自环
    
    # ===== 提取上三角的所有边 =====
    edges = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            if network[i, j] != 0:  # 只考虑非零边
                abs_weight = abs(network[i, j])
                edges.append((i, j, network[i, j], abs_weight))
    
    # 按权重绝对值降序排序
    edges.sort(key=lambda x: -x[3])
    
    # ===== 计算要保留的边数 =====
    total_edges = len(edges)
    if total_edges == 0:
        target_edges = 0
    else:
        target_edges = int(np.ceil(total_edges * top_n_percent))
        target_edges = max(1, target_edges) # 至少保留1条边
    
    if verbose:
        print(f"\n[Top-N边提取(保留权重)]")
        print(f"  节点数: {n_features}")
        print(f"  上三角非零边数: {total_edges}")
        print(f"  目标保留边数: {target_edges} ({top_n_percent*100:.1f}%)")
        if target_edges > 0 and target_edges <= len(edges):
            print(f"  权重阈值: >= {edges[target_edges-1][3]:.6f}")
    
    # ===== 构建保留权重的稀疏网络 =====
    weighted_network = np.zeros((n_features, n_features), dtype=float)
    sorted_edges = edges[:target_edges]
    
    for i, j, weight, abs_weight in sorted_edges:
        weighted_network[i, j] = weight
        weighted_network[j, i] = weight  # 保持对称性
    
    # ===== 计算网络统计信息 =====
    abs_weights = [e[3] for e in sorted_edges]
    node_degrees = (weighted_network != 0).sum(axis=0)
    connected_nodes = np.where(node_degrees > 0)[0]
    isolated_nodes = np.where(node_degrees == 0)[0]
    max_possible_edges = n_features * (n_features - 1) / 2

    stats = {
        'n_features': n_features,
        'total_edges': total_edges,
        'edges_used': len(sorted_edges),
        'retention_ratio_nonzero': len(sorted_edges) / total_edges if total_edges > 0 else 0.0,
        'graph_density': len(sorted_edges) / max_possible_edges if max_possible_edges > 0 else 0.0,
        'connected_nodes': len(connected_nodes),
        'isolated_nodes': len(isolated_nodes),
        'min_degree': int(node_degrees.min()),
        'max_degree': int(node_degrees.max()),
        'mean_degree': float(node_degrees.mean()),
        'std_degree': float(node_degrees.std()),
        'weight_threshold': sorted_edges[-1][3] if sorted_edges else 0,
        'max_weight': sorted_edges[0][3] if sorted_edges else 0,
        'mean_weight': float(np.mean(abs_weights)) if abs_weights else 0,
        'median_weight': float(np.median(abs_weights)) if abs_weights else 0,
        'node_degrees_array': node_degrees,
        'isolated_nodes_indices': isolated_nodes,
        'connected_nodes_indices': connected_nodes
    }
    
    if verbose:
        print(f"\n[网络统计]")
        print(f"  实际使用边数: {stats['edges_used']}")
        print(f"  边密度: {stats['edge_density']*100:.2f}%")
        print(f"  连接节点数: {stats['connected_nodes']}/{n_features}")
        print(f"  孤立节点数: {stats['isolated_nodes']}")
        print(f"  度统计: min={stats['min_degree']}, max={stats['max_degree']}, "
              f"mean={stats['mean_degree']:.2f}, std={stats['std_degree']:.2f}")
        print(f"  权重绝对值范围: [{stats['weight_threshold']:.6f}, {stats['max_weight']:.6f}]")
        print(f"  平均权重绝对值: {stats['mean_weight']:.6f}")
    
    return weighted_network, sorted_edges, stats


def batch_extract_topn_edges(single_sample_networks, sample_names, 
                             top_n_percent=0.10, verbose=False):
    """
    批量提取多个单样本的Top-N边(保留权重)
    """
    weighted_networks = {}
    all_sorted_edges = {}
    stats_list = []
    # 额外保存每个样本的完整统计信息(包含数组字段),供持续同调过滤使用
    network_stats = {}
    
    print(f"\n{'='*60}")
    print(f"开始批量提取 Top-{top_n_percent*100:.1f}% 边(保留权重)")
    print(f"{'='*60}")
    print(f"总样本数: {len(single_sample_networks)}")
    
    for idx, network in single_sample_networks.items():
        if verbose:
            print(f"\n{'='*60}")
            print(f"样本 {idx}: {sample_names[idx]}")
            print(f"{'='*60}")
        
        weighted_net, sorted_edges, stats = extract_topn_edges(
            network, 
            top_n_percent=top_n_percent, 
            verbose=verbose
        )
        
        weighted_networks[idx] = weighted_net
        all_sorted_edges[idx] = sorted_edges
        
        # 添加样本信息
        stats['sample_idx'] = idx
        stats['sample_name'] = sample_names[idx]
        stats_list.append(stats)
        # 保留完整stats字典,后续需要其中的 node_degrees_array / isolated_nodes_indices 等字段
        network_stats[idx] = stats
        
        if not verbose and (idx + 1) % 10 == 0:
            print(f"  进度: {idx+1}/{len(single_sample_networks)}")
    
    # 汇总统计
    all_stats = pd.DataFrame(stats_list)

    cols_order = [
        'sample_idx', 'sample_name',
        'n_features', 'total_edges', 'edges_used',
        'retention_ratio_nonzero', 'graph_density',
        'connected_nodes', 'isolated_nodes',
        'min_degree', 'max_degree', 'mean_degree', 'std_degree',
        'weight_threshold', 'max_weight', 'mean_weight', 'median_weight'
    ]

    # 只保留当前实际存在的列，避免后续再因为列名没同步而报错
    cols_order = [c for c in cols_order if c in all_stats.columns]
    all_stats = all_stats[cols_order]

    print(f"\n{'='*60}")
    print(f"批量提取完成！")
    print(f"{'='*60}")
    print(f"\n汇总统计:")

    if 'retention_ratio_nonzero' in all_stats.columns:
        print(f"  非零边保留比例: {all_stats['retention_ratio_nonzero'].mean()*100:.2f}% ± "
            f"{all_stats['retention_ratio_nonzero'].std()*100:.2f}%")

    if 'graph_density' in all_stats.columns:
        print(f"  图密度: {all_stats['graph_density'].mean()*100:.2f}% ± "
            f"{all_stats['graph_density'].std()*100:.2f}%")

    print(f"  平均度: {all_stats['mean_degree'].mean():.2f} ± {all_stats['mean_degree'].std():.2f}")
    print(f"  平均权重: {all_stats['mean_weight'].mean():.6f} ± {all_stats['mean_weight'].std():.6f}")
    # 多返回一个 network_stats, 与 persistence.precompute_topn_networks 中的解包保持一致
    return weighted_networks, all_sorted_edges, all_stats, network_stats


def save_weighted_networks(weighted_networks, sample_names, feature_names, output_dir):
    """
    保存带权重的稀疏网络
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, weighted_net in weighted_networks.items():
        fout = os.path.join(output_dir, f"weighted_network_{sample_names[idx]}.csv")
        df = pd.DataFrame(weighted_net, index=feature_names, columns=feature_names)
        df.to_csv(fout)
    
    print(f"\n已保存 {len(weighted_networks)} 个带权重网络到: {output_dir}")