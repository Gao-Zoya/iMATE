# -*- coding: utf-8 -*-
# @Time    : 2025/11/25
# @Author  : GS 
# @File    : persistence.py
# @Description : 持续同调过滤 - 按边权重降序添加边

import numpy as np
import pandas as pd
import os
from network_utils import batch_extract_topn_edges, save_weighted_networks   

class ComponentTracker:
    """组件追踪器"""
    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.rank = [0] * n
        self.component_birth = {}  # {root: birth_edge_weight}
        self.component_members = {}  # {root: set of members}
        self.active = [False] * n
    
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def add_node(self, x, birth_edge_weight):
        """激活节点为独立组件，birth = 激活该节点的边权重"""
        if self.active[x]:
            return self.find(x)
        
        self.parent[x] = x
        self.rank[x] = 0
        # 组件的birth = 激活时的边权重
        self.component_birth[x] = birth_edge_weight
        self.component_members[x] = {x}
        self.active[x] = True
        return x
    
    def get_component_birth(self, root):
        """获取组件的出生时间（边权重）"""
        return self.component_birth.get(root, 0.0)
    
    def union(self, x, y, current_edge_weight, strategy='older_survives'):
        """
        合并两个组件
        
        策略说明:
        - older_survives: birth更大的组件存活（更早加入，更强的边）
        - younger_survives: birth更小的组件存活（更晚加入，更弱的边）
        """
        if not (self.active[x] and self.active[y]):
            return None
        
        root_x = self.find(x)
        root_y = self.find(y)
        
        if root_x == root_y:
            return None
        
        birth_x = self.get_component_birth(root_x)
        birth_y = self.get_component_birth(root_y)
        
        # 策略逻辑
        if strategy == 'older_survives':
            # 保留birth更大的（更强的边创建的组件）
            if birth_x > birth_y:
                survivor, victim = root_x, root_y
            elif birth_x < birth_y:
                survivor, victim = root_y, root_x
            else:
                if self.rank[root_x] >= self.rank[root_y]:
                    survivor, victim = root_x, root_y
                else:
                    survivor, victim = root_y, root_x
        else:  # younger_survives
            # 保留birth更小的（更弱的边创建的组件）
            if birth_x < birth_y:
                survivor, victim = root_x, root_y
            elif birth_x > birth_y:
                survivor, victim = root_y, root_x
            else:
                if self.rank[root_x] >= self.rank[root_y]:
                    survivor, victim = root_x, root_y
                else:
                    survivor, victim = root_y, root_x
        
        victim_birth = self.get_component_birth(victim)
        victim_members = self.component_members[victim].copy()
        
        # 执行合并
        self.parent[victim] = survivor
        if self.rank[survivor] == self.rank[victim]:
            self.rank[survivor] += 1
        
        # 更新survivor组件
        self.component_members[survivor].update(victim_members)
        
        # 删除victim
        del self.component_members[victim]
        del self.component_birth[victim]
        
        return {
            'survivor_root': survivor,
            'victim_root': victim,
            'victim_birth': victim_birth,
            'death_edge_weight': current_edge_weight,
            'victim_members': list(victim_members)
        }


def persistent_homology_edge_filtration(zscore_vector, weighted_network, 
                                       sorted_edges, network_stats, 
                                       metabolite_names, 
                                       strategy='older_survives', 
                                       output_dir=None, sample_name=None):
    """
    持续同调过滤:按边权重降序添加边
    
    核心逻辑:
    1. 按边权重(绝对值)降序添加边
    2. 节点birth = 第一次激活该节点的边权重
    3. 组件death = 导致组件合并的边权重
    4. 持续性 = birth_edge_weight - death_edge_weight
    5. Z-score仅作为节点属性保留
    
    Parameters
    ----------
    zscore_vector : array
        该样本的Z-score向量(n_features,) - 仅作为属性
    weighted_network : array
        Top-N边的加权网络
    sorted_edges : list
        按权重降序排列的边列表 [(i, j, weight, abs_weight)]
    network_stats : dict
        网络统计信息
    metabolite_names : list
        代谢物名称
    strategy : str
        合并策略
    output_dir : str
        输出目录
    sample_name : str
        样本名称
    
    Returns
    -------
    node_records : list
        节点生命周期记录
    persistence_diagram : list
        持续同调图
    sorted_edges : list
        边列表(按权重降序)
    metabolite_names : list
        代谢物名称
    weighted_network : array
        加权网络
    """
    
    n_features = len(zscore_vector)
    abs_zscores = np.abs(zscore_vector)
    
    # print(f"\n  样本 {sample_name}:")
    # print(f"    |Z-score|范围: [{float(abs_zscores.min()):.2f}, {float(abs_zscores.max()):.2f}]")
    # print(f"    Top-N边数: {len(sorted_edges)}")
    # if sorted_edges:
    #     print(f"    边权重范围: [{sorted_edges[-1][3]:.4f}, {sorted_edges[0][3]:.4f}]")
    
    # 从网络统计中获取信息
    isolated_nodes = set(network_stats['isolated_nodes_indices'])
    nodes_with_edges = set(network_stats['connected_nodes_indices'])
    
    # print(f"    连通节点数: {len(nodes_with_edges)}, 孤立节点数: {len(isolated_nodes)}")
    
    # 初始化追踪器
    tracker = ComponentTracker(n_features)
    persistence_diagram = []
    node_birth_edge_weight = {}  # {node_idx: birth_edge_weight}
    node_death_edge_weight = {}  # {node_idx: death_edge_weight}
    node_activation_step = {}  # {node_idx: step}
    node_birth_edge = {}  # {node_idx: (u, v)} birth边的两个端点
    node_death_edge = {}  # {node_idx: (u, v)} death边的两个端点
    
    # ===== 主循环:按边权重降序添加边 =====
    for step, (i, j, weight, abs_weight) in enumerate(sorted_edges):
        i, j = int(i), int(j)
        
        # 当前边的权重
        current_edge_weight = abs_weight
        
        # 检查两个节点是否已激活
        i_active = tracker.active[i]
        j_active = tracker.active[j]
        
        # 激活未激活的节点，birth = 当前边权重
        if not i_active:
            tracker.add_node(i, current_edge_weight)
            node_birth_edge_weight[i] = current_edge_weight
            node_activation_step[i] = step
            node_birth_edge[i] = (i, j)  # 记录birth边端点
            i_active = True
        
        if not j_active:
            tracker.add_node(j, current_edge_weight)
            node_birth_edge_weight[j] = current_edge_weight
            node_activation_step[j] = step
            node_birth_edge[j] = (i, j)  # 记录birth边端点
            j_active = True
        
        # 两个节点都已激活，尝试合并
        if i_active and j_active:
            union_result = tracker.union(i, j, current_edge_weight, strategy)
            
            if union_result:
                victim_birth = union_result['victim_birth']
                death_edge_weight = union_result['death_edge_weight']
                victim_members = union_result['victim_members']
                
                # 记录这些节点的death时间和death边端点
                for member in victim_members:
                    if member not in node_death_edge_weight:
                        node_death_edge_weight[member] = death_edge_weight
                        node_death_edge[member] = (i, j)  # 记录death边端点
                
                persistence = victim_birth - death_edge_weight
                
                persistence_diagram.append({
                    'birth_edge_weight': victim_birth,
                    'death_edge_weight': death_edge_weight,
                    'persistence': persistence,
                    'victim_root': union_result['victim_root'],
                    'victim_members': victim_members,
                    'n_members': len(victim_members),
                    'is_infinite': False
                })
    
    # ===== 记录存活组件(无限持续) =====
    final_components = {}
    for node in range(n_features):
        if tracker.active[node]:
            root = tracker.find(node)
            if root not in final_components:
                final_components[root] = []
            final_components[root].append(node)
        
    # ===== 补充孤立节点为无限持续组件 =====
    for node in sorted(isolated_nodes):
        persistence_diagram.append({
            'birth_edge_weight': 0.0,
            'death_edge_weight': 0.0,
            'persistence': 0.0,
            'victim_root': node,
            'victim_members': [node],
            'n_members': 1,
            'is_infinite': True,
            'is_isolated_component': True
        })

    for root, members in final_components.items():
        birth = tracker.get_component_birth(root)
        
        persistence_diagram.append({
            'birth_edge_weight': birth,
            'death_edge_weight': 0.0,  # 无限持续
            'persistence': birth,  # 无限持续的persistence = birth
            'victim_root': root,
            'victim_members': members,
            'n_members': len(members),
            'is_infinite': True
        })
    
    # ===== 构建node_records(按原始代谢物顺序) =====
    node_records = []
    
    for original_idx in range(n_features):
        node_name = metabolite_names[original_idx]
        current_zscore = zscore_vector[original_idx]
        abs_zscore = abs(current_zscore)
        
        is_isolated = original_idx in isolated_nodes
        
        if is_isolated:
            # 孤立节点:没有参与边过滤，无birth/death
            node_records.append({
                'node_idx': original_idx,
                'node_name': node_name,
                'zscore': float(current_zscore),
                'abs_zscore': float(abs_zscore),
                'birth_edge_weight': 0.0,
                'birth_u': -1,
                'birth_v': -1,
                'death_edge_weight': 0.0,
                'death_u': -1,
                'death_v': -1,
                'persistence': 0.0,
                'is_isolated': True,
                'is_merged': False,
                'is_infinite': True,
                'activation_step': -1
            })
        else:
            # 连通节点
            birth = node_birth_edge_weight.get(original_idx, 0.0)
            activation_step = node_activation_step.get(original_idx, -1)
            
            # 获取birth/death边端点
            birth_edge = node_birth_edge.get(original_idx, (-1, -1))
            death_edge = node_death_edge.get(original_idx, (-1, -1))
            
            if original_idx in node_death_edge_weight:
                # 被合并过，有death
                death = node_death_edge_weight[original_idx]
                is_merged = True
                is_infinite = False
                persistence = birth - death
            else:
                # 未被合并，无限持续
                death = 0.0
                is_merged = False
                is_infinite = True
                persistence = birth
            
            node_records.append({
                'node_idx': original_idx,
                'node_name': node_name,
                'zscore': float(current_zscore),
                'abs_zscore': float(abs_zscore),
                'birth_edge_weight': float(birth),
                'birth_u': birth_edge[0],
                'birth_v': birth_edge[1],
                'death_edge_weight': float(death),
                'death_u': death_edge[0],
                'death_v': death_edge[1],
                'persistence': float(persistence),
                'is_isolated': False,
                'is_merged': is_merged,
                'is_infinite': is_infinite,
                'activation_step': activation_step
            })
    
    # 保存生命周期
    if output_dir and sample_name:
        lifecycle_dir = os.path.join(output_dir, 'metabolite_lifecycle', strategy)
        os.makedirs(lifecycle_dir, exist_ok=True)
        lifecycle_file = os.path.join(lifecycle_dir, f'lifecycle_{sample_name}.csv')
        lifecycle_df = pd.DataFrame(node_records)
        lifecycle_df.to_csv(lifecycle_file, index=False)
    
    # 统计
    finite_pers = [p for p in persistence_diagram if not p.get('is_infinite', False)]
    infinite_pers = [p for p in persistence_diagram if p.get('is_infinite', False)]
    n_isolated_inf = sum(p.get('is_isolated_component', False) for p in infinite_pers)

    # print(f"    有限持续组件: {len(finite_pers)}")
    # print(f"    无限持续组件: {len(infinite_pers)} (其中孤立节点组件 {n_isolated_inf} 个)")
    
    # if len(finite_pers) > 0:
    #     avg_pers = np.mean([p['persistence'] for p in finite_pers])
    #     print(f"    有限组件平均持续: {avg_pers:.4f}")
    
    return node_records, persistence_diagram, sorted_edges, metabolite_names, weighted_network


def precompute_topn_networks(single_sample_networks, sample_names, 
                             metabolite_names, top_n_percent=0.10, 
                             output_dir=None):
    """
    预计算所有样本的Top-N边网络(保留权重)
    """
    
    # print(f"\n预计算Top-N边网络 (Top-{top_n_percent*100:.1f}%, 保留权重)...")
    
    # batch_extract_topn_edges 现在同时返回 DataFrame 汇总和完整的 per-sample 统计字典
    weighted_networks, all_sorted_edges, network_stats_df, network_stats = batch_extract_topn_edges(
        single_sample_networks, 
        sample_names, 
        top_n_percent=top_n_percent, 
        verbose=False
    )
    
    # 保存带权重网络及统计汇总
    if output_dir:
        weighted_dir = os.path.join(output_dir, 'weighted_topn_networks')
        save_weighted_networks(weighted_networks, sample_names, metabolite_names, weighted_dir)
        
        stats_file = os.path.join(output_dir, 'topn_network_statistics.csv')
        network_stats_df.to_csv(stats_file, index=False)
        print(f"\n保存Top-N网络统计: {stats_file}")
    
    # print(f"Top-N边网络预计算完成!")
    return weighted_networks, all_sorted_edges, network_stats


def analyze_all_samples_persistence(zscore_matrix, sample_names, metabolite_names,
                                    weighted_networks, all_sorted_edges, network_stats,
                                    strategies=['older_survives', 'younger_survives'],
                                    output_dir='results'):
    """对所有样本执行持续同调分析(按边权重过滤)"""
    results = {strategy: [] for strategy in strategies}
    n_samples = zscore_matrix.shape[0]
    
    # print("\n第四步:执行持续同调过滤分析(按边权重)...")
    
    for sample_idx in range(n_samples):
        sample_name = sample_names[sample_idx]
        zscore_vec = zscore_matrix.iloc[sample_idx].values
        
        for strategy in strategies:
            node_records, pers_diagram, sorted_edges, sorted_names, weighted_network =persistent_homology_edge_filtration(
                    zscore_vec, 
                    weighted_networks[sample_idx],
                    all_sorted_edges[sample_idx],
                    network_stats[sample_idx],
                    metabolite_names,
                    strategy=strategy,
                    output_dir=output_dir,
                    sample_name=sample_name
                )
            
            results[strategy].append({
                'sample_idx': sample_idx,
                'sample_name': sample_name,
                'node_records': node_records,
                'persistence_diagram': pers_diagram,
                'sorted_edges': sorted_edges,
                'metabolite_names': sorted_names,
                'n_connected_nodes': int(network_stats[sample_idx]['connected_nodes']),
                'n_isolated_nodes': int(network_stats[sample_idx]['isolated_nodes']),
            })
        
        # if (sample_idx + 1) % 10 == 0:
        #     print(f"\n  已完成 {sample_idx+1}/{n_samples} 个样本")
    
    return results


def save_persistence_results(results, labels, output_dir='results'):
    """保存持续同调结果"""
    for strategy, sample_results in results.items():
        records = []
        for sample_result in sample_results:
            sample_idx = sample_result['sample_idx']
            sample_name = sample_result['sample_name']
            label = labels[sample_idx]
            
            for i, pers in enumerate(sample_result['persistence_diagram']):
                records.append({
                    'sample_idx': sample_idx,
                    'sample_name': sample_name,
                    'label': label,
                    'component_id': i,
                    'birth_edge_weight': pers.get('birth_edge_weight', 0.0),
                    'death_edge_weight': pers.get('death_edge_weight', 0.0),
                    'persistence': pers['persistence'],
                    'n_members': pers.get('n_members', 0),
                    'is_infinite': pers.get('is_infinite', False)
                })
        
        df = pd.DataFrame(records)
        filename = os.path.join(output_dir, f'persistence_{strategy}.csv')
        df.to_csv(filename, index=False)
        print(f"\n保存结果: {filename} (共{len(records)}条记录)")


def save_all_metabolite_lifecycles(results, sample_names, labels, output_dir='results', perm_id=None):
    """保存所有样本的代谢物生命周期汇总"""
    print("\n保存代谢物生命周期汇总文件...")
    os.makedirs(output_dir, exist_ok=True)

    for strategy, sample_results in results.items():
        all_lifecycles = []

        for sample_result in sample_results:
            sample_idx = sample_result['sample_idx']
            sample_name = sample_result['sample_name']
            label = labels[sample_idx]

            for record in sample_result['node_records']:
                record_copy = record.copy()
                record_copy['sample_idx'] = sample_idx
                record_copy['sample_name'] = sample_name
                record_copy['label'] = label
                all_lifecycles.append(record_copy)

        lifecycle_df = pd.DataFrame(all_lifecycles)

        # 关键修复：始终保存到 output_dir
        if perm_id is None:
            filename = os.path.join(
                output_dir,
                f'all_metabolite_lifecycles_{strategy}.csv'
            )
        else:
            filename = os.path.join(
                output_dir,
                f'all_metabolite_lifecycles_perm_{perm_id:04d}_{strategy}.csv'
            )

        lifecycle_df.to_csv(filename, index=False)
        print(f"  {strategy}: {filename} (共{len(all_lifecycles)}条记录)")