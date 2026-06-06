"""
visualization.py
节点birth/death都基于边权重

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse
import os
import re


DEFAULT_DPI = 300
DEFAULT_FONT_FAMILY = 'Times New Roman'


def configure_plot_style(font_family=DEFAULT_FONT_FAMILY, dpi=DEFAULT_DPI):
    """Apply publication-style defaults used by every figure in this module."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [font_family, 'Times', 'DejaVu Serif'],
        'figure.dpi': dpi,
        'savefig.dpi': dpi,
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


configure_plot_style()


def _as_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {'true', '1', 'yes', 'y', 't'}


def _as_float(value, default=0.0):
    if pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_filename(value):
    return re.sub(r'[<>:"/\\|?*]+', '_', str(value)).strip() or 'sample'


def _infer_strategy(lifecycle_csv, strategy=None):
    if strategy:
        return strategy

    stem = os.path.splitext(os.path.basename(lifecycle_csv))[0]
    match = re.match(r'all_metabolite_lifecycles_(.+)$', stem)
    if match:
        return match.group(1)

    parent = os.path.basename(os.path.dirname(lifecycle_csv))
    return parent or 'unknown'


def _records_from_lifecycle_df(df):
    if 'node_idx' in df.columns:
        df = df.sort_values('node_idx')

    required_columns = {'node_name', 'birth_edge_weight', 'death_edge_weight'}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Lifecycle CSV missing columns: {', '.join(sorted(missing))}")

    records = []
    for _, row in df.iterrows():
        record = row.to_dict()
        record['node_name'] = str(record.get('node_name', ''))
        record['zscore'] = _as_float(record.get('zscore', 0.0))
        record['abs_zscore'] = _as_float(record.get('abs_zscore', abs(record['zscore'])))
        record['birth_edge_weight'] = _as_float(record.get('birth_edge_weight', 0.0))
        record['death_edge_weight'] = _as_float(record.get('death_edge_weight', 0.0))
        record['is_isolated'] = _as_bool(record.get('is_isolated', False))
        record['is_merged'] = _as_bool(record.get('is_merged', False))
        record['is_infinite'] = _as_bool(record.get('is_infinite', False))
        records.append(record)
    return records


def _sample_groups_from_lifecycle_df(df, lifecycle_csv, sample_names=None, label=None):
    if sample_names:
        sample_names = {str(item) for item in sample_names}

    if 'sample_name' in df.columns:
        groups = []
        for sample_name, sample_df in df.groupby('sample_name', sort=False):
            sample_name = str(sample_name)
            if sample_names and sample_name not in sample_names:
                continue
            sample_label = label
            if sample_label is None and 'label' in sample_df.columns:
                first_label = sample_df['label'].iloc[0]
                sample_label = 'NA' if pd.isna(first_label) else first_label
            groups.append((sample_name, sample_label if sample_label is not None else 'NA', sample_df))
        return groups

    sample_name = os.path.splitext(os.path.basename(lifecycle_csv))[0]
    sample_name = re.sub(r'^lifecycle_', '', sample_name)
    if sample_names and sample_name not in sample_names:
        return []
    return [(sample_name, label if label is not None else 'NA', df)]


def plot_barcodes_from_lifecycle_csv(lifecycle_csv, output_dir=None, sample_names=None,
                                     strategy=None, label=None, output_file=None,
                                     dpi=DEFAULT_DPI,
                                     font_family=DEFAULT_FONT_FAMILY,
                                     figsize=(12, 10)):
    """
    Plot barcode figures directly from saved metabolite lifecycle CSV files.

    The input can be either all_metabolite_lifecycles_<strategy>.csv or one
    metabolite_lifecycle/<strategy>/lifecycle_<sample>.csv file.
    """
    configure_plot_style(font_family=font_family, dpi=dpi)
    lifecycle_df = pd.read_csv(lifecycle_csv)
    strategy = _infer_strategy(lifecycle_csv, strategy)
    sample_groups = _sample_groups_from_lifecycle_df(
        lifecycle_df, lifecycle_csv, sample_names=sample_names, label=label
    )

    if not sample_groups:
        raise ValueError("No matching samples found in lifecycle CSV.")
    if output_file and len(sample_groups) > 1:
        raise ValueError("--output-file can only be used when plotting one sample.")

    saved_files = []
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(lifecycle_csv), 'barcodes_standalone')

    for sample_name, sample_label, sample_df in sample_groups:
        node_records = _records_from_lifecycle_df(sample_df)
        target_file = output_file
        if target_file is None:
            barcode_dir = os.path.join(output_dir, strategy)
            os.makedirs(barcode_dir, exist_ok=True)
            target_file = os.path.join(barcode_dir, f'barcode_{_safe_filename(sample_name)}.png')
        else:
            os.makedirs(os.path.dirname(os.path.abspath(target_file)) or '.', exist_ok=True)

        plot_barcode(
            persistence_diagram=[],
            sorted_edges=[],
            metabolite_names=[record['node_name'] for record in node_records],
            sample_name=sample_name,
            label=sample_label,
            strategy=strategy,
            node_records=node_records,
            output_file=target_file,
            figsize=figsize,
            dpi=dpi,
            font_family=font_family
        )
        saved_files.append(target_file)

    return saved_files


def _parse_sample_args(values):
    if not values:
        return None
    sample_names = []
    for value in values:
        sample_names.extend(item.strip() for item in value.split(',') if item.strip())
    return sample_names


def plot_barcode(persistence_diagram, sorted_edges, metabolite_names,
                 sample_name, label, strategy='older_survives',
                 node_records=None,  
                 output_file=None, figsize=(12, 10), dpi=DEFAULT_DPI,
                 font_family=DEFAULT_FONT_FAMILY):
    """
    正确版Barcode图
    
    关键点:
    1. 横轴:边权重(从高到低)
    2. 纵轴:原始代谢物顺序
    3. 每个节点的线段:
       - 起点(左侧) = birth_edge_weight (激活该节点的边权重)
       - 终点(右侧) = death_edge_weight (合并时的边权重，如果有)
       - 无限持续线延伸到0
    4. Z-score信息可以标注在旁边
    """
    if node_records is None or len(node_records) == 0:
        print(f"警告: 样本 {sample_name} 没有node_records,跳过绘图")
        return
    
    configure_plot_style(font_family=font_family, dpi=dpi)
    fig, ax = plt.subplots(figsize=figsize)
    
    n_metabolites = len(node_records)
    
    n_finite = sum(1 for rec in node_records if rec.get('is_merged', False))
    n_infinite_connected = sum(1 for rec in node_records 
                              if not rec.get('is_merged', False) and not rec.get('is_isolated', False))
    n_isolated = sum(1 for rec in node_records if rec.get('is_isolated', False))
    
    # 计算横轴范围(边权重从大到小)
    if sorted_edges and len(sorted_edges) > 0:
        max_edge_weight = sorted_edges[0][3]  # 最大边权重
    else:
        edge_weights = []
        for rec in node_records:
            edge_weights.append(_as_float(rec.get('birth_edge_weight', 0.0)))
            edge_weights.append(_as_float(rec.get('death_edge_weight', 0.0)))
        max_edge_weight = max(edge_weights) if edge_weights else 1.0
        if max_edge_weight <= 0:
            max_edge_weight = 1.0
    
    # 绘制barcode - 纵坐标为原始顺序,横轴为边权重
    for y_pos, rec in enumerate(node_records):
        is_isolated = rec.get('is_isolated', False)
        is_merged = rec.get('is_merged', False)
        birth_edge = rec['birth_edge_weight']
        death_edge = rec['death_edge_weight']
        zscore = rec['abs_zscore']
        
        if is_isolated:
            # 孤立节点 - 灰色点(没有参与边过滤)
            ax.scatter([0], [y_pos], marker='o', s=40, 
                      c='gray', alpha=0.5, zorder=2)
            # 标注Z-score
            ax.text(max_edge_weight * 0.02, y_pos, f'Z={zscore:.2f}', 
                   fontsize=6, va='center', color='gray', alpha=0.7)
            
        elif is_merged:
            # 有限持续 - 蓝色线段
            # 从birth延伸到death
            ax.plot([birth_edge, death_edge], [y_pos, y_pos], 
                   'b-', linewidth=2, alpha=0.7)
            ax.plot([birth_edge], [y_pos], 'go', markersize=5)  # birth标记
            ax.plot([death_edge], [y_pos], 'ro', markersize=5)  # death标记
            
        else:
            # 连通但未合并 - 红色无限持续线
            # 从birth延伸到0
            ax.plot([birth_edge, 0], [y_pos, y_pos], 
                   'r-', linewidth=2, alpha=0.8)
            ax.plot([birth_edge], [y_pos], 'go', markersize=5)  # birth标记
            ax.scatter([0], [y_pos], marker='>', s=80, c='red', zorder=5)  # 无限标记
    
    # 设置纵轴 - 显示代谢物名称
    metabolite_labels = [rec['node_name'] for rec in node_records]
    ax.set_yticks(range(n_metabolites))
    ax.set_yticklabels(metabolite_labels, fontsize=8)
    ax.set_ylim(-0.5, n_metabolites - 0.5)
    
    # 设置横轴(边权重从大到小,左侧大右侧小)
    ax.set_xlim(max_edge_weight * 1.05, -0.05)
    
    ax.set_xlabel('Edge Weight Threshold (High → Low)', fontsize=12)
    ax.set_ylabel('Metabolites (Original Order)', fontsize=12)
    ax.set_title(f'Barcode Diagram (Edge-Weighted Filtration)\n'
                f'Sample: {sample_name} (Label: {label})\nStrategy: {strategy}', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 图例
    legend_elements = [
        Line2D([0], [0], color='b', linewidth=2, label=f'Finite (Merged) ({n_finite})'),
        Line2D([0], [0], color='r', linewidth=2, label=f'Infinite (Connected) ({n_infinite_connected})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=6, 
               label=f'Isolated ({n_isolated})', alpha=0.5),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='g', markersize=6, label='Birth (edge activated)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='r', markersize=6, label='Death (merged)'),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=10)
    
    # # 添加说明文本
    # textstr = ('Filtration: edges added by weight (high to low)\n'
    #           'Node birth = weight of edge that activates it\n'
    #           'Node death = weight of edge that merges it\n'
    #           'Persistence = birth_weight - death_weight')
    # ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
    #        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
        print(f"  保存Barcode图: {output_file}")
    
    plt.close()


def plot_multiple_barcodes(results, sample_names, labels, sample_indices, 
                          strategy='older_survives', output_dir='results'):
    """
    批量绘制多个样本的Barcode图
    """
    barcode_dir = os.path.join(output_dir, 'barcodes', strategy)
    os.makedirs(barcode_dir, exist_ok=True)
    
    print(f"\n绘制Barcode图 (策略: {strategy})...")
    
    for sample_idx in sample_indices:
        if sample_idx >= len(results[strategy]):
            continue
            
        sample_result = results[strategy][sample_idx]
        sample_name = sample_names[sample_idx]
        label = labels[sample_idx]
        
        node_records = sample_result.get('node_records', [])
        sorted_edges = sample_result.get('sorted_edges', [])
        
        if not node_records:
            print(f"  警告: 样本 {sample_name} 没有node_records")
            continue
        
        output_file = os.path.join(barcode_dir, f'barcode_{sample_name}.png')
        
        plot_barcode(
            sample_result['persistence_diagram'],
            sorted_edges,
            sample_result.get('metabolite_names', []),
            sample_name,
            label,
            strategy=strategy,
            node_records=node_records,
            output_file=output_file
        )
    
    print(f"完成: 保存了 {len(list(sample_indices))} 个Barcode图到 {barcode_dir}")



def main():
    parser = argparse.ArgumentParser(
        description='Plot barcode figures directly from saved metabolite lifecycle CSV files.'
    )
    parser.add_argument('--lifecycle-csv', required=True,
                        help='Path to all_metabolite_lifecycles_<strategy>.csv or lifecycle_<sample>.csv.')
    parser.add_argument('--output-dir', default=None,
                        help='Directory for generated figures. Defaults to a barcodes_standalone folder beside the CSV.')
    parser.add_argument('--output-file', default=None,
                        help='Output PNG path. Use only when plotting one sample.')
    parser.add_argument('--sample', action='append', default=None,
                        help='Sample name to plot. Can be repeated or comma-separated. Omit to plot all samples.')
    parser.add_argument('--strategy', default=None,
                        help='Strategy label for the figure title and output subfolder. Inferred from filename when omitted.')
    parser.add_argument('--label', default=None,
                        help='Sample label when the input CSV does not contain a label column.')
    parser.add_argument('--dpi', type=int, default=DEFAULT_DPI,
                        help='Output resolution. Default: 300.')
    parser.add_argument('--font-family', default=DEFAULT_FONT_FAMILY,
                        help='Font family. Default: Times New Roman.')
    parser.add_argument('--figsize', nargs=2, type=float, default=(12, 10),
                        metavar=('WIDTH', 'HEIGHT'), help='Figure size in inches. Default: 12 10.')
    args = parser.parse_args()

    saved_files = plot_barcodes_from_lifecycle_csv(
        lifecycle_csv=args.lifecycle_csv,
        output_dir=args.output_dir,
        sample_names=_parse_sample_args(args.sample),
        strategy=args.strategy,
        label=args.label,
        output_file=args.output_file,
        dpi=args.dpi,
        font_family=args.font_family,
        figsize=tuple(args.figsize)
    )
    print(f"Done. Saved {len(saved_files)} figure(s).")


if __name__ == '__main__':
    main()
