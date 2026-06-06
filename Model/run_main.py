# -*- coding: utf-8 -*-
# @Time    : 2026/3/8
# @Author  : GS
# @File    : run_main.py
# @Description: 执行文件

import os

from workflow import main_workflow

if __name__ == "__main__":
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results = main_workflow(
        csv_file=os.path.join(project_dir, "CRCdata", "CRC_data.csv"),
        control_label='H',  # H 为健康组标签
        output_dir=os.path.join(project_dir, "results", "CRC", "SPH_results"),  # 输出目录
        plot_samples=5,
        # comprehensive_samples=[0, 1, 2, 3, 4],
        strategies=[ 'younger_survives'], #'older_survives',
        network_method='pearson', # 选择网络构建方法
        top_n_percent=1.0,  # 保留100%的边
        verbose=True
    )

    print("\n" + "="*70)
    print("分析完成!")
    print("="*70)
    print(f"结果保存在: {results['output_dir']}")
    print(f"共分析了 {len(results['sample_names'])} 个样本")
    print(f"共 {len(results['metabolite_names'])} 个代谢物")
    
'''
network_method支持:
        - 'pearson'        : 普通 Pearson 相关
        - 'spearman'       : Spearman 秩相关
        - 'ledoitwolf'     : LedoitWolf shrinkage covariance -> correlation
        - 'oas'            : OAS shrinkage covariance -> correlation
        - 'pearson_shrink' : 简单 shrinkage Pearson correlation 
        '''
