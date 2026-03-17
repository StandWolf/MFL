import json
import matplotlib.pyplot as plt
import numpy as np
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义结果文件路径
base_dir = 'result'

# 读取结果文件
def load_results():
    results = {
        'fed_avg': {'alpha01': None, 'alpha50': None},
        'fed_opt': {'alpha01': None, 'alpha50': None},
        'fed_prox': {'alpha01': None, 'alpha50': None}
    }
    
    # FedAvg results
    with open(f'{base_dir}/fed_avg/uci-har/acc_gyro/fuse_base/alpha01_hid128_le1_lr005_bs16_sr01_ep200/result.json', 'r') as f:
        results['fed_avg']['alpha01'] = json.load(f)
    with open(f'{base_dir}/fed_avg/uci-har/acc_gyro/fuse_base/alpha50_hid128_le1_lr005_bs16_sr01_ep200/result.json', 'r') as f:
        results['fed_avg']['alpha50'] = json.load(f)
    
    # FedOpt results
    with open(f'{base_dir}/fed_opt/uci-har/acc_gyro/fuse_base/alpha01_hid128_le1_lr005_gl0025_bs16_sr01_ep200/result.json', 'r') as f:
        results['fed_opt']['alpha01'] = json.load(f)
    with open(f'{base_dir}/fed_opt/uci-har/acc_gyro/fuse_base/alpha50_hid128_le1_lr005_gl0025_bs16_sr01_ep200/result.json', 'r') as f:
        results['fed_opt']['alpha50'] = json.load(f)
    
    # FedProx results
    with open(f'{base_dir}/fed_prox/uci-har/acc_gyro/fuse_base/alpha01_hid128_le1_lr005_bs16_sr01_ep200_mu001/result.json', 'r') as f:
        results['fed_prox']['alpha01'] = json.load(f)
    with open(f'{base_dir}/fed_prox/uci-har/acc_gyro/fuse_base/alpha50_hid128_le1_lr005_bs16_sr01_ep200_mu001/result.json', 'r') as f:
        results['fed_prox']['alpha50'] = json.load(f)
    
    return results

def extract_metric(results, metric):
    """提取指定指标的数据"""
    data = {
        'fed_avg': {'alpha01': [], 'alpha50': []},
        'fed_opt': {'alpha01': [], 'alpha50': []},
        'fed_prox': {'alpha01': [], 'alpha50': []}
    }
    
    for algo in ['fed_avg', 'fed_opt', 'fed_prox']:
        for alpha in ['alpha01', 'alpha50']:
            for fold in range(1, 6):
                data[algo][alpha].append(results[algo][alpha][f'fold{fold}'][metric])
    
    return data

def create_visualizations(results):
    # 创建输出目录
    os.makedirs('visualization', exist_ok=True)
    
    # 定义指标
    metrics = ['acc', 'f1', 'uar', 'top5_acc']
    metric_names = ['Accuracy', 'F1 Score', 'UAR', 'Top-5 Accuracy']
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']  # FedAvg, FedOpt, FedProx
    markers = ['o', 's', '^']
    
    # 图1: alpha=0.1 时各算法的性能对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Federated Learning Algorithm Comparison (α=0.1, Low Heterogeneity)', 
                 fontsize=16, fontweight='bold')
    
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        
        x = np.arange(1, 6)
        width = 0.25
        
        for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
            values = [results[algo]['alpha01'][f'fold{i}'][metric] for i in range(1, 6)]
            offset = (algo_idx - 1) * width
            bars = ax.bar(x + offset, values, width, 
                         label=algo.replace('_', ' ').upper(), 
                         color=colors[algo_idx], alpha=0.8)
            
            # 在柱子上添加数值
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.1f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Fold', fontsize=11)
        ax.set_ylabel(metric_name + ' (%)', fontsize=11)
        ax.set_title(f'{metric_name} by Fold', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Fold {i}' for i in range(1, 6)])
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([70, 102])
    
    plt.tight_layout()
    plt.savefig('visualization/alpha01_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 图2: alpha=50 时各算法的性能对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Federated Learning Algorithm Comparison (α=50, High Heterogeneity)', 
                 fontsize=16, fontweight='bold')
    
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        
        x = np.arange(1, 6)
        width = 0.25
        
        for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
            values = [results[algo]['alpha50'][f'fold{i}'][metric] for i in range(1, 6)]
            offset = (algo_idx - 1) * width
            bars = ax.bar(x + offset, values, width, 
                         label=algo.replace('_', ' ').upper(), 
                         color=colors[algo_idx], alpha=0.8)
            
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.1f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Fold', fontsize=11)
        ax.set_ylabel(metric_name + ' (%)', fontsize=11)
        ax.set_title(f'{metric_name} by Fold', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Fold {i}' for i in range(1, 6)])
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([70, 102])
    
    plt.tight_layout()
    plt.savefig('visualization/alpha50_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 图3: 平均性能对比（雷达图）
    fig = plt.figure(figsize=(14, 5))
    
    # 提取平均值
    avg_data = {}
    for algo in ['fed_avg', 'fed_opt', 'fed_prox']:
        avg_data[algo] = {
            'alpha01': results[algo]['alpha01']['average'],
            'alpha50': results[algo]['alpha50']['average']
        }
    
    # 子图1: alpha=0.1
    ax1 = plt.subplot(1, 2, 1)
    categories = ['Accuracy', 'F1 Score', 'UAR', 'Top-5 Acc']
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    ax1 = plt.subplot(1, 2, 1, projection='polar')
    for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
        values = [avg_data[algo]['alpha01'][m] / 100 for m in ['acc', 'f1', 'uar', 'top5_acc']]
        values += values[:1]
        ax1.plot(angles, values, 'o-', linewidth=2, 
                label=algo.replace('_', ' ').upper(), color=colors[algo_idx])
        ax1.fill(angles, values, alpha=0.1, color=colors[algo_idx])
    
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(categories, size=10)
    ax1.set_ylim(0.7, 1.0)
    ax1.set_title('Average Performance (α=0.1)', fontsize=13, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax1.grid(True)
    
    # 子图2: alpha=50
    ax2 = plt.subplot(1, 2, 2, projection='polar')
    for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
        values = [avg_data[algo]['alpha50'][m] / 100 for m in ['acc', 'f1', 'uar', 'top5_acc']]
        values += values[:1]
        ax2.plot(angles, values, 'o-', linewidth=2, 
                label=algo.replace('_', ' ').upper(), color=colors[algo_idx])
        ax2.fill(angles, values, alpha=0.1, color=colors[algo_idx])
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, size=10)
    ax2.set_ylim(0.7, 1.0)
    ax2.set_title('Average Performance (α=50)', fontsize=13, fontweight='bold', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('visualization/radar_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 图4: 箱线图展示分布
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Performance Distribution Across Folds', fontsize=16, fontweight='bold')
    
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        
        data_to_plot = []
        labels = []
        
        for alpha in ['alpha01', 'alpha50']:
            for algo in ['fed_avg', 'fed_opt', 'fed_prox']:
                data_to_plot.append([results[algo][alpha][f'fold{i}'][metric] for i in range(1, 6)])
                labels.append(f'{algo.upper()}\nα={0.1 if alpha=="alpha01" else 50}')
        
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                       showmeans=True, meanline=True)
        
        # 设置颜色
        for i, patch in enumerate(bp['boxes']):
            color_idx = i % 3
            patch.set_facecolor(colors[color_idx])
            patch.set_alpha(0.6)
        
        for i, whisker in enumerate(bp['whiskers']):
            color_idx = (i // 2) % 3
            whisker.set_color(colors[color_idx])
        
        ax.set_ylabel(metric_name + ' (%)', fontsize=11)
        ax.set_title(f'{metric_name} Distribution', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([70, 102])
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('visualization/boxplot_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 图5: 准确率折线图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # alpha=0.1
    ax1 = axes[0]
    for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
        values = [results[algo]['alpha01'][f'fold{i}']['acc'] for i in range(1, 6)]
        ax1.plot(range(1, 6), values, marker=markers[algo_idx], 
                linewidth=2, markersize=8, label=algo.upper(), color=colors[algo_idx])
    
    ax1.set_xlabel('Fold', fontsize=11)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Accuracy Trend (α=0.1)', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(1, 6))
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([70, 90])
    
    # alpha=50
    ax2 = axes[1]
    for algo_idx, algo in enumerate(['fed_avg', 'fed_opt', 'fed_prox']):
        values = [results[algo]['alpha50'][f'fold{i}']['acc'] for i in range(1, 6)]
        ax2.plot(range(1, 6), values, marker=markers[algo_idx], 
                linewidth=2, markersize=8, label=algo.upper(), color=colors[algo_idx])
    
    ax2.set_xlabel('Fold', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_title('Accuracy Trend (α=50)', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(1, 6))
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([70, 90])
    
    plt.tight_layout()
    plt.savefig('visualization/accuracy_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 生成统计报告
    generate_report(results, avg_data)
    
    print("可视化图表已生成在 visualization/ 目录中")

def generate_report(results, avg_data):
    """生成详细的统计报告"""
    report = []
    report.append("="*80)
    report.append("联邦学习实验结果分析报告")
    report.append("="*80)
    report.append("")
    
    algorithms = ['FedAvg', 'FedOpt', 'FedProx']
    
    for alpha_label, alpha_key in [('低异构度 (α=0.1)', 'alpha01'), 
                                    ('高异构度 (α=50)', 'alpha50')]:
        report.append(f"\n{'='*80}")
        report.append(f"{alpha_label}")
        report.append(f"{'='*80}\n")
        
        report.append(f"{'算法':<15} {'准确率(%)':<12} {'F1得分(%)':<12} {'UAR(%)':<12} {'Top-5(%)':<12}")
        report.append("-"*80)
        
        for algo, algo_key in zip(algorithms, ['fed_avg', 'fed_opt', 'fed_prox']):
            avg = avg_data[algo_key][alpha_key]
            report.append(f"{algo:<15} {avg['acc']:<12.2f} {avg['f1']:<12.2f} "
                         f"{avg['uar']:<12.2f} {avg['top5_acc']:<12.2f}")
        
        report.append("")
        
        # 计算标准差
        report.append("各Fold性能稳定性分析（标准差）:")
        report.append(f"{'算法':<15} {'准确率':<12} {'F1得分':<12} {'UAR':<12} {'Top-5':<12}")
        report.append("-"*80)
        
        for algo, algo_key in zip(algorithms, ['fed_avg', 'fed_opt', 'fed_prox']):
            acc_std = np.std([results[algo_key][alpha_key][f'fold{i}']['acc'] for i in range(1, 6)])
            f1_std = np.std([results[algo_key][alpha_key][f'fold{i}']['f1'] for i in range(1, 6)])
            uar_std = np.std([results[algo_key][alpha_key][f'fold{i}']['uar'] for i in range(1, 6)])
            top5_std = np.std([results[algo_key][alpha_key][f'fold{i}']['top5_acc'] for i in range(1, 6)])
            
            report.append(f"{algo:<15} {acc_std:<12.4f} {f1_std:<12.4f} "
                         f"{uar_std:<12.4f} {top5_std:<12.4f}")
        
        report.append("")
    
    # 性能对比总结
    report.append(f"\n{'='*80}")
    report.append("性能对比总结")
    report.append(f"{'='*80}\n")
    
    report.append("1. 低异构度场景 (α=0.1):")
    best_acc = max([(avg_data[algo]['alpha01']['acc'], algo) 
                    for algo in ['fed_avg', 'fed_opt', 'fed_prox']])
    report.append(f"   - 最佳准确率: {best_acc[0]:.2f}% ({best_acc[1].upper().replace('_', ' ')})")
    
    report.append("\n2. 高异构度场景 (α=50):")
    best_acc = max([(avg_data[algo]['alpha50']['acc'], algo) 
                    for algo in ['fed_avg', 'fed_opt', 'fed_prox']])
    report.append(f"   - 最佳准确率: {best_acc[0]:.2f}% ({best_acc[1].upper().replace('_', ' ')})")
    
    report.append("\n3. 异构度对性能的影响:")
    for algo, algo_key in zip(algorithms, ['fed_avg', 'fed_opt', 'fed_prox']):
        diff = avg_data[algo_key]['alpha50']['acc'] - avg_data[algo_key]['alpha01']['acc']
        report.append(f"   - {algo}: 准确率变化 {diff:+.2f}% "
                     f"(α=50: {avg_data[algo_key]['alpha50']['acc']:.2f}% vs "
                     f"α=0.1: {avg_data[algo_key]['alpha01']['acc']:.2f}%)")
    
    report.append("\n" + "="*80)
    
    # 保存报告
    with open('visualization/analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    # 打印报告
    print('\n'.join(report))

if __name__ == '__main__':
    # 加载结果
    print("正在加载实验结果...")
    results = load_results()
    
    # 创建可视化
    print("正在生成可视化图表...")
    create_visualizations(results)
    
    print("\n分析完成！")
    print("生成的文件:")
    print("  - visualization/alpha01_comparison.png (低异构度对比)")
    print("  - visualization/alpha50_comparison.png (高异构度对比)")
    print("  - visualization/radar_comparison.png (雷达图)")
    print("  - visualization/boxplot_comparison.png (箱线图)")
    print("  - visualization/accuracy_trend.png (准确率趋势)")
    print("  - visualization/analysis_report.txt (分析报告)")
