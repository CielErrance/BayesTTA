import os
import random
import argparse
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import clip
from tqdm import tqdm

# 导入你原文件中的核心函数
from utils import *
from dis_cttta_runner_cd import (
    initialize_state,
    initialize_ema_params,
    get_ln_bn_params,
    adaptation_step
)

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', default=None, help="Datasets to process, separated by '/'.")
    parser.add_argument('--backbone', default=None, choices=['RN50', 'ViT-B/16'], help='CLIP model backbone.')
    
    # 保持与原脚本一致的超参数
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--model-ema-beta', type=float, default=0.99)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--epsilon', type=float, default=1e-4)
    parser.add_argument('--sigma', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--dqda-threshold', type=float, default=5.0) 
    
    # 绝对样本分块大小
    parser.add_argument('--bin-size', type=int, default=20, help='Absolute number of samples per evaluation bin.')
    
    parser.add_argument('--data-root', default='/home/liangyiwen/dataset')
    parser.add_argument('--output', default='./output/plots/')
    
    return parser.parse_args()

def run_tta_mode(dataset_name, mode, base_args):
    """
    运行指定模式 (baseline, lda 或 dqda) 的 TTA
    返回：1. 每个类别的历史对错序列 2. 类别名列表 3. 整个数据集的总正确率
    """
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    
    args = copy.deepcopy(base_args)
    
    if mode == 'baseline':
        args.alpha = 0.0 
        use_lda = True   
    elif mode == 'lda':
        args.alpha = 100.0 
        use_lda = True
    elif mode == 'dqda':
        args.alpha = 100.0 
        use_lda = False
    
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()
    
    test_loader, classnames, template = build_test_data_loader(
        dataset_name, args.data_root, preprocess, args.batch_size
    )
    
    clip_weights = clip_classifier(classnames, template, clip_model)
    global_state = initialize_state(clip_weights, args)
    
    global_state['_initialized'] = True
    global_state['cfg']['use_lda'] = use_lda
        
    ema_params = initialize_ema_params(clip_model, args.backbone)
    optimizer = torch.optim.Adam(get_ln_bn_params(clip_model, args.backbone), lr=args.learning_rate)
    
    K = global_state['K']
    history = {c: [] for c in range(K)}
    
    # 用于计算总正确率
    total_correct = 0
    total_samples = 0
    
    for images, targets in tqdm(test_loader, desc=f"Adapting [{mode.upper()}]"):
        images, targets = images.cuda(), targets.cuda()
        
        results = adaptation_step(
            images, clip_model, clip_weights, global_state, ema_params, optimizer, args
        )
        logits = results[0]
        global_state = results[1]
        ema_params = results[2]
        
        preds = logits.argmax(dim=1)
        
        # 统计
        is_correct = (preds == targets)
        total_correct += is_correct.sum().item()
        total_samples += targets.size(0)
        
        for p, t in zip(preds, targets):
            history[t.item()].append(1 if p.item() == t.item() else 0)
            
    overall_acc = (total_correct / total_samples) * 100 if total_samples > 0 else 0
    return history, classnames, overall_acc

def compute_absolute_bin_accuracies(correct_seq, bin_size):
    n = len(correct_seq)
    if n == 0: return [], []
    
    accs = []
    labels = []
    
    for i in range(0, n, bin_size):
        chunk = correct_seq[i : i + bin_size]
        acc = sum(chunk) / len(chunk)
        accs.append(acc)
        
        start_idx = i + 1
        end_idx = min(i + bin_size, n)
        labels.append(f"{start_idx}-\n{end_idx}")
        
    return accs, labels

def main(backbone=None, datasets=None):
    args = get_arguments()

    # 函数参数优先于命令行参数
    if backbone is not None:
        args.backbone = backbone
    if datasets is not None:
        args.datasets = datasets

    if args.backbone is None or args.datasets is None:
        raise ValueError("Please provide both backbone and datasets via CLI args or main(backbone=..., datasets=...).")

    os.makedirs(args.output, exist_ok=True)
    datasets = args.datasets.split('/')
    bin_size = args.bin_size
    
    for dataset_name in datasets:
        print(f"\n{'='*60}\nProcessing Dataset: {dataset_name.upper()}\n{'='*60}")
        
        # 依次运行三种模式并获取总正确率
        history_base, classnames, acc_base_total = run_tta_mode(dataset_name, 'baseline', args)
        history_lda, _, acc_lda_total = run_tta_mode(dataset_name, 'lda', args)
        history_dqda, _, acc_dqda_total = run_tta_mode(dataset_name, 'dqda', args)
        
        # 【核心修改点】：立即将该数据集的总准确率输出到控制台
        print(f"\n>>> [Overall Results] {dataset_name.upper()} <<<")
        print(f"    - Baseline (TTO-CLIP) : {acc_base_total:.2f}%")
        print(f"    - LDA (Shared GDA)    : {acc_lda_total:.2f}%")
        print(f"    - DQDA (Class GDA)    : {acc_dqda_total:.2f}%\n")
        
        valid_classes = [c for c in range(len(classnames)) if len(history_lda[c]) >= bin_size * 2]
        
        num_to_plot = min(4, len(valid_classes))
        if num_to_plot == 0:
            print(f"[*] 注意: {dataset_name} 中没有超过 {bin_size * 2} 张图片的类别，跳过绘图，但总准确率如上所示。")
            continue
            
        selected_classes = random.sample(valid_classes, num_to_plot)
        
        fig, axes = plt.subplots(1, num_to_plot, figsize=(7.5 * num_to_plot, 6))
        axes = axes if num_to_plot > 1 else [axes]
        width = 0.25 
        
        for idx, c in enumerate(selected_classes):
            c_name = classnames[c][:20] + "..." if len(classnames[c]) > 20 else classnames[c]
            
            acc_base_bins, labels = compute_absolute_bin_accuracies(history_base[c], bin_size)
            acc_lda_bins, _ = compute_absolute_bin_accuracies(history_lda[c], bin_size)
            acc_dqda_bins, _ = compute_absolute_bin_accuracies(history_dqda[c], bin_size)
            
            x = np.arange(len(labels))
            ax = axes[idx]
            
            rects1 = ax.bar(x - width, acc_base_bins, width, label='Baseline', color='#55a868', alpha=0.8)
            rects2 = ax.bar(x, acc_lda_bins, width, label='LDA', color='#4C72B0', alpha=0.8)
            rects3 = ax.bar(x + width, acc_dqda_bins, width, label='DQDA', color='#DD8452', alpha=0.8)
            
            ax.set_title(f"Class: {c_name}\nSamples: {len(history_lda[c])}", fontsize=11, fontweight='bold')
            ax.set_xlabel("Samples Seen", fontsize=10)
            ax.set_ylabel("Bin Accuracy", fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(0, 1.2) # 给图例和标题留空间
            
            if len(labels) <= 6:
                for rect in rects1 + rects2 + rects3:
                    height = rect.get_height()
                    ax.annotate(f'{height:.2f}',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3), 
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=7, rotation=45)

            ax.legend(loc='upper right', fontsize=8)
            ax.grid(axis='y', linestyle='--', alpha=0.5)

        # 依旧保留在图表标题上的全局准确率，以方便截图作为成果报告
        title_str = (f"Ablation Study: {dataset_name.upper()} (Bin Size={bin_size})\n"
                     f"Overall Acc -> Base: {acc_base_total:.2f}% | "
                     f"LDA: {acc_lda_total:.2f}% | "
                     f"DQDA: {acc_dqda_total:.2f}%")
        
        plt.suptitle(title_str, fontsize=15, fontweight='bold', y=1.05)
        plt.tight_layout()
        
        save_path = os.path.join(args.output, f"{dataset_name}_ablation_temporal_comparison.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[*] 成功绘制时序消融对比图至: {save_path}")

        # ================== 新增：计算并绘制全类平均的“首10样例”与“末10样例”对比图 ==================
        
        # 记录所有 valid_classes (即图片数 >= bin_size*2，保证至少有前10和后10不会重叠) 的首尾10样本准确率
        first_10_base_list, last_10_base_list = [], []
        first_10_lda_list, last_10_lda_list = [], []
        first_10_dqda_list, last_10_dqda_list = [], []
        
        for c in valid_classes:
            # 截取前 10 和最后 10 个预测结果，计算当前类别的平均准确率
            first_10_base_list.append(sum(history_base[c][:10]) / 10.0)
            last_10_base_list.append(sum(history_base[c][-10:]) / 10.0)
            
            first_10_lda_list.append(sum(history_lda[c][:10]) / 10.0)
            last_10_lda_list.append(sum(history_lda[c][-10:]) / 10.0)
            
            first_10_dqda_list.append(sum(history_dqda[c][:10]) / 10.0)
            last_10_dqda_list.append(sum(history_dqda[c][-10:]) / 10.0)
            
        # 在所有有效类别上计算最终大平均值
        avg_f10_base = np.mean(first_10_base_list) if first_10_base_list else 0
        avg_l10_base = np.mean(last_10_base_list) if last_10_base_list else 0
        
        avg_f10_lda = np.mean(first_10_lda_list) if first_10_lda_list else 0
        avg_l10_lda = np.mean(last_10_lda_list) if last_10_lda_list else 0
        
        avg_f10_dqda = np.mean(first_10_dqda_list) if first_10_dqda_list else 0
        avg_l10_dqda = np.mean(last_10_dqda_list) if last_10_dqda_list else 0
        
        # 开始绘制第二张图 (六根柱子的直方图)
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        
        labels_fl = ['First 10 Samples', 'Last 10 Samples']
        x_pos = np.arange(len(labels_fl))
        bar_width = 0.25
        
        vals_base = [avg_f10_base, avg_l10_base]
        vals_lda = [avg_f10_lda, avg_l10_lda]
        vals_dqda = [avg_f10_dqda, avg_l10_dqda]
        
        rects_f1 = ax2.bar(x_pos - bar_width, vals_base, bar_width, label='Baseline', color='#55a868', edgecolor='white', alpha=0.9)
        rects_f2 = ax2.bar(x_pos, vals_lda, bar_width, label='LDA', color='#4C72B0', edgecolor='white', alpha=0.9)
        rects_f3 = ax2.bar(x_pos + bar_width, vals_dqda, bar_width, label='DQDA', color='#DD8452', edgecolor='white', alpha=0.9)
        
        ax2.set_title(f"First vs Last 10 Samples Avg Accuracy: {dataset_name.upper()}\n(Averaged over {len(valid_classes)} valid classes)", fontsize=13, fontweight='bold')
        ax2.set_ylabel("Average Accuracy", fontsize=11)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels_fl, fontsize=12, fontweight='bold')
        ax2.set_ylim(0, 1.2) # 给图例和数值标签预留空间
        
        # 在柱状图上方标注具体数值
        for rects in [rects_f1, rects_f2, rects_f3]:
            for rect in rects:
                height = rect.get_height()
                ax2.annotate(f'{height:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), 
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')
                            
        ax2.legend(loc='upper right', fontsize=10)
        ax2.grid(axis='y', linestyle='--', alpha=0.6)
        
        save_path_fl = os.path.join(args.output, f"{dataset_name}_first_last_10_comparison.png")
        plt.tight_layout()
        plt.savefig(save_path_fl, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[*] 成功绘制首尾 10 样例全局均值对比图至: {save_path_fl}")

if __name__ == "__main__":
    main()