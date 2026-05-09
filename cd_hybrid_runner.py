import os
import random
import argparse
import wandb
from tqdm import tqdm
from datetime import datetime
import torch
import torch.nn.functional as F
from torch.linalg import slogdet
import clip
from utils import *
import csv
import xml.etree.ElementTree as ET

def load_partial_args_from_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    xml_args = {}
    for tag in ['model_ema_beta', 'learning_rate', 'alpha', 'dqda_threshold']:
        if root.find(tag) is not None:
            xml_args[tag.replace('-', '_')] = float(root.find(tag).text)
    return xml_args

def get_arguments():
    """Get arguments of the test-time adaptation with hyperparameters."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to XML config file')

    # Required arguments
    parser.add_argument('--datasets', required=True, help="Datasets to process, separated by '/'.")
    parser.add_argument('--backbone', required=True, choices=['RN50', 'ViT-B/16'], help='CLIP model backbone.')

    # Tunable hyperparameters
    parser.add_argument('--alpha', type=float, default=1.0, help='Weight for GMM adjustment term.')
    parser.add_argument('--model-ema-beta', type=float, default=0.99, help='EMA decay rate for model parameters.')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate for LN or BN layers.')
    parser.add_argument('--epsilon', type=float, default=1e-4, help='Covariance regularization strength.')
    parser.add_argument('--sigma', type=float, default=0.1, help='Prior covariance scale.')
    parser.add_argument('--batch-size', type=int, default=64, help='Test batch size.')
    
    # 【新增】：用于网格搜索的 DQDA 软计数阈值
    parser.add_argument('--dqda-threshold', type=float, default=5.0, help='Threshold of soft count to switch from LDA to DQDA.')

    # Optional arguments
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging.')
    parser.add_argument('--data-root', default='/home/liangyiwen/dataset', help='Path to datasets.')
    parser.add_argument('--output', default='./output/', help='Output directory.')

    args = parser.parse_args()

    if args.config:
        xml_args = load_partial_args_from_xml(args.config)
        for key, val in xml_args.items():
            setattr(args, key, val)  

    return args

def print_hyperparameters(args):
    """Print all tunable hyperparameters."""
    print("\n=== Hyperparameter Settings ===")
    print(f"GMM Adjustment Alpha: {args.alpha}")
    print(f"Covariance Regularization Epsilon: {args.epsilon}")
    print(f"Prior Covariance Sigma: {args.sigma}")
    print(f"Model EMA Beta: {args.model_ema_beta}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Test Batch Size: {args.batch_size}")
    print(f"Hybrid DQDA Threshold: {args.dqda_threshold}") # 打印新增阈值
    print("===============================\n")

def initialize_state(clip_weights, args):
    """Initialize GMM state for Hybrid LDA-DQDA."""
    K, D = clip_weights.shape[1], clip_weights.shape[0]
    return {
        'mu': clip_weights.T.clone().cuda(),
        # DQDA 使用的类专属对角方差
        'sigma_sums': torch.zeros(K, D).cuda(),
        'sigma_counts': torch.zeros(K).cuda(),
        # LDA 使用的全局共享全协方差
        'sigma_sum': torch.zeros(D, D).cuda(),
        'sigma_count': torch.tensor(0.0).cuda(),
        'ct': torch.ones(K).cuda(),
        'D': D,
        'K': K,
        'cfg': {
            'epsilon': args.epsilon,
            'sigma': args.sigma,
            'alpha': args.alpha,
            'dqda_threshold': args.dqda_threshold, # 传入软计数阈值
        },
    }

def get_domains(dataset_name):
    domain_map = {
        'low_light_cifar10': [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75],
        'fmow': list(range(16)),
        'yearbook': list(range(1930, 2013)),
        'rmnist': list(range(0, 90, 10))
    }
    return domain_map.get(dataset_name, [])

def compute_loss(logits_zs, logits_adapted):
    target_probs = F.softmax(logits_adapted.detach(), dim=1) 
    log_probs = F.log_softmax(logits_zs, dim=1) 
    loss = -torch.mean(torch.sum(target_probs * log_probs, dim=1)) 
    return loss

def initialize_ema_params(clip_model, backbone):
    ema_params = {}
    for name, param in clip_model.named_parameters():
        if (backbone == 'RN50' and 'bn' in name.lower()) or \
           (backbone == 'ViT-B/16' and 'ln' in name.lower()):
            ema_params[name] = param.data.clone().detach()
    return ema_params

def apply_ema(clip_model, ema_params, beta=0.99):
    with torch.no_grad():
        for name, param in clip_model.named_parameters():
            if name in ema_params:
                ema_params[name] = beta * ema_params[name] + (1 - beta) * param.data
                param.data.copy_(ema_params[name])    

def get_ln_bn_params(clip_model, backbone):
    if backbone == 'RN50':
        ln_bn_params = [param for name, param in clip_model.named_parameters() if 'bn' in name.lower()]
    elif backbone == 'ViT-B/16':
        ln_bn_params = [param for name, param in clip_model.named_parameters() if 'ln' in name.lower()]
    return ln_bn_params

def test_time_adaptation_em(images, clip_model, clip_weights, state_dict):
    """Hybrid EM adaptation: Dynamic switch between LDA and DQDA per class."""
    device = images.device

    # Unpack state parameters
    mu_prev = state_dict['mu']  # [K, D]
    sigma_sum_prev = state_dict['sigma_sum']       # [D, D] (LDA)
    sigma_count_prev = state_dict['sigma_count']   # scalar (LDA)
    sigma_sums_prev = state_dict['sigma_sums']     # [K, D] (DQDA)
    sigma_counts_prev = state_dict['sigma_counts'] # [K] (DQDA)
    D, K, cfg = state_dict['D'], state_dict['K'], state_dict['cfg']

    with torch.no_grad():
        # ================== Feature Extraction & E-Step ==================
        x = clip_model.encode_image(images).float().squeeze(1)
        x = x / x.norm(dim=-1, keepdim=True)
        logits_zs = 100.0 * x @ clip_weights.float()
        P_zs = F.softmax(logits_zs, dim=1)

        # ================== M-Step Parameter Update ==================
        sum_pk = P_zs.sum(0)  # [K]
        sum_pk_x = torch.einsum('bk,bd->kd', P_zs, x)  # [K, D]

        # Mean update (Shared across both modes)
        ct_new = state_dict['ct'] + sum_pk
        mu_new = (state_dict['ct'][:, None] * mu_prev + sum_pk_x) / (ct_new[:, None] + 1e-8)

        # Base difference
        diff = x.unsqueeze(1) - mu_prev.unsqueeze(0)  # [B, K, D]

        # --- 1. LDA Covariance Update (Global Full Matrix) ---
        weighted_diff_lda = torch.einsum('bk,bkd,bke->de', P_zs, diff, diff)  # [D, D]
        sigma_sum_new = sigma_sum_prev + weighted_diff_lda
        sigma_count_new = sigma_count_prev + x.size(0)
        
        sigma_reg_lda = (sigma_sum_new / sigma_count_new) * (1 - cfg['epsilon']) + \
                        cfg['epsilon'] * torch.eye(D, device=device) * (cfg['sigma']**2) # [D, D]

        # --- 2. DQDA Covariance Update (Class-wise Diagonal Matrix) ---
        weighted_diff_dqda = torch.sum(P_zs.unsqueeze(-1) * (diff ** 2), dim=0)  # [K, D]
        sigma_sums_new = sigma_sums_prev + weighted_diff_dqda
        sigma_counts_new = sigma_counts_prev + sum_pk
        
        sigma_k_dqda = sigma_sums_new / (sigma_counts_new.unsqueeze(-1) + 1e-8) # [K, D]
        sigma_regs_dqda = (1 - cfg['epsilon']) * sigma_k_dqda + cfg['epsilon'] * (cfg['sigma']**2) # [K, D]

        # ================== Discriminant Function (Score Calculation) ==================
        diff_mu = x.unsqueeze(1) - mu_new.unsqueeze(0)  # [B, K, D]

        # --- 1. Compute scores assuming ALL classes use LDA ---
        sigma_inv_lda = torch.linalg.pinv(sigma_reg_lda) # [D, D]
        quad_term_lda = -0.5 * torch.einsum('bkd,de,bke->bk', diff_mu, sigma_inv_lda, diff_mu) # [B, K]
        try:
            L = torch.linalg.cholesky(sigma_reg_lda)
            log_det_lda = 2 * torch.sum(torch.log(torch.diag(L)))
        except:
            log_det_lda = torch.linalg.slogdet(sigma_reg_lda)[1]
        score_lda = quad_term_lda - 0.5 * log_det_lda # [B, K]

        # --- 2. Compute scores assuming ALL classes use DQDA ---
        sigma_invs_dqda = 1.0 / sigma_regs_dqda # [K, D]
        quad_term_dqda = -0.5 * torch.sum((diff_mu ** 2) * sigma_invs_dqda.unsqueeze(0), dim=-1) # [B, K]
        log_dets_dqda = torch.sum(torch.log(sigma_regs_dqda), dim=-1) # [K]
        score_dqda = quad_term_dqda - 0.5 * log_dets_dqda # [B, K]

        # --- 3. Dynamic Masking (The Magic Happens Here) ---
        # 掩码：如果某个类别的软计数累积超过了设定的阈值，则该类别切换为 DQDA，否则保持 LDA
        mask = (sigma_counts_new > cfg['dqda_threshold']).unsqueeze(0) # [1, K]
        
        # 将符合条件的类别的分数替换为 DQDA，其余保留 LDA
        hybrid_scores = torch.where(mask, score_dqda, score_lda) # [B, K]

        log_prior = torch.log(torch.tensor(1.0 / K, device=device))
        logits_gmm = hybrid_scores + log_prior
        logits_adapted = logits_zs + cfg['alpha'] * logits_gmm

        # ================== State Update ==================
        state_dict['mu'] = mu_new
        state_dict['ct'] = ct_new
        state_dict['sigma_sum'] = sigma_sum_new
        state_dict['sigma_count'] = sigma_count_new
        state_dict['sigma_sums'] = sigma_sums_new
        state_dict['sigma_counts'] = sigma_counts_new

    # 将 mask 转换为 int 并统计当前使用 DQDA 的类别数量（可选：用于外层打印监控）
    num_dqda_classes = mask.sum().item()

    return logits_adapted, state_dict, num_dqda_classes

def adaptation_step(images, clip_model, clip_weights, state_dict, ema_params, optimizer, args):
    """Single adaptation step with EMA update"""
    with torch.no_grad():
        logits_adapted, updated_state, num_dqda_classes = test_time_adaptation_em(images, clip_model, clip_weights, state_dict)

    # Gradient update
    optimizer.zero_grad()
    x = clip_model.encode_image(images).float()
    x = x / x.norm(dim=-1, keepdim=True)
    logits_zs = 100.0 * x @ clip_weights.float()
    loss = compute_loss(logits_zs, logits_adapted)
    loss.backward()
    optimizer.step()

    # EMA update
    apply_ema(clip_model, ema_params, args.model_ema_beta)

    return logits_adapted, updated_state, ema_params, num_dqda_classes

def main():
    random.seed(1)
    torch.manual_seed(1)

    args = get_arguments()
    print_hyperparameters(args)
    
    # 文件名增加 dqda_threshold 标记，方便网格搜索区分结果
    save_file = f"{args.output}cd_{args.datasets}_alpha{args.alpha}_thresh{args.dqda_threshold}_ema{args.model_ema_beta}.csv"
    os.makedirs(os.path.dirname(save_file), exist_ok=True) 

    with open(save_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Set-ID', 'Accuracy'])

        print(args.datasets)
        datasets = args.datasets.split('/')  

        for dataset_name in datasets:
            clip_model, preprocess = clip.load(args.backbone)
            clip_model.eval()
            
            print(f"Processing {dataset_name} dataset.")

            test_loader, classnames, template = build_test_data_loader(
                dataset_name, args.data_root, preprocess, args.batch_size
            )

            clip_weights = clip_classifier(classnames, template, clip_model)
            global_state = initialize_state(clip_weights, args)

            ema_params = initialize_ema_params(clip_model, args.backbone)
            ln_bn_params = get_ln_bn_params(clip_model, args.backbone)
            optimizer = torch.optim.Adam(ln_bn_params, lr=args.learning_rate) 

            domain_correct = 0
            domain_samples = 0

            # 使用 tqdm 进度条，并在后缀中展示当前进入 DQDA 模式的类别数量
            pbar = tqdm(test_loader)
            for images, targets in pbar:
                images, targets = images.cuda(), targets.cuda()

                logits, global_state, ema_params, num_dqda = adaptation_step(
                    images, clip_model, clip_weights, global_state, ema_params, optimizer, args
                )

                preds = logits.argmax(dim=1)              
                correct = (preds == targets).sum().item()  
                domain_correct += correct
                domain_samples += targets.size(0)
                
                # 动态显示有多少类别切换到了 DQDA 模式
                pbar.set_postfix({'DQDA_Classes': f"{num_dqda}/{global_state['K']}"})

            domain_acc = domain_correct / domain_samples * 100
            writer.writerow([dataset_name, domain_acc])
            print(f"{dataset_name}: {domain_acc} (Samples: {domain_samples})\n")

if __name__ == "__main__":
    main()