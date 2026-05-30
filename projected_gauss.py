import random
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
import clip
from utils import *
import csv
import xml.etree.ElementTree as ET
import torchvision.transforms as transforms
from PIL import Image

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

def load_partial_args_from_xml(xml_path):
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()
    xml_args = {}
    for tag in ['model_ema_beta', 'learning_rate', 'alpha']:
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
    parser.add_argument('--augmix-views', type=int, default=0, help='Number of AugMix views (total views = 1 + augmix-views).')
    parser.add_argument('--update-norm', dest='update_norm', action='store_true', help='Enable LN/BN parameter updates.')
    parser.add_argument('--no-update-norm', dest='update_norm', action='store_false', help='Disable LN/BN parameter updates.')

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
    print("===============================\n")

def initialize_state(clip_weights, args):
    """Initialize GMM state using command-line arguments."""
    K, D = clip_weights.shape[1], clip_weights.shape[0]
    return {
        'mu': clip_weights.T.clone().cuda(),
        'sigma_sum': torch.zeros(D, D).cuda(),
        'sigma_count': torch.tensor(0.0).cuda(),
        'ct': torch.ones(K).cuda(),
        'D': D,
        'K': K,
        'cfg': {
            'epsilon': args.epsilon,
            'sigma': args.sigma,
            'alpha': args.alpha,
        },
    }

def get_domains(dataset_name):
    """Generate domain parameter list based on dataset name."""
    domain_map = {
        'low_light_cifar10': [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75],
        'fmow': list(range(16)),
        'yearbook': list(range(1930, 2013)),
        'rmnist': list(range(0, 90, 10))
    }
    return domain_map.get(dataset_name, [])

def compute_loss(logits_zs, logits_adapted):
    """Compute cross-entropy loss (supports soft labels)."""
    # Target distribution: softmax probabilities of logits_adapted (detach gradients)
    target_probs = F.softmax(logits_adapted.detach(), dim=1)  # q ∈ R^{B×K}
    
    # Compute cross-entropy: -Σ(q * log p)
    log_probs = F.log_softmax(logits_zs, dim=1)  # log p ∈ R^{B×K}
    loss = -torch.mean(torch.sum(target_probs * log_probs, dim=1))  # scalar
    
    return loss

def build_augmix_preprocess(resolution=224, n_views=3):
    """Build AugMix augmenter (original + n_views = 4 views)."""
    normalize = transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
    base_transform = transforms.Compose([
        transforms.Resize(resolution, interpolation=BICUBIC),
        transforms.CenterCrop(resolution)
    ])
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])
    return AugMixAugmenter(
        base_transform,
        preprocess,
        n_views=n_views,
        augmix=True
    )


def flatten_augmix_batch(images, targets):
    """Flatten AugMix multi-view batch into a single tensor batch."""
    if isinstance(images, list):
        images = torch.cat(images, dim=0)
        targets = targets.repeat(len(images) // targets.size(0))
    return images, targets

def initialize_ema_params(clip_model, backbone):
    """Initialize EMA parameters of LN or BN layers based on backbone type."""
    ema_params = {}
    for name, param in clip_model.named_parameters():
        if (backbone == 'RN50' and 'bn' in name.lower()) or \
           (backbone == 'ViT-B/16' and 'ln' in name.lower()):
            # print(name)  # Output matched layer names for debugging
            ema_params[name] = param.data.clone().detach()
    return ema_params

def apply_ema(clip_model, ema_params, beta=0.99):
    """Apply EMA updates to LN or BN layer parameters."""
    with torch.no_grad():
        for name, param in clip_model.named_parameters():
            if name in ema_params:
                ema_params[name] = beta * ema_params[name] + (1 - beta) * param.data
                param.data.copy_(ema_params[name])    

def get_ln_bn_params(clip_model, backbone):
    """Retrieve LN or BN layer parameters based on backbone type."""
    if backbone == 'RN50':
        ln_bn_params = [param for name, param in clip_model.named_parameters() if 'bn' in name.lower()]
    elif backbone == 'ViT-B/16':
        ln_bn_params = [param for name, param in clip_model.named_parameters() if 'ln' in name.lower()]
    return ln_bn_params

def log_map_sphere(mu, x, eps=1e-6):
    """Log map on the unit sphere at mu for each x.

    mu: [K, D], x: [B, D] -> v: [B, K, D]
    """
    mu = mu.float()
    x = x.float()
    mu = mu / (mu.norm(dim=-1, keepdim=True) + eps)
    x = x / (x.norm(dim=-1, keepdim=True) + eps)
    cos_theta = torch.matmul(x, mu.T).clamp(-1.0 + eps, 1.0 - eps)  # [B, K]
    theta = torch.acos(cos_theta)
    sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta ** 2, min=0.0))

    scale = torch.where(sin_theta > eps, theta / sin_theta, torch.ones_like(theta))
    diff = x.unsqueeze(1) - cos_theta.unsqueeze(-1) * mu.unsqueeze(0)
    return scale.unsqueeze(-1) * diff

def test_time_adaptation_em(images, clip_model, clip_weights, state_dict, args):
    """Strict projected normal LDA with radial latent variable"""
    device = images.device

    # Unpack state parameters
    mu_prev = state_dict['mu'].float()  # [K,D]
    D = state_dict['D']
    K = state_dict['K']
    cfg = state_dict['cfg']

    sigma_sum_prev = state_dict['sigma_sum'].float()  # [D,D]
    sigma_count_prev = state_dict['sigma_count']

    with torch.no_grad():
        # ================== Feature Extraction & E-Step ==================
        x = clip_model.encode_image(images).float().squeeze(1)
        x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        logits_zs = 100.0 * x @ clip_weights.float()
        P_zs = F.softmax(logits_zs, dim=1)

        # ================== Projected Normal E-Step (radial moments) ==================
        if sigma_count_prev > 0:
            sigma_prev = sigma_sum_prev / (sigma_count_prev + 1e-8)
            sigma_prev = (1 - cfg['epsilon']) * sigma_prev + \
                         cfg['epsilon'] * torch.eye(D, device=device) * (cfg['sigma'] ** 2)
        else:
            sigma_prev = torch.eye(D, device=device) * (cfg['sigma'] ** 2)

        sigma_inv = torch.linalg.pinv(sigma_prev)
        x_sigma = x @ sigma_inv  # [B,D]
        a = torch.sum(x_sigma * x, dim=1)  # [B]
        b = x_sigma @ mu_prev.T  # [B,K]
        c = torch.sum((mu_prev @ sigma_inv) * mu_prev, dim=1)  # [K]

        a_clamped = torch.clamp(a, min=1e-6)
        disc = b ** 2 + 4.0 * a_clamped.unsqueeze(1) * (D - 1.0)
        r_mode = (b + torch.sqrt(disc)) / (2.0 * a_clamped.unsqueeze(1))
        r_mode = torch.clamp(r_mode, min=1e-6)
        scale = (1.0 / torch.sqrt(a_clamped)).unsqueeze(1)

        t_grid = torch.linspace(-6.0, 6.0, 64, device=device)
        r_grid = r_mode.unsqueeze(-1) + scale.unsqueeze(-1) * t_grid
        r_grid = torch.clamp(r_grid, min=1e-6)

        delta_t = t_grid[1] - t_grid[0]
        log_delta_r = torch.log(scale + 1e-12) + torch.log(delta_t)

        log_w = (D - 1.0) * torch.log(r_grid) \
            - 0.5 * (
                a.unsqueeze(1).unsqueeze(-1) * (r_grid ** 2)
                - 2.0 * b.unsqueeze(-1) * r_grid
                + c.unsqueeze(0).unsqueeze(-1)
            )
        log_w = log_w + log_delta_r.unsqueeze(-1)

        log_z = torch.logsumexp(log_w, dim=2)  # [B,K]
        log_r = torch.log(r_grid)
        log_r2 = 2.0 * log_r

        log_e_r = torch.logsumexp(log_w + log_r, dim=2) - log_z
        log_e_r2 = torch.logsumexp(log_w + log_r2, dim=2) - log_z
        e_r = torch.exp(log_e_r)
        e_r2 = torch.exp(log_e_r2)

        # ================== M-Step Parameter Update ==================
        sum_pk = P_zs.sum(0)  # [K]
        w1 = P_zs * e_r
        w2 = P_zs * e_r2
        sum_pk_x = torch.einsum('bk,bd->kd', w1, x)  # [K,D]

        ct_new = state_dict['ct'] + sum_pk
        mu_new = (state_dict['ct'][:, None] * mu_prev + sum_pk_x) / (ct_new[:, None] + 1e-8)

        sum_pk_xx = torch.einsum('bk,bd,be->kde', w2, x, x)  # [K,D,D]

        mu_outer = mu_new.unsqueeze(2) * mu_new.unsqueeze(1)
        term2 = mu_new.unsqueeze(2) * sum_pk_x.unsqueeze(1)
        term3 = sum_pk_x.unsqueeze(2) * mu_new.unsqueeze(1)
        term4 = sum_pk.view(K, 1, 1) * mu_outer
        cov_sum_batch = sum_pk_xx - term2 - term3 + term4

        sigma_sum_new = sigma_sum_prev + cov_sum_batch.sum(dim=0)
        sigma_count_new = sigma_count_prev + sum_pk.sum()

        # ================== Discriminant Function ==================
        log_prior = torch.log(torch.tensor(1.0 / K, device=device))
        logits_gmm = log_z + log_prior
        logits_zs_norm = (logits_zs - logits_zs.mean(dim=1, keepdim=True)) / (
            logits_zs.std(dim=1, keepdim=True) + 1e-6
        )
        logits_gmm_norm = (logits_gmm - logits_gmm.mean(dim=1, keepdim=True)) / (
            logits_gmm.std(dim=1, keepdim=True) + 1e-6
        )
        logits_adapted = logits_zs_norm + cfg['alpha'] * logits_gmm_norm

        # ================== State Update (By Mode) ==================
        state_dict['mu'] = mu_new
        state_dict['ct'] = ct_new

        state_dict['sigma_sum'] = sigma_sum_new
        state_dict['sigma_count'] = sigma_count_new

    return logits_adapted, state_dict


def adaptation_step(images, clip_model, clip_weights, state_dict, ema_params, optimizer, args):
    """Single adaptation step with EMA update"""
    # Generate pseudo labels
    with torch.no_grad():
        logits_adapted, updated_state = test_time_adaptation_em(images, clip_model, clip_weights, state_dict, args)

    if args.update_norm:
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

    return logits_adapted, updated_state, ema_params


def main():
    # Set random seed
    random.seed(1)
    torch.manual_seed(1)

    args = get_arguments()
    if args.update_norm is None:
        args.update_norm = True
    print_hyperparameters(args)  # Print hyperparameters
    
    save_file = f"{args.output}cd_{args.datasets}_alpha{args.alpha}_lr{args.learning_rate}_ema{args.model_ema_beta}.csv"
    os.makedirs(os.path.dirname(save_file), exist_ok=True)  # Ensure output directory exists

    with open(save_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Set-ID', 'Accuracy'])

        # Get dataset list (adjust according to parsed parameters)
        print(args.datasets)
        datasets = args.datasets.split('/')  # Assume '/' as separator

        for dataset_name in datasets:
            # Initialize CLIP model
            clip_model, _ = clip.load(args.backbone)
            clip_model.eval()
            
            print(f"Processing {dataset_name} dataset.")

            augmix_preprocess = build_augmix_preprocess(resolution=224, n_views=args.augmix_views)
            test_loader, classnames, template = build_test_data_loader(
                dataset_name, args.data_root, augmix_preprocess, args.batch_size
            )

            # Initialize model state
            clip_weights = clip_classifier(classnames, template, clip_model)
            global_state = initialize_state(clip_weights, args)

            # Only optimize LN layer parameters
            ema_params = initialize_ema_params(clip_model, args.backbone)
            ln_bn_params = get_ln_bn_params(clip_model, args.backbone)
            optimizer = torch.optim.Adam(ln_bn_params, lr=args.learning_rate)  # Small LR, momentum

            # Initialize global state and statistics across all domains
            domain_correct = 0
            domain_samples = 0

            for images, targets in tqdm(test_loader):
                if isinstance(images, list):
                    images = [img.cuda() for img in images]
                else:
                    images = images.cuda()
                targets = targets.cuda()

                images_aug, targets_aug = flatten_augmix_batch(images, targets)

                logits, global_state, ema_params = adaptation_step(
                    images_aug, clip_model, clip_weights, global_state, ema_params, optimizer, args
                )

                preds = logits.argmax(dim=1)
                if isinstance(images, list):
                    batch_size = targets.size(0)
                    preds_orig = preds[-batch_size:]
                    correct = (preds_orig == targets).sum().item()
                    domain_samples += batch_size
                else:
                    correct = (preds == targets).sum().item()
                    domain_samples += targets.size(0)
                domain_correct += correct

            domain_acc = domain_correct / domain_samples * 100
            writer.writerow([dataset_name, domain_acc])
            print(f"{dataset_name}: {domain_acc} (Samples: {domain_samples})")



if __name__ == "__main__":
    import sys
    sys.argv = [
        "projected_gauss.py",
        "--datasets", "eurosat",
        "--backbone", "ViT-B/16",
        "--no-update-norm"
    ]
    main()




