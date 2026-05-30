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
    parser.add_argument('--num-components', type=int, default=1, help='Number of vMF components per class.')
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
    print(f"Num Components: {args.num_components}")
    print(f"Model EMA Beta: {args.model_ema_beta}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Test Batch Size: {args.batch_size}")
    print("===============================\n")

def initialize_state(clip_weights, args):
    """Initialize GMM state using command-line arguments."""
    K, D = clip_weights.shape[1], clip_weights.shape[0]
    num_components = args.num_components
    mu_init = clip_weights.T.clone().cuda()
    mu = mu_init[:, None, :].repeat(1, num_components, 1)
    if num_components > 1:
        # Split each class center into multiple nearby components via small perturbations.
        noise = torch.randn_like(mu)
        mu = mu + 1e-3 * noise
    mu = mu / (mu.norm(dim=-1, keepdim=True) + 1e-8)
    pi = torch.full((K, num_components), 1.0 / num_components, device=mu.device)
    return {
        'mu': mu,
        'sum_x': torch.zeros(K, num_components, D).cuda(),
        'comp_counts': torch.zeros(K, num_components).cuda(),
        'pi': pi,
        'kappa_init': 1500.0,
        'D': D,
        'K': K,
        'M': num_components,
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
    """Stable version supporting vMF only"""
    device = images.device

    # Unpack state parameters
    mu_prev = state_dict['mu'].float()  # [K,M,D]
    sum_x_prev = state_dict['sum_x'].float()  # [K,M,D]
    comp_counts_prev = state_dict['comp_counts'].float()  # [K,M]
    pi_prev = state_dict['pi'].float()  # [K,M]
    D = state_dict['D']
    K = state_dict['K']
    M = state_dict['M']
    cfg = state_dict['cfg']

    with torch.no_grad():
        # ================== Feature Extraction & E-Step ==================
        x = clip_model.encode_image(images).float().squeeze(1)
        x = x / x.norm(dim=-1, keepdim=True)
        logits_zs = 100.0 * x @ clip_weights.float()
        P_zs = F.softmax(logits_zs, dim=1)

        # ================== vMF Mixture E-Step ==================
        if comp_counts_prev.sum() == 0:
            kappa_prev = torch.full_like(comp_counts_prev, state_dict['kappa_init'])
        else:
            comp_norm = torch.norm(sum_x_prev, dim=-1)
            denom_prev = comp_counts_prev + 1e-8
            r_bar_prev = torch.clamp(comp_norm / denom_prev, min=0.0, max=1.0 - 1e-6)
            kappa_prev = r_bar_prev * (D - r_bar_prev ** 2) / (1.0 - r_bar_prev ** 2 + 1e-8)
            kappa_prev = torch.clamp(kappa_prev, min=0.0, max=1e4)

        cos_prev = torch.einsum('bd,kmd->bkm', x, mu_prev)
        kappa_safe_prev = torch.clamp(kappa_prev, min=1e-8)
        log_c_d_prev = (D / 2.0 - 1.0) * torch.log(kappa_safe_prev) - kappa_safe_prev
        log_pi_prev = torch.log(pi_prev + 1e-8)
        comp_logit = log_pi_prev.unsqueeze(0) + kappa_prev.unsqueeze(0) * cos_prev + log_c_d_prev.unsqueeze(0)
        comp_weights = torch.softmax(comp_logit, dim=2)
        resp = P_zs.unsqueeze(-1) * comp_weights

        # ================== vMF Mixture M-Step ==================
        sum_resp = resp.sum(dim=0)  # [K,M]
        sum_resp_x = torch.einsum('bkm,bd->kmd', resp, x)  # [K,M,D]

        sum_x_new = sum_x_prev + sum_resp_x
        comp_counts_new = comp_counts_prev + sum_resp

        mu_new = sum_x_new / (comp_counts_new.unsqueeze(-1) + 1e-8)
        mu_new = mu_new / (mu_new.norm(dim=-1, keepdim=True) + 1e-8)

        comp_norm_new = torch.norm(sum_x_new, dim=-1)
        denom_new = comp_counts_new + 1e-8
        r_bar_new = torch.clamp(comp_norm_new / denom_new, min=0.0, max=1.0 - 1e-6)
        kappa_new = r_bar_new * (D - r_bar_new ** 2) / (1.0 - r_bar_new ** 2 + 1e-8)
        kappa_new = torch.clamp(kappa_new, min=0.0, max=1e4)

        pi_new = comp_counts_new / (comp_counts_new.sum(dim=1, keepdim=True) + 1e-8)

        # ================== Discriminant Function ==================
        cos_new = torch.einsum('bd,kmd->bkm', x, mu_new)
        kappa_safe = torch.clamp(kappa_new, min=1e-8)
        log_c_d = (D / 2.0 - 1.0) * torch.log(kappa_safe) - kappa_safe
        log_pi = torch.log(pi_new + 1e-8)
        logits_vmf = torch.logsumexp(
            log_pi.unsqueeze(0) + kappa_new.unsqueeze(0) * cos_new + log_c_d.unsqueeze(0),
            dim=2
        )
        # Z-score normalize logits along class dimension before combining
        logits_zs_norm = (logits_zs - logits_zs.mean(dim=1, keepdim=True)) / (
            logits_zs.std(dim=1, keepdim=True) + 1e-6
        )
        logits_vmf_norm = (logits_vmf - logits_vmf.mean(dim=1, keepdim=True)) / (
            logits_vmf.std(dim=1, keepdim=True) + 1e-6
        )
        logits_adapted = logits_zs_norm + cfg['alpha'] * logits_vmf_norm

        # ================== State Update (By Mode) ==================
        state_dict['mu'] = mu_new
        state_dict['sum_x'] = sum_x_new
        state_dict['comp_counts'] = comp_counts_new
        state_dict['pi'] = pi_new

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
    # import sys
    # sys.argv = [
    #     "vMF.py",
    #     "--datasets", "oxford_flowers",
    #     "--backbone", "ViT-B/16",
    #     "--no-update-norm",
    #     "--num-components", "3",
    #     "--batch-size", "128",
    # ]
    main()




