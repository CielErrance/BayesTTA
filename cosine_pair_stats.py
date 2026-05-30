import argparse
import os
import random

import numpy as np
import torch
import clip
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

from utils import build_test_data_loader

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', required=True, help="Datasets to process, separated by '/'.")
    parser.add_argument('--backbone', required=True, choices=['RN50', 'ViT-B/16'], help='CLIP model backbone.')
    parser.add_argument('--data-root', default='/home/liangyiwen/dataset', help='Path to datasets.')
    parser.add_argument('--batch-size', type=int, default=128, help='Test batch size.')
    parser.add_argument('--num-pairs', type=int, default=100, help='Number of random pairs to sample.')
    parser.add_argument('--seed', type=int, default=1, help='Random seed.')
    parser.add_argument('--num-classes', type=int, default=1, help='Number of classes to plot per dataset.')
    parser.add_argument('--plot-dir', default='output/plots_KDE', help='Directory to save KDE plots.')
    return parser.parse_args()


def build_preprocess(resolution=224):
    normalize = transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
    return transforms.Compose([
        transforms.Resize(resolution, interpolation=BICUBIC),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        normalize
    ])


def sample_same_class_pairs(labels, num_pairs, generator):
    labels = labels.cpu().numpy()
    unique_labels, counts = np.unique(labels, return_counts=True)
    valid_labels = unique_labels[counts >= 2]

    if valid_labels.size == 0:
        raise ValueError('Need at least one class with 2+ samples to form pairs.')

    indices_by_label = {}
    for label in valid_labels:
        indices_by_label[int(label)] = np.flatnonzero(labels == label)

    idx1 = np.empty(num_pairs, dtype=np.int64)
    idx2 = np.empty(num_pairs, dtype=np.int64)
    label_list = valid_labels.tolist()

    for i in range(num_pairs):
        label_idx = int(torch.randint(0, len(label_list), (1,), generator=generator).item())
        label = label_list[label_idx]
        candidates = indices_by_label[label]
        first = candidates[torch.randint(0, len(candidates), (1,), generator=generator).item()]
        second = candidates[torch.randint(0, len(candidates), (1,), generator=generator).item()]
        while second == first:
            second = candidates[torch.randint(0, len(candidates), (1,), generator=generator).item()]
        idx1[i] = first
        idx2[i] = second

    return torch.from_numpy(idx1), torch.from_numpy(idx2)


def compute_cosine_stats(features, labels, num_pairs, seed):
    num_samples = features.size(0)
    if num_samples < 2:
        raise ValueError('Need at least 2 samples to form pairs.')

    generator = torch.Generator()
    generator.manual_seed(seed)
    idx1, idx2 = sample_same_class_pairs(labels, num_pairs, generator)

    feats1 = features[idx1]
    feats2 = features[idx2]
    cosine = torch.sum(feats1 * feats2, dim=1).cpu().numpy()

    stats = {
        'count': int(cosine.size),
        'mean': float(np.mean(cosine)),
        'std': float(np.std(cosine)),
        'min': float(np.min(cosine)),
        'p25': float(np.percentile(cosine, 25)),
        'median': float(np.median(cosine)),
        'p75': float(np.percentile(cosine, 75)),
        'max': float(np.max(cosine)),
    }
    return stats


def select_random_classes(labels, num_classes, seed):
    labels_np = labels.cpu().numpy()
    unique_labels, counts = np.unique(labels_np, return_counts=True)
    valid_labels = unique_labels[counts >= 2]
    if valid_labels.size == 0:
        raise ValueError('Need at least one class with 2+ samples to plot.')
    num_classes = min(num_classes, valid_labels.size)
    rng = np.random.RandomState(seed)
    selected = rng.choice(valid_labels, size=num_classes, replace=False)
    return selected.tolist()


def compute_class_cosines(features, labels, class_id):
    mask = labels == class_id
    class_feats = features[mask]
    if class_feats.size(0) < 2:
        return None
    center = class_feats.mean(dim=0)
    center = center / (center.norm(dim=-1, keepdim=True) + 1e-8)
    cosines = torch.sum(class_feats * center, dim=1).cpu().numpy()
    return cosines


def main():
    args = get_arguments()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    clip_model, _ = clip.load(args.backbone)
    clip_model.eval()

    preprocess = build_preprocess(resolution=224)
    datasets = args.datasets.split('/')

    plot_payloads = []

    for dataset_name in datasets:
        test_loader, classnames, _ = build_test_data_loader(
            dataset_name, args.data_root, preprocess, args.batch_size
        )

        features = []
        labels = []
        with torch.no_grad():
            for images, targets in test_loader:
                if isinstance(images, list):
                    images = images[-1]
                images = images.cuda()
                feats = clip_model.encode_image(images).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)
                features.append(feats.cpu())
                labels.append(targets.cpu())

        features = torch.cat(features, dim=0)
        labels = torch.cat(labels, dim=0)
        stats = compute_cosine_stats(features, labels, args.num_pairs, args.seed)

        print(f"Dataset: {dataset_name}")
        print(f"Samples: {features.size(0)}")
        print(f"Pairs: {stats['count']}")
        print(
            "Cosine stats - mean: {mean:.6f}, std: {std:.6f}, min: {min:.6f}, "
            "p25: {p25:.6f}, median: {median:.6f}, p75: {p75:.6f}, max: {max:.6f}".format(**stats)
        )

        selected_classes = select_random_classes(labels, args.num_classes, args.seed)
        plot_payloads.append((dataset_name, classnames, features, labels, selected_classes))

    if plot_payloads:
        fig_height = 3.5 * len(plot_payloads)
        _, axes = plt.subplots(len(plot_payloads), 1, figsize=(9, fig_height), squeeze=False)

        for row_idx, (dataset_name, classnames, features, labels, selected_classes) in enumerate(plot_payloads):
            ax = axes[row_idx][0]
            for class_id in selected_classes:
                cosines = compute_class_cosines(features, labels, class_id)
                if cosines is None:
                    continue
                class_label = str(class_id)
                if classnames and class_id < len(classnames):
                    class_label = classnames[class_id]
                sns.kdeplot(cosines, ax=ax, label=class_label, fill=False)

            ax.set_title(dataset_name)
            ax.set_xlabel('Cosine similarity to class center')
            ax.set_ylabel('Density')
            ax.legend()

        plt.tight_layout()
        os.makedirs(args.plot_dir, exist_ok=True)
        dataset_tag = "_".join([name.replace('/', '-') for name in datasets])
        output_path = os.path.join(args.plot_dir, f"kde_{dataset_tag}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    import sys
    sys.argv = [
        "cosine_pair_stats.py",
        # "--datasets", "fgvc/caltech101/stanford_cars/dtd/eurosat/oxford_flowers/food101/oxford_pets/sun397/ucf101",
        "--datasets", "oxford_flowers",
        "--backbone", "ViT-B/16",
    ]
    main()
