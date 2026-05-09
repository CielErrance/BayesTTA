#!/usr/bin/env python3
"""Generate rotated MNIST dataset (clockwise 0 to 80 degrees, step 10).

Output structure:
    rmnist/<angle>/<split>/<label>/<image>.png
Where split is:
    1 -> train
    2 -> test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from torchvision.datasets import MNIST


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate rotated MNIST dataset.")
    parser.add_argument(
        "--mnist-raw",
        type=str,
        default="~/dataset/MNIST/raw",
        help="Path to MNIST raw folder (default: ~/dataset/MNIST/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="~/dataset/rmnist",
        help="Output folder for rotated MNIST (default: ~/dataset/rmnist).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing images if they already exist.",
    )
    return parser.parse_args()


def resolve_mnist_root(mnist_raw: Path) -> Path:
    """Convert a raw-folder path .../MNIST/raw to torchvision MNIST root."""
    raw = mnist_raw.expanduser().resolve()
    if raw.name != "raw" or raw.parent.name != "MNIST":
        raise ValueError(
            f"Expected a path like .../MNIST/raw, got: {raw}"
        )
    return raw.parent.parent


def save_split(dataset: MNIST, split_id: str, angle: int, out_dir: Path, overwrite: bool) -> None:
    class_counts = {i: 0 for i in range(10)}

    for img, label in dataset:
        assert isinstance(img, Image.Image)

        # PIL rotates counter-clockwise for positive angles; use negative for clockwise.
        rotated = img.rotate(-angle, resample=Image.BILINEAR, fillcolor=0)

        class_dir = out_dir / str(angle) / split_id / str(label)
        class_dir.mkdir(parents=True, exist_ok=True)

        img_idx = class_counts[label]
        class_counts[label] += 1

        out_path = class_dir / f"{img_idx:05d}.png"
        if out_path.exists() and not overwrite:
            continue
        rotated.save(out_path)


def main() -> None:
    args = parse_args()
    raw_path = Path(args.mnist_raw)
    out_dir = Path(args.out_dir).expanduser().resolve()

    mnist_root = resolve_mnist_root(raw_path)

    train_set = MNIST(root=str(mnist_root), train=True, download=False)
    test_set = MNIST(root=str(mnist_root), train=False, download=False)

    angles = list(range(0, 81, 10))
    print(f"Generating angles: {angles}")
    print(f"MNIST root: {mnist_root}")
    print(f"Output dir: {out_dir}")

    for angle in angles:
        print(f"[Angle {angle}] writing train split (1)...")
        save_split(train_set, split_id="1", angle=angle, out_dir=out_dir, overwrite=args.overwrite)

        print(f"[Angle {angle}] writing test split (2)...")
        save_split(test_set, split_id="2", angle=angle, out_dir=out_dir, overwrite=args.overwrite)

    print("Done.")


if __name__ == "__main__":
    main()
