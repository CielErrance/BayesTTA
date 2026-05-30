#!/bin/bash
datasets=(fgvc caltech101 stanford_cars dtd eurosat oxford_flowers food101 oxford_pets sun397 ucf101)

for dataset in "${datasets[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python qda_riemann_cd.py \
    --datasets "$dataset" \
    --backbone "ViT-B/16" \
    --no-update-norm \
    --output "output/vitb16/cd/QDA_riemann/" \
    --alpha 100
done