#!/bin/bash
datasets=(eurosat fgvc caltech101 stanford_cars dtd oxford_flowers food101 oxford_pets sun397 ucf101)

for dataset in "${datasets[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python plot_accuracy_curve.py \
    --datasets "$dataset" \
    --backbone "ViT-B/16" \
    --output "output/plots_alpha100/" 
done