#!/bin/bash
datasets=(fgvc caltech101 stanford_cars dtd eurosat oxford_flowers food101 oxford_pets sun397 ucf101)

# 定义要进行网格搜索的 DQDA 软计数阈值数组
thresholds=(-1)

# 双重循环进行网格搜索
for dataset in "${datasets[@]}"; do
  for thresh in "${thresholds[@]}"; do
    echo "========================================================="
    echo "Running dataset: $dataset | DQDA Threshold: $thresh"
    echo "========================================================="
    
    CUDA_VISIBLE_DEVICES=0 python cd_hybrid_runner.py \
      --datasets "$dataset" \
      --backbone "ViT-B/16" \
      --dqda-threshold "$thresh" \
      --output "output/vitb16/cd/hybrid/" \
      --config "configs/vitb16/${dataset}.xml"
      
  done
done