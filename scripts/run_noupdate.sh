#!/bin/bash
datasets=(fgvc caltech101 stanford_cars dtd eurosat oxford_flowers food101 oxford_pets sun397 ucf101)
num_components=(2 4 5)

gpu_count=8
job_index=0

for num_component in "${num_components[@]}"; do
  gpu_id=$((job_index % gpu_count))
  (
    for dataset in "${datasets[@]}"; do
      CUDA_VISIBLE_DEVICES="$gpu_id" python "vMF.py" \
        --datasets "$dataset" \
        --backbone "ViT-B/16" \
        --num-components "$num_component" \
        --no-update-norm \
        --output "output/vitb16/cd/vMF_M${num_component}/" \
        --alpha 1 \
        --batch-size 128
    done
  ) &
  job_index=$((job_index + 1))

  if (( job_index % gpu_count == 0 )); then
    wait
  fi
done

wait