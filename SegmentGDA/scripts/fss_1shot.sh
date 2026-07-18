#!/bin/bash

# SegmentGDA: FSS-1000 1-shot (DINOv2 ViT-L + SAM ViT-H)


for fold in 0;
do
  python SegmentGDA/main.py \
    --benchmark fss \
    --fold ${fold} \
    --nshot 1 \
    --datapath ${DATAPATH:-./data} \
    --img-size 1024 \
    --temperature 0.12 \
    --regularization 1e-4 \
    --use_mahalanobis \
    --use_prototypes \
    --num_prototypes 1 \
    --use_lda \
    --num_points 10 \
    --point_threshold 0.68 \
    --multimask_output 1 \
    --use_box_prompt \
    --num_merging_masks 5 \
    --use_tta \
    --use_pamr \
    --use_dinov2 \
    --use_sam \
    --visualize \
    --log-root "output/fss_1shot/fold${fold}"
done
wait

echo "FSS-1000 1-shot completed."
