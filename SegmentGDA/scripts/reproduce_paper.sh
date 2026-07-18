#!/bin/bash
# ============================================================
# SegmentGDA Paper Reproduction Script
# ============================================================
# Reproduces all main paper results.
#
# Paper results:
#   COCO-20i:   1-shot 42.1%, 5-shot 62.5%
#   FSS-1000:   1-shot 82.9%, 5-shot 89.8%
#   LVIS-92i:   1-shot 26.2%, 5-shot 41.8%
#   PASCAL-5i:  1-shot 59.5%, 5-shot 82.2%
#
# Prerequisites:
#   1. Download checkpoints: bash scripts/download_checkpoints.sh
#   2. Prepare dataset: see README.md for data preparation
#   3. Install dependencies: pip install -r requirements.txt
#
# Usage:
#   bash scripts/reproduce_paper.sh [benchmark] [shot]
#   e.g. bash scripts/reproduce_paper.sh coco 5
#        bash scripts/reproduce_paper.sh all all
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
cd "$PROJECT_DIR"

# Default dataset path (override with env variable)
DATAPATH="${DATAPATH:-./data}"
PYTHON="${PYTHON:-python}"

# Paper configuration (DINOv2 ViT-L + SAM ViT-H)
COMMON_ARGS="--img-size 1024 --temperature 0.12 --regularization 1e-4"
COMMON_ARGS="$COMMON_ARGS --use_mahalanobis --use_prototypes --use_lda"
COMMON_ARGS="$COMMON_ARGS --num_points 10 --point_threshold 0.68 --multimask_output 1"
COMMON_ARGS="$COMMON_ARGS --use_box_prompt --num_merging_masks 5 --use_tta"
COMMON_ARGS="$COMMON_ARGS --use_dinov2 --use_sam"

# ============================================================
# COCO-20i
# ============================================================
run_coco_1shot() {
    echo "=== COCO-20i 1-shot ==="
    local total=0
    for fold in 0 1 2 3; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark coco --fold $fold --nshot 1 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/coco_1shot/fold${fold}"
    done
    echo "COCO-20i 1-shot done."
}

run_coco_5shot() {
    echo "=== COCO-20i 5-shot ==="
    for fold in 0 1 2 3; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark coco --fold $fold --nshot 5 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/coco_5shot/fold${fold}"
    done
    echo "COCO-20i 5-shot done."
}

# ============================================================
# FSS-1000
# ============================================================
run_fss_1shot() {
    echo "=== FSS-1000 1-shot ==="
    $PYTHON SegmentGDA/main.py \
        --benchmark fss --fold 0 --nshot 1 \
        --datapath "$DATAPATH" \
        $COMMON_ARGS \
        --num_prototypes 1 --use_pamr \
        --log-root "output/fss_1shot/fold0"
    echo "FSS-1000 1-shot done."
}

run_fss_5shot() {
    echo "=== FSS-1000 5-shot ==="
    $PYTHON SegmentGDA/main.py \
        --benchmark fss --fold 0 --nshot 5 \
        --datapath "$DATAPATH" \
        $COMMON_ARGS \
        --num_prototypes 1 --use_pamr \
        --log-root "output/fss_5shot/fold0"
    echo "FSS-1000 5-shot done."
}

# ============================================================
# LVIS-92i
# ============================================================
run_lvis_1shot() {
    echo "=== LVIS-92i 1-shot ==="
    for fold in 0 1 2 3 4 5 6 7 8 9; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark lvis --fold $fold --nshot 1 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/lvis_1shot/fold${fold}"
    done
    echo "LVIS-92i 1-shot done."
}

run_lvis_5shot() {
    echo "=== LVIS-92i 5-shot ==="
    for fold in 0 1 2 3 4 5 6 7 8 9; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark lvis --fold $fold --nshot 5 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/lvis_5shot/fold${fold}"
    done
    echo "LVIS-92i 5-shot done."
}

# ============================================================
# PASCAL-5i
# ============================================================
run_pascal_1shot() {
    echo "=== PASCAL-5i 1-shot ==="
    for fold in 0 1 2 3; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark pascal --fold $fold --nshot 1 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/pascal_1shot/fold${fold}"
    done
    echo "PASCAL-5i 1-shot done."
}

run_pascal_5shot() {
    echo "=== PASCAL-5i 5-shot ==="
    for fold in 0 1 2 3; do
        echo "--- Fold $fold ---"
        $PYTHON SegmentGDA/main.py \
            --benchmark pascal --fold $fold --nshot 5 \
            --datapath "$DATAPATH" \
            $COMMON_ARGS \
            --num_prototypes 1 --use_ks_estimator --no_pamr \
            --log-root "output/pascal_5shot/fold${fold}"
    done
    echo "PASCAL-5i 5-shot done."
}

# ============================================================
# Main
# ============================================================
BENCHMARK="${1:-all}"
SHOT="${2:-all}"

if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "coco" ]; then
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then run_coco_1shot; fi
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then run_coco_5shot; fi
fi

if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "fss" ]; then
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then run_fss_1shot; fi
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then run_fss_5shot; fi
fi

if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "lvis" ]; then
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then run_lvis_1shot; fi
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then run_lvis_5shot; fi
fi

if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "pascal" ]; then
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then run_pascal_1shot; fi
    if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then run_pascal_5shot; fi
fi

echo ""
echo "============================================"
echo " All evaluations completed!"
echo " Results saved to output/"
echo "============================================"
