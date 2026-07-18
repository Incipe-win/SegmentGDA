#!/bin/bash
# ============================================================
# SegmentGDA Paper Reproduction Script
# ============================================================
# Reproduces all main paper results with automatic resume.
#
# Paper results:
#   COCO-20i:   1-shot 42.1%, 5-shot 62.5%
#   FSS-1000:   1-shot 82.9%, 5-shot 89.8%
#   LVIS-92i:   1-shot 26.2%, 5-shot 41.8%
#   PASCAL-5i:  1-shot 59.5%, 5-shot 82.2%
#
# Prerequisites:
#   1. Download checkpoints: bash SegmentGDA/scripts/download_checkpoints.sh
#   2. Prepare dataset: see README.md
#   3. export DATAPATH=/path/to/datasets
#
# Usage:
#   bash SegmentGDA/scripts/reproduce_paper.sh [benchmark] [shot]
#
#   e.g. bash SegmentGDA/scripts/reproduce_paper.sh coco 5
#        bash SegmentGDA/scripts/reproduce_paper.sh all all
#
# Resume: already-completed folds are skipped automatically.
#   FORCE_RERUN=1 bash SegmentGDA/scripts/reproduce_paper.sh  # redo all
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
cd "$PROJECT_DIR"

# Default dataset path (override with env variable)
DATAPATH="${DATAPATH:-./data}"

# Auto-detect python: prefer uv run, then .venv, then system python
if [ -n "${PYTHON:-}" ]; then
    :  # use explicitly set PYTHON
elif [ -f "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python"
elif command -v uv &>/dev/null; then
    PYTHON="uv run python"
else
    PYTHON="python"
fi
echo "Using: $PYTHON"

# Paper configuration (DINOv2 ViT-L + SAM ViT-H)
COMMON_ARGS="--img-size 1024 --temperature 0.12 --regularization 1e-4"
COMMON_ARGS="$COMMON_ARGS --use_mahalanobis --use_prototypes --use_lda"
COMMON_ARGS="$COMMON_ARGS --num_points 10 --point_threshold 0.68 --multimask_output 1"
COMMON_ARGS="$COMMON_ARGS --use_box_prompt --num_merging_masks 5 --use_tta"
COMMON_ARGS="$COMMON_ARGS --use_dinov2 --use_sam"

# Check if a fold has already been completed (log contains mIoU result)
is_fold_done() {
    if [ "${FORCE_RERUN:-0}" = "1" ]; then
        return 1  # force re-run
    fi
    local log_dir="$1"
    if [ -d "$log_dir" ] && grep -rq "mIoU:" "$log_dir" 2>/dev/null; then
        return 0  # done
    fi
    return 1  # not done
}

# Run a single fold, skipping if already completed
run_fold() {
    local label="$1" log_dir="$2"; shift 2
    # remaining args are passed to python
    if is_fold_done "$log_dir"; then
        local miou
        miou=$(grep -rh "mIoU:" "$log_dir" 2>/dev/null | tail -1 | sed -n 's/.*mIoU: *\([0-9.]*\).*/\1/p')
        echo "  [SKIP] $label — already done (mIoU: ${miou:-?})"
        return 0
    fi
    echo "  [RUN]  $label"
    $PYTHON SegmentGDA/main.py "$@"
}

# ============================================================
# COCO-20i
# ============================================================
run_coco_1shot() {
    echo "=== COCO-20i 1-shot ==="
    for fold in 0 1 2 3; do
        run_fold "COCO-20i 1-shot fold $fold" "output/coco_1shot/fold${fold}" \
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
        run_fold "COCO-20i 5-shot fold $fold" "output/coco_5shot/fold${fold}" \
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
    run_fold "FSS-1000 1-shot fold 0" "output/fss_1shot/fold0" \
        --benchmark fss --fold 0 --nshot 1 \
        --datapath "$DATAPATH" \
        $COMMON_ARGS \
        --num_prototypes 1 --use_pamr \
        --log-root "output/fss_1shot/fold0"
    echo "FSS-1000 1-shot done."
}

run_fss_5shot() {
    echo "=== FSS-1000 5-shot ==="
    run_fold "FSS-1000 5-shot fold 0" "output/fss_5shot/fold0" \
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
        run_fold "LVIS-92i 1-shot fold $fold" "output/lvis_1shot/fold${fold}" \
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
        run_fold "LVIS-92i 5-shot fold $fold" "output/lvis_5shot/fold${fold}" \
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
        run_fold "PASCAL-5i 1-shot fold $fold" "output/pascal_1shot/fold${fold}" \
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
        run_fold "PASCAL-5i 5-shot fold $fold" "output/pascal_5shot/fold${fold}" \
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

# ============================================================
# Results Summary
# ============================================================
set +e  # Don't abort on grep/awk errors in summary

print_summary() {
    echo ""
    echo "============================================"
    echo "  SegmentGDA Paper Reproduction Results"
    echo "============================================"
    echo ""
    printf "  %-16s %6s %8s %8s %8s\n" "Benchmark" "Fold" "mIoU" "Mean" "Paper"
    printf "  %-16s %6s %8s %8s %8s\n" "----------------" "-----" "--------" "--------" "--------"

    # extract_miou <log_dir> -> prints mIoU value or empty
    extract_miou() {
        if [ -d "$1" ]; then
            # find the last "mIoU:" line across all log.txt files, extract the number
            grep -rh "mIoU:" "$1" 2>/dev/null | tail -1 | sed -n 's/.*mIoU: *\([0-9.]*\).*/\1/p'
        fi
    }

    # summarize_one <label> <paper_val> <output_dir> <folds...>
    summarize_one() {
        local label="$1"; local paper="$2"; local dir="$3"; shift 3
        local folds="$*"
        local total=0.0 count=0 first=1

        for fold in $folds; do
            local log_dir="${dir}/fold${fold}"
            local miou
            miou=$(extract_miou "$log_dir")
            if [ -n "$miou" ]; then
                # Use awk for float arithmetic (more portable than bc)
                total=$(awk "BEGIN {printf \"%.4f\", $total + $miou}")
                count=$((count + 1))
                if [ $first -eq 1 ]; then
                    printf "  %-16s %6s %8.2f" "$label" "$fold" "$miou"
                    first=0
                else
                    printf "  %-16s %6s %8.2f\n" "" "$fold" "$miou"
                fi
            else
                if [ $first -eq 1 ]; then
                    printf "  %-16s %6s %8s" "$label" "$fold" "N/A"
                    first=0
                else
                    printf "  %-16s %6s %8s\n" "" "$fold" "N/A"
                fi
            fi
        done

        if [ $count -gt 0 ]; then
            local mean
            mean=$(awk "BEGIN {printf \"%.1f\", $total / $count}")
            printf " %8.1f %8s\n" "$mean" "$paper"
        elif [ $first -eq 0 ]; then
            # Printed fold lines but no data — close the row
            printf " %8s %8s\n" "N/A" "$paper"
        fi
    }

    # Only print benchmarks that were actually run
    if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "coco" ]; then
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then
            summarize_one "COCO-20i 1-shot"  "42.1" "output/coco_1shot"  0 1 2 3
        fi
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then
            summarize_one "COCO-20i 5-shot"  "62.5" "output/coco_5shot"  0 1 2 3
        fi
    fi

    if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "fss" ]; then
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then
            summarize_one "FSS-1000 1-shot"  "82.9" "output/fss_1shot"   0
        fi
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then
            summarize_one "FSS-1000 5-shot"  "89.8" "output/fss_5shot"   0
        fi
    fi

    if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "lvis" ]; then
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then
            summarize_one "LVIS-92i 1-shot"  "26.2" "output/lvis_1shot"  0 1 2 3 4 5 6 7 8 9
        fi
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then
            summarize_one "LVIS-92i 5-shot"  "41.8" "output/lvis_5shot"  0 1 2 3 4 5 6 7 8 9
        fi
    fi

    if [ "$BENCHMARK" = "all" ] || [ "$BENCHMARK" = "pascal" ]; then
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "1" ]; then
            summarize_one "PASCAL-5i 1-shot" "59.5" "output/pascal_1shot" 0 1 2 3
        fi
        if [ "$SHOT" = "all" ] || [ "$SHOT" = "5" ]; then
            summarize_one "PASCAL-5i 5-shot" "82.2" "output/pascal_5shot" 0 1 2 3
        fi
    fi

    echo ""
    echo "  Logs saved to output/"
    echo "============================================"
}

print_summary
