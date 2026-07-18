#!/bin/bash
# ============================================================
# Download model checkpoints for SegmentGDA
# ============================================================
#
# Required checkpoints:
# 1. DINOv2 ViT-L/14 pretrained weights
# 2. SAM ViT-H checkpoint
# 3. (Optional) SAM2.1 Hiera-L checkpoint
#
# Total download size: ~3.5 GB
# ============================================================

set -e

CHECKPOINT_DIR="$(cd "$(dirname "$0")" && cd ../.. && pwd)/checkpoints"
mkdir -p "$CHECKPOINT_DIR"

echo "============================================"
echo " SegmentGDA Checkpoint Download"
echo " Target: $CHECKPOINT_DIR"
echo "============================================"

# --- DINOv2 ViT-L/14 ---
echo ""
echo "[1/2] Downloading DINOv2 ViT-L/14 pretrained weights..."
DINOV2_URL="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
DINOV2_FILE="$CHECKPOINT_DIR/dinov2_vitl14_pretrain.pth"

if [ -f "$DINOV2_FILE" ]; then
    echo "  ✓ Already exists: $DINOV2_FILE"
else
    wget -O "$DINOV2_FILE" "$DINOV2_URL"
    echo "  ✓ Downloaded: $DINOV2_FILE"
fi

# --- SAM ViT-H ---
echo ""
echo "[2/2] Downloading SAM ViT-H checkpoint..."
SAM_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_FILE="$CHECKPOINT_DIR/sam_vit_h_4b8939.pth"

if [ -f "$SAM_FILE" ]; then
    echo "  ✓ Already exists: $SAM_FILE"
else
    wget -O "$SAM_FILE" "$SAM_URL"
    echo "  ✓ Downloaded: $SAM_FILE"
fi

echo ""
echo "============================================"
echo " All checkpoints downloaded successfully!"
echo " Location: $CHECKPOINT_DIR"
echo "============================================"
echo ""
echo "Optional: SAM2.1 Hiera-L for DINOv3+SAM2 experiments"
echo "  See: https://github.com/facebookresearch/sam2"
echo ""
