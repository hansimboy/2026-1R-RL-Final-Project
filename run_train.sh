#!/bin/bash
set -e

export CUDA_VISIBLE_DEVICES=0

: "${TASK:=Gr_shadow_train}"
: "${NUM_ENVS:=512}"
: "${MAX_EPOCHS:=}"

# NUM_ENVS를 256으로 낮춤 (1024는 15GB RAM에서 OOM/스왑 발생)
CKPT_ARG=""
if [ -n "${CKPT:-}" ]; then
    CKPT_ARG="--checkpoint $CKPT"
fi

MAX_EPOCHS_ARG=""
if [ -n "${MAX_EPOCHS:-}" ]; then
    MAX_EPOCHS_ARG="--max_iterations $MAX_EPOCHS"
fi

python scripts/rl_games/train.py \
    --task "$TASK" \
    --num_envs "$NUM_ENVS" \
    --headless \
    --video \
    --video_length 660 \
    --video_interval 10000 \
    $CKPT_ARG \
    $MAX_EPOCHS_ARG
