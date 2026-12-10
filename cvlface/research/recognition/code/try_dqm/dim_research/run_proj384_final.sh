#!/bin/bash
# 末位 epoch(e14) proj384: 两战役全量拟合 (双卡并行) -> e14 12 基准评估 -> wandb
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
FE=/data2/zkj-data/dim_research
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }

# ---- 1) proj384 全量训练: 8 卡 DataParallel, 两战役顺序 (bs8192=每卡1024, 上限12ep, 收敛提前停) ----
for CAMPAIGN in long noglint; do
    if [ -f "${CODE}/dim_research/transforms_${CAMPAIGN}/proj384.npz" ]; then
        log "[${CAMPAIGN}] proj384 已存在, 跳过训练"; continue
    fi
    log "[${CAMPAIGN}] proj384 全量训练 (8 卡)"
    ${PY} dim_research/fit_fullset.py \
        --feats ${FE}/fulltrain_${CAMPAIGN}.npz \
        --out ${CODE}/dim_research/transforms_${CAMPAIGN} \
        --dims 384 --skip_pca --proj_epochs 12 --bs 8192 --lr 0.1 \
        2>&1 | tee ${CODE}/dim_research/transforms_${CAMPAIGN}_proj384_final.log | grep -E '^\[proj' || { log "训练失败"; tail -15 ${CODE}/dim_research/transforms_${CAMPAIGN}_proj384_final.log; exit 1; }
done
tail -3 ${CODE}/dim_research/transforms_long_proj384_final.log ${CODE}/dim_research/transforms_noglint_proj384_final.log

# ---- 2) e14 评估: 仅 proj384, 12 基准 (none/pca 已有) ----
for CAMPAIGN in long noglint; do
    S4=/data2/zkj-data/train_output/subcenter_261113_${CAMPAIGN}_s4_full_11-14_0/checkpoints_every_epoch
    log "[${CAMPAIGN}] e14 proj384 评估 (12 基准)"
    ${PY} dim_research/sweep_campaign.py --campaign "${CAMPAIGN}" --s4_dir "${S4}" \
        --transforms_dir "dim_research/transforms_${CAMPAIGN}" \
        --epochs 14,14 --tfs proj384 --ignore_done || exit 1
done

# ---- 3) wandb 上传 (step=epoch 对齐) ----
export https_proxy=http://127.0.0.1:7890 http_proxy=http://127.0.0.1:7890
${PY} dim_research/upload_wandb.py sweep
log "==== proj384 final 全部完成 ===="
