#!/bin/bash
# 降维调研 · Phase 1b (Phase 1 崩在 json.dump 的续跑版, 2026-11-17):
#   base512 特征已全部落盘 (feats/*.npz), 指标从特征复算 (eval_transform none),
#   其余步骤 (训练集抽样/PCA/投影/4 变换) 与原 Phase 1 相同。
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }

STUB=${CODE}/dim_research/ckpts/base512

log "1b.1 base512 指标复算 (feats 已在, transform=none)"
${PY} dim_research/eval_transform.py --transform none --tag base512 --num_gpu 8 || exit 1

log "1b.2 训练集抽样 30 万特征"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/extract_train_sample.py --ckpt_dir "${STUB}" --n 300000 || exit 1

log "1b.3 PCA 384/256 拟合"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode pca --dims 384,256 || exit 1

log "1b.4 proj 384 训练"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 384 --epochs 8 || exit 1
log "1b.5 proj 256 训练"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 256 --epochs 8 || exit 1

for t in pca384 pca256 proj384 proj256; do
    log "1b.6 eval ${t}"
    ${PY} dim_research/eval_transform.py --transform "${t}" --tag "${t}" --num_gpu 8 || exit 1
done

log "==== Phase 1b 完成 ===="
ls -la dim_research/results/
