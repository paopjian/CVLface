#!/bin/bash
# Phase 1c: 1b 崩在抽样步 (IndexedDataset 包装缺失) 的续跑, base512 已完整跳过
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }
STUB=${CODE}/dim_research/ckpts/base512

log "1c.0 base512 指标重算 (归一化修复后)"
${PY} dim_research/eval_transform.py --transform none --tag base512 --num_gpu 8 || exit 1

log "1c.1 训练集抽样 30 万特征"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/extract_train_sample.py --ckpt_dir "${STUB}" --n 300000 || exit 1
log "1c.2 PCA 384/256"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode pca --dims 384,256 || exit 1
log "1c.3 proj 384"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 384 --epochs 8 || exit 1
log "1c.4 proj 256"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 256 --epochs 8 || exit 1
for t in pca384 pca256 proj384 proj256; do
    log "1c.5 eval ${t}"
    ${PY} dim_research/eval_transform.py --transform "${t}" --tag "${t}" --num_gpu 8 || exit 1
done
log "==== Phase 1c 完成 ===="
ls -la dim_research/results/
