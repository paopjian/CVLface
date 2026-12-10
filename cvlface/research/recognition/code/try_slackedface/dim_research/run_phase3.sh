#!/bin/bash
# Phase 3 (card8_2): noglint/long 两战役 s4 全 epoch × {pca384,pca256} 评估 (11-17 用户定: 只 PCA)
#   0) 确认 noglint s4 传输完成 (xfer_noglint)
#   1) 每 campaign: 用 s4 末位 epoch:14 提全量训练集特征 (37.7M, fp16)
#   2) 每 campaign: 拟合 PCA384/256 + 全量训练 proj384/256 (收敛判据: 连续2ep改善<0.2%提前停, 上限12ep)
#   3) 每 campaign: 15 个 s4 epoch 逐个: 提5基准特征 -> 5变换(none+pca+proj) 复算指标
# 结果: dim_research/results/<campaign>_s4_e<k>_<tf>.json
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
SAVE=/data2/zkj-data/train_output
FEATS_ROOT=/data2/zkj-data/dim_research
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }

LONG_S4=${SAVE}/subcenter_261113_long_s4_full_11-14_0/checkpoints_every_epoch
NOGLINT_S4=${SAVE}/subcenter_261113_noglint_s4_full_11-14_0/checkpoints_every_epoch

# ---- 0) 等待 noglint 传输 ----
log "等待 noglint s4 传输 (tmux xfer_noglint)..."
while pgrep -f 'transfer_noglint_s4.sh' >/dev/null 2>&1 && ! ls "${NOGLINT_S4}"/epoch:14/model.pt >/dev/null 2>&1; do
    sleep 120
done
for i in $(seq 0 14); do
    [ -f "${NOGLINT_S4}/epoch:${i}/model.pt" ] || { log "错误: noglint epoch:${i} 缺失"; exit 1; }
done
log "noglint s4 15 epoch 就绪"

for CAMPAIGN in long noglint; do
    case ${CAMPAIGN} in
        long)    S4=${LONG_S4};;
        noglint) S4=${NOGLINT_S4};;
    esac
    FEATS=${FEATS_ROOT}/fulltrain_${CAMPAIGN}.npz
    TDIR=${CODE}/dim_research/transforms_${CAMPAIGN}

    # ---- 1) 全量特征 (末位 epoch, 已存在则跳过) ----
    if [ ! -f "${FEATS}" ]; then
        log "[${CAMPAIGN}] 全量训练集特征提取 (epoch:14 模型)"
        ${PY} dim_research/extract_fulltrain.py --ckpt_dir "${S4}/epoch:14" --out "${FEATS}" || exit 1
    else
        log "[${CAMPAIGN}] 全量特征已存在, 跳过提取"
    fi

    # ---- 2) PCA 拟合 (2026-11-17 用户定: 只做 PCA, 不训练 proj) ----
    if [ ! -f "${TDIR}/pca256.npz" ] || [ ! -f "${TDIR}/pca384.npz" ]; then
        log "[${CAMPAIGN}] PCA 拟合"
        CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_fullset.py --feats "${FEATS}" --out "${TDIR}" \
            --dims 384,256 --skip_proj || exit 1
    else
        log "[${CAMPAIGN}] PCA 已拟合, 跳过"
    fi

    # ---- 3) 15 epoch 扫描 ----
    log "[${CAMPAIGN}] s4 epoch 0-14 扫描 (none+pca384+pca256 x 12 基准/epoch)"
    ${PY} dim_research/sweep_campaign.py --campaign "${CAMPAIGN}" --s4_dir "${S4}" \
        --transforms_dir "dim_research/transforms_${CAMPAIGN}" --epochs 0,14 \
        --tfs none,pca384,pca256 || exit 1
done


# ---- 4) Phase1 手段补 test 口径 (base512 特征提取+落盘, 4 变换复算) ----
log "[base512] test 全套+开源特征提取落盘"
${PY} dim_research/extract_and_eval.py --ckpt_dir ${CODE}/dim_research/ckpts/base512 \
    --tag base512_test --num_gpu 8 --save_feats || exit 1
for t in pca384 pca256; do
    log "[base512] eval ${t} (test 口径)"
    ${PY} dim_research/eval_transform.py --transform "${t}" --tag "${t}_test" --num_gpu 8 || exit 1
done

log "==== Phase 3 完成 ===="
ls dim_research/results/ | grep -c '_s4_e'
