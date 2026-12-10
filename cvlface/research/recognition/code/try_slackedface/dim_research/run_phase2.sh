#!/bin/bash
# 降维调研 · Phase 2 (模型空间手段, card8_2 8卡, 需 Phase 1 完成后跑):
#   B1 head256 : 改最后一层 —— output_layer 25088->256 随机初始化 + K=3 分类器联训
#                (body 冻结, v2 全量 2 epoch, s1 配方缩短版)
#   B2 head384 : 同上 384 维
#   B3 partial256 : 部分重新练 —— head256 之后 body.36~48+output_layer+分类器微调 2 epoch
#                (s2 配方缩短版)
#   每臂训练完即跑 5 基准评估 (extract_and_eval, 无外部评估干扰)
# 结果: dim_research/results/{head256,head384,partial256}.json
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
SAVE=/data2/zkj-data/train_output
BASE=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/root/anaconda3/envs/cvlface
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
export DECODE_BACKEND=turbojpeg
log() { echo "[$(date '+%F %T')] $*"; }

latest_epoch_dir() {  # $1=prefix -> 最后一个完整 epoch 目录
    local best=-1 bdir="" root ed n
    for root in "${SAVE}"/${1}_*/checkpoints_every_epoch; do
        [ -d "${root}" ] || continue
        for ed in "${root}"/epoch:*; do
            [ -f "${ed}/pipeline.pt" ] || continue
            [ -f "${ed}/model.pt" ] || continue
            [ -f "${ed}/classifier_rank7.pt" ] || continue
            n="${ed##*:}"
            if (( n > best )); then best="${n}"; bdir="${ed}"; fi
        done
    done
    echo "${bdir}"
}

train_arm() {  # $1=prefix 其余为 hydra 覆盖
    local prefix=$1; shift
    # evaluations 必须显式覆盖: base.yaml 默认评估配置含 ${oc.env:DATA_ROOT} 插值,
    # 不传且环境无 DATA_ROOT 时 hydra 解析直接崩 (2026-11-17 phase2 首跑事故)
    fabric run --devices=8 --precision="bf16-mixed" train_opt.py \
        trainers.prefix="${prefix}" trainers.num_gpu=8 \
        trainers.batch_size=512 trainers.num_workers=8 \
        trainers.external_eval=False trainers.skip_final_eval=True trainers.using_wandb=False \
        evaluations=configs/val_261102_c82.yaml \
        "$@" || { log "训练失败: ${prefix}"; exit 1; }
}

eval_arm() {  # $1=ckpt_dir $2=tag
    log "评估 $2: $1"
    ${PY} dim_research/extract_and_eval.py --ckpt_dir "$1" --tag "$2" --num_gpu 8
}

# ---------------- B1: head256 (改最后一层) ----------------
log "B1 head256 训练 (2 epoch)"
train_arm dimres_head256 \
    models=iresnet/configs/v1_ir101_e256.yaml "models.start_from=${BASE}" models.freeze=True \
    dataset=configs/dataset_261102_train_c82.yaml dataset.model_save_dir="${SAVE}" \
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml losses=configs/adaface.yaml \
    data_augs=configs/basic_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=output_layer \
    optims=configs/step_sgd.yaml optims.lr=0.008 optims.num_epoch=2 "optims.lr_milestones=[1]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
H256=$(latest_epoch_dir dimres_head256)
log "B1 ckpt: ${H256}"
[ -n "${H256}" ] && eval_arm "${H256}" head256

# ---------------- B2: head384 ----------------
log "B2 head384 训练 (2 epoch)"
train_arm dimres_head384 \
    models=iresnet/configs/v1_ir101_e384.yaml "models.start_from=${BASE}" models.freeze=True \
    dataset=configs/dataset_261102_train_c82.yaml dataset.model_save_dir="${SAVE}" \
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml losses=configs/adaface.yaml \
    data_augs=configs/basic_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=output_layer \
    optims=configs/step_sgd.yaml optims.lr=0.008 optims.num_epoch=2 "optims.lr_milestones=[1]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
H384=$(latest_epoch_dir dimres_head384)
log "B2 ckpt: ${H384}"
[ -n "${H384}" ] && eval_arm "${H384}" head384

# ---------------- B3: partial256 (部分重新练, body.36+ 微调) ----------------
if [ -n "${H256}" ]; then
log "B3 partial256 训练 (2 epoch, 从 head256 续)"
train_arm dimres_partial256 \
    models=iresnet/configs/v1_ir101_e256.yaml "models.start_from=${H256}/model.pt" models.freeze=True \
    dataset=configs/dataset_261102_train_c82.yaml dataset.model_save_dir="${SAVE}" \
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml losses=configs/adaface.yaml \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    "pefts.classifier_ckpt_dir=${H256}" classifiers.freeze=False \
    optims=configs/step_sgd.yaml optims.lr=0.008 optims.num_epoch=2 "optims.lr_milestones=[1]" \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0 \
    optims.classifier_lr_scale=0.1
P256=$(latest_epoch_dir dimres_partial256)
log "B3 ckpt: ${P256}"
[ -n "${P256}" ] && eval_arm "${P256}" partial256
fi

log "==== Phase 2 完成 ===="
ls -la dim_research/results/
