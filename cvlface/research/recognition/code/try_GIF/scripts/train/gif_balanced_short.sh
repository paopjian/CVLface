#!/usr/bin/env bash
################################################################################
# GIF 配平后的短测 — 只跑一个阶段 3 轮 (try_GIF, 7 卡)
#
# 【定位】第一次正式训练 (campaign gif_261127) 评估崩盘后的对照: 两项损失失衡(猜码项对骨干的
#   推力是回归项的 40~137 倍), 这次把权重配平 (classifiers/configs/gif_balanced.yaml:
#   猜码权重 1/40, 回归权重 10), 去掉只训小头的 s1/s3, 从预训练骨干直接进"解冻后段"阶段:
#     body.36~48 + output_layer + 小头一起训, cosine lr 0.008 (1 轮 warmup), 3 轮, bs 512
#   轮数/学习率/批大小/增强/评估同 adaface_260911 基线的 s2, 结果与基线 s2 的前 3 轮可比。
#   每轮看 train/gif_target_cos (特征到靶点的余弦, 首跑 7 轮只到 0.09) 和
#   train/gif_g_feat_code_over_reg (两项推力之比, 首跑 40~137)。
#
# 断点续传: 重跑本脚本即可, 从该 prefix 最新完整 epoch 接着训 (优化器/调度器一并恢复)。
# 用法:  bash scripts/train/gif_balanced_short.sh        (nohup / tmux)
# 日志:  ${SAVE_ROOT}/shell_logs/gif_balanced_<时间>.log
################################################################################
set -uo pipefail

NGPU=7
EPOCHS=3
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/try_GIF
SAVE_ROOT=/data2/zkj-data/train_output
PREFIX=gifbal_261127_s2
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
GIF_TARGETS=/data2/zkj-data/try_gif/spread/targets_t2.npy
GIF_CODES=/data2/zkj-data/try_gif/codes/codes.npy
DONE=/data2/zkj-data/try_gif/logs/gif_balanced_short.done
DONE_GRACE_MIN=10

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export CUDA_HOME=/root/miniconda3/envs/cvlface
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/miniconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
export DECODE_BACKEND=turbojpeg
export TRAIN_EARLY_STOP=0
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8

LOGDIR="${SAVE_ROOT}/shell_logs"
mkdir -p "${SAVE_ROOT}" "${LOGDIR}" "$(dirname "${DONE}")"
rm -f "${DONE}"
cd "${WORKDIR}"
TS=$(date +%m%d_%H%M%S)
LOG="${LOGDIR}/gif_balanced_${TS}.log"
exec > >(tee -a "${LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
for f in "${PRETRAINED}" "${GIF_TARGETS}" "${GIF_CODES}" /data1/dataset_0918/rec/train_rec_v2/train.rec \
         /data1/dataset_0918/rec/train_rec_v2/train.idx /data1/dataset_0918/rec/train_rec_v2/train.tsv; do
    [ -f "${f}" ] || { log "错误: 文件不存在 ${f}"; exit 1; }
done
BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -${NGPU} | awk '$1>2000{n++} END{print n+0}')
if [ "${BUSY}" -gt 0 ]; then
    log "错误: 前 ${NGPU} 张卡里有 ${BUSY} 张已被占用 (>2GB), 不启动"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 1
fi
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
[ "${AVAIL_GB}" -ge 30 ] || log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G"

# 最新完整 epoch: "<epoch> <ckpt_dir>", 无则 "-1 "
latest_complete() {
    local best=-1 bdir="" root ed n
    for root in "${SAVE_ROOT}"/${1}_*/checkpoints_every_epoch; do
        [ -d "${root}" ] || continue
        for ed in "${root}"/epoch:*; do
            [ -f "${ed}/pipeline.pt" ] && [ -f "${ed}/model.pt" ] && [ -f "${ed}/classifier_rank$((NGPU-1)).pt" ] || continue
            n="${ed##*:}"
            if (( n > best )); then best="${n}"; bdir="${ed}"; fi
        done
    done
    echo "${best} ${bdir}"
}
out=$(latest_complete "${PREFIX}"); epoch=${out%% *}; dir=${out#* }
resume=()
if (( epoch >= 0 )); then
    if (( epoch >= EPOCHS - 1 )); then log "已完成 (epoch:${epoch}): ${dir}"; echo "EXIT=0" > "${DONE}"; exit 0; fi
    resume=("trainers.resume=${dir}"); log "从 epoch:${epoch} 续训: ${dir}"
else
    log "全新开始 (${EPOCHS} 轮)"
fi

log "==== GIF 配平短测 | prefix=${PREFIX} | 猜码权重 0.025 / 回归权重 10 | ${NGPU} 卡 | ${EPOCHS} 轮 | 起点=adaface_ir101_webface12m | 日志 ${LOG} ===="
fabric run --devices=${NGPU} --precision="bf16-mixed" train_opt.py \
    trainers.prefix="${PREFIX}" trainers.num_gpu=${NGPU} trainers.batch_size=512 \
    trainers.num_workers=8 trainers.precision=bf16-mixed \
    trainers.external_eval=True trainers.external_eval_backend=trt trainers.external_eval_precision=fp16 \
    trainers.external_eval_fabric_bin=/root/miniconda3/envs/cvlface/bin/fabric \
    trainers.skip_final_eval=True \
    models=iresnet/configs/v1_ir101.yaml models.start_from="${PRETRAINED}" models.freeze=True \
    dataset=configs/dataset_261102_train.yaml dataset.model_save_dir="${SAVE_ROOT}" \
    classifiers=configs/gif_balanced.yaml classifiers.targets="${GIF_TARGETS}" classifiers.codes="${GIF_CODES}" \
    classifiers.freeze=False \
    losses=configs/gif.yaml evaluations=configs/val_261102.yaml \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=${EPOCHS} optims.warmup_epoch=1 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine optims.classifier_lr_scale=0.1 \
    "${resume[@]}" &
FAB_PID=$!
log "fabric 启动器 pid=${FAB_PID}"
# done 看门狗: 打印 done 后仅剩 NCCL 退出清理, 偶发挂死; 超过宽限期按 PID 清理 (检查点在 done 前已落盘)
done_min=0
while kill -0 "${FAB_PID}" 2>/dev/null; do
    sleep 60
    if tail -n 5 "${LOG}" | grep -q "^done$"; then
        done_min=$((done_min + 1))
        if (( done_min >= DONE_GRACE_MIN )); then
            log "已打印 done 但 ${DONE_GRACE_MIN} 分钟未退出 (NCCL teardown 挂起), 按正常结束清理"
            for p in $(pgrep -f "fabric run .*train_opt[.]py trainers[.]prefix=${PREFIX}") \
                     $(pgrep -f "train_opt[.]py trainers[.]prefix=${PREFIX}"); do kill -TERM "${p}" 2>/dev/null; done
            sleep 20
            for p in $(pgrep -f "train_opt[.]py trainers[.]prefix=${PREFIX}"); do kill -KILL "${p}" 2>/dev/null; done
            wait "${FAB_PID}" 2>/dev/null
            break
        fi
    else
        done_min=0
    fi
done
wait "${FAB_PID}" 2>/dev/null
rc=$?
out=$(latest_complete "${PREFIX}"); epoch=${out%% *}; dir=${out#* }
log "训练进程退出 (码 ${rc}); 最新完整 epoch:${epoch} ${dir}"
if (( epoch >= EPOCHS - 1 )); then log "短测完成"; echo "EXIT=0" > "${DONE}"; else echo "EXIT=${rc}" > "${DONE}"; fi
