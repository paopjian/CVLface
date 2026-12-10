#!/usr/bin/env bash
################################################################################
# DQM-Face 论文原版单阶段训练 (card8_2 适配) — 先于分阶段战役跑 (用户定序)
#
# 【配方 = arXiv 2609.02644 §4.1 逐字, 适配点全部标注】
#   25 epoch, SGD lr=0.1, epoch 10/18/22 各 ×0.1, momentum 0.9, wd 5e-4, s=64
#   m2 课程 epoch 粒度: ep 0-9 =0.05, 10-17 =0.10, 18-24 =0.15 (paper Eq.10)
#   单优化器 (分类器与 backbone 同 lr, classifier_lr_scale=1.0)
# 适配点 (与论文的差异, 均为环境/数据约束):
#   起点 adaface_ir101_webface12m (论文从零); 数据 train_rec_v2 804,262 类
#   (论文 MS1MV2 85,742 类); bs 128x8=1024 (论文 512; 全模型 backward 的 24G
#   OOM 约束, 2026-09-24 K=3 bs256 教训); bf16-mixed (论文 fp16);
#   无 warmup (论文亦无); l_a/u_a=20/27 + lambda_g=0 为预训练起点校准
#   (见 losses/dqmface.py 头注释)。
#
# 用法:  bash scripts/train/train_dqm25_card8_2.sh   (放 tmux; 断点重跑即续)
# 输出:  /data1/dataset_260918/train_output/dqm25_261124_s_full_*/...
################################################################################
set -uo pipefail

CAMPAIGN="${CAMPAIGN:-dqm25_261124}"
NGPU=8
MAX_RETRY=3
NUM_EPOCH=25
WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/try_dqm
SAVE_ROOT="${SAVE_ROOT:-/data1/dataset_260918/train_output}"
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
DATA_ROOT=/data1/dataset_260918
DATASET_CFG=configs/dataset_261102_train_c82.yaml
EVAL_CFG=configs/val_261102_c82.yaml

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/root/anaconda3/envs/cvlface
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
export DECODE_BACKEND=turbojpeg
export TRAIN_EARLY_STOP=0
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8

DONE_GRACE_MIN=10
LOGDIR="${SAVE_ROOT}/shell_logs"
mkdir -p "${SAVE_ROOT}" "${LOGDIR}"
cd "${WORKDIR}"

TS=$(date +%m%d_%H%M%S)
exec > >(tee -a "${LOGDIR}/dqm25_${CAMPAIGN}_${TS}.log") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH"; exit 1; }
[ -f "${PRETRAINED}" ] || { log "错误: 预训练模型不存在 ${PRETRAINED}"; exit 1; }
[ -f "${WORKDIR}/dataset/${DATASET_CFG}" ] || { log "错误: 数据集配置不存在"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在"; exit 1; }
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
for d in val_34t val_enhance val_glint fibo_val_rec_v1; do
    [ -d "${DATA_ROOT}/${d}" ] || log "警告: 评估集目录缺失 ${DATA_ROOT}/${d}"
done

# ----------------------- 断点检测 (同 four_stage) -----------------------
latest_complete() {
    local best=-1 bdir="" root ed n
    for root in "${SAVE_ROOT}"/${1}_*/checkpoints_every_epoch; do
        [ -d "${root}" ] || continue
        for ed in "${root}"/epoch:*; do
            [ -f "${ed}/pipeline.pt" ] || continue
            [ -f "${ed}/model.pt" ] || continue
            [ -f "${ed}/classifier_rank$((NGPU-1)).pt" ] || continue
            n="${ed##*:}"
            if (( n > best )); then best="${n}"; bdir="${ed}"; fi
        done
    done
    echo "${best} ${bdir}"
}

# ----------------------- 单阶段执行器 (25 epoch) -----------------------
prefix="${CAMPAIGN}_s_full"
name="dqm25"
try=0; prev_epoch=-1
while :; do
    out=$(latest_complete "${prefix}")
    epoch=${out%% *}; dir=${out#* }
    if (( epoch >= NUM_EPOCH - 1 )); then
        log "[${name}] 已完成 (epoch:${epoch}), ckpt: ${dir}"; break
    fi
    resume=()
    if (( epoch >= 0 )); then
        resume=("trainers.resume=${dir}")
        log "[${name}] 从 epoch:${epoch} 断点续训: ${dir}"
    else
        log "[${name}] 全新开始 (目标 epoch:$((NUM_EPOCH-1)))"
    fi

    fab_log="${LOGDIR}/${name}_${TS}.log"
    fabric run --devices=${NGPU} --precision="bf16-mixed" \
        train_opt.py \
        trainers.prefix="${prefix}" trainers.num_gpu=${NGPU} \
        trainers.batch_size=128 \
        trainers.num_workers=8 \
        trainers.precision=bf16-mixed \
        trainers.external_eval=True \
        trainers.external_eval_backend=trt \
        trainers.external_eval_precision=fp16 \
        trainers.external_eval_fabric_bin=/root/anaconda3/envs/cvlface/bin/fabric \
        models=iresnet/configs/v1_ir101.yaml \
        models.start_from="${PRETRAINED}" \
        models.freeze=False \
        "dataset=${DATASET_CFG}" \
        dataset.model_save_dir="${SAVE_ROOT}" \
        "evaluations=${EVAL_CFG}" \
        trainers.skip_final_eval=True \
        classifiers=configs/partial_fc_sample10.yaml \
        classifiers.sample_rate=0.40 \
        classifiers.freeze=False \
        losses=configs/dqmface.yaml \
        "losses.m2_values=[0.05,0.10,0.15]" \
        "losses.m2_bounds=[10,18]" \
        data_augs=configs/gridsample_v2_numpy.yaml \
        pefts=configs/full.yaml \
        optims=configs/step_sgd.yaml \
        optims.lr=0.1 optims.num_epoch=${NUM_EPOCH} \
        "optims.lr_milestones=[10,18,22]" \
        optims.lr_lambda=0.1 optims.warmup_epoch=0 \
        optims.momentum=0.9 optims.weight_decay=0.0005 \
        optims.classifier_lr_scale=1.0 \
        optims.max_grad_norm=5.0 \
        optims.scheduler=step \
        "${resume[@]}" \
        2>&1 | tee -a "${fab_log}" &
    pipe_pid=$! done_min=0
    rc=""
    while kill -0 "${pipe_pid}" 2>/dev/null; do
        sleep 60
        if tail -n 5 "${fab_log}" | grep -q "^done$"; then
            done_min=$((done_min + 1))
            if (( done_min >= DONE_GRACE_MIN )); then
                log "[${name}] done 但未退出 (NCCL 挂起), 清理按正常结束"
                pkill -TERM -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                sleep 20
                pkill -KILL -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                wait "${pipe_pid}" 2>/dev/null
                rc=0; break
            fi
        else
            done_min=0
        fi
    done
    if [[ -z "${rc}" ]]; then
        wait "${pipe_pid}"; rc=$?
    fi
    out=$(latest_complete "${prefix}"); epoch=${out%% *}
    if (( rc == 0 && epoch >= NUM_EPOCH - 1 )); then
        log "[${name}] 完成, ckpt: ${out#* }"; break
    fi
    if [ "${epoch}" -gt "${prev_epoch}" ]; then try=0; else try=$((try + 1)); fi
    prev_epoch="${epoch}"
    if (( try >= MAX_RETRY )); then
        log "[${name}] 连续 ${try} 次无进展 (退出码 ${rc}), 终止。日志: ${fab_log}"
        exit "${rc}"
    fi
    log "[${name}] 异常退出 (码 ${rc}, 重试 ${try}/${MAX_RETRY}), 30s 后续训"
    sleep 30
done

log "==== DQM 25ep 单阶段训练完成 | campaign=${CAMPAIGN} ===="
log "后续分阶段战役: METHOD=dqm CAMPAIGN=dqm_fs_2611xx bash scripts/train/four_stage.sh"
