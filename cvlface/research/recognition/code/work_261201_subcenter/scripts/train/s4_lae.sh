#!/usr/bin/env bash
################################################################################
# s4 + LAE (2026-12-01, card8): 从 261201 战役的 s3 成品出发, 重跑一遍 s4 (15 epoch),
# 阶段参数与 four_stage.sh 的 s4 (METHOD=subcenter) 逐项相同, 唯一区别是骨干并联了
# Local Anchor Embedding 分支 (models/iresnet/configs/v1_ir101_lae.yaml, models/iresnet/lae.py).
#
# 论文: Ud Din et al., Local Anchor Embedding for Robust Face Recognition via Progressive
#       Global-Local Fusion, ICPR 2026. 未开源, 本实现是自写的 (与论文的差别见 lae.py 文件头).
# 混合比例 lambda: 第 0 轮 0.10, 线性升到第 11 轮的 0.50, 之后固定 (15 轮里前 12 轮升、后 3 轮固定).
# 熵正则系数 gamma: 与 lambda 同步, 从 0 线性升到 0.01.
#
# 对照: 原战役的 s4 (subcenter_261201_s4_full_*) 与本 run 同一 s3 起点、同配方、不带 LAE,
#       每轮 val 指标 (val_v4.yaml) 可逐轮直接对比.
# 断点续训 / 无进展重试 / done 看门狗: 与 four_stage.sh 相同 (直接重跑本脚本即可, 幂等).
#
# 用法:  bash scripts/train/s4_lae.sh          (放 tmux 里)
# 可覆盖: CAMPAIGN (默认 lae_261201) / NGPU (默认 7) / S3_DIR (默认取 subcenter_261201_s3_cls 最新完整轮)
# 日志:  ${SAVE_ROOT}/shell_logs/s4_lae_<CAMPAIGN>_<时间>.log (总) 与 s4_<时间>.log (训练进程)
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
CAMPAIGN="${CAMPAIGN:-lae_261201}"        # 战役前缀: checkpoint 目录 = <CAMPAIGN>_s4_<月-日>_N
NGPU="${NGPU:-7}"
MAX_RETRY=3
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter
SAVE_ROOT="${SAVE_ROOT:-/data2/zkj-data/train_output}"
DATASET_CFG="${DATASET_CFG:-configs/dataset_v4_train.yaml}"
EVAL_CFG="${EVAL_CFG:-configs/val_v4.yaml}"
MODEL_CFG="${MODEL_CFG:-iresnet/configs/v1_ir101_lae.yaml}"
S3_PREFIX="${S3_PREFIX:-subcenter_261201_s3_cls}"
S3_DIR="${S3_DIR:-}"

# ----------------------------- 环境 (card8/star, 与 four_stage.sh 相同) -----------------------------
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export CUDA_HOME=/root/miniconda3/envs/cvlface
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/miniconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}   # scipy libstdc++ 冲突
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
MASTER_LOG="${LOGDIR}/s4_lae_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${WORKDIR}/models/${MODEL_CFG}" ] || { log "错误: 模型配置不存在 models/${MODEL_CFG}"; exit 1; }
[ -f "${WORKDIR}/dataset/${DATASET_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${DATASET_CFG}"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在 evaluations/${EVAL_CFG}"; exit 1; }
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
# v4 实测每 epoch 约 9.4G
if [ "${AVAIL_GB}" -lt 200 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 200G (15 epoch x ~9.4G), 中途可能写满"
fi

# ----------------------- 断点检测 (与 four_stage.sh 相同) -----------------------
latest_complete() {
    local best=-1 bdir="" root ed n
    for root in "${SAVE_ROOT}"/${1}_*/checkpoints_every_epoch; do
        [ -d "${root}" ] || continue
        for ed in "${root}"/epoch:*; do
            [ -f "${ed}/pipeline.pt" ] || continue                       # rank0 最后写, 完整性标记
            [ -f "${ed}/model.pt" ] || continue
            [ -f "${ed}/classifier_rank$((NGPU-1)).pt" ] || continue
            n="${ed##*:}"
            if (( n > best )); then best="${n}"; bdir="${ed}"; fi
        done
    done
    echo "${best} ${bdir}"
}

# s3 起点: 默认取原战役 s3 的最新完整轮 (four_stage.sh 的衔接方式相同)
if [ -z "${S3_DIR}" ]; then
    out=$(latest_complete "${S3_PREFIX}"); n=${out%% *}; S3_DIR=${out#* }
    if [ "${n}" -lt 0 ]; then log "错误: 找不到 ${S3_PREFIX} 的完整 checkpoint"; exit 1; fi
fi
[ -f "${S3_DIR}/model.pt" ] || { log "错误: s3 起点 ${S3_DIR}/model.pt 不存在"; exit 1; }
[ -f "${S3_DIR}/classifier_rank$((NGPU-1)).pt" ] || { log "错误: ${S3_DIR} 里没有 classifier_rank$((NGPU-1)).pt (NGPU=${NGPU} 与 s3 时的卡数不一致?)"; exit 1; }
log "s3 起点 (第 $(basename "${S3_DIR}") 轮): ${S3_DIR}"

# ----------------------- 阶段执行器 (与 four_stage.sh 相同) -----------------------
LAST_STAGE_DIR=""
run_stage() {
    local name=$1 prefix=$2 num_epoch=$3; shift 3
    local out epoch dir rc try=0 prev_epoch
    while :; do
        out=$(latest_complete "${prefix}")
        epoch=${out%% *}; dir=${out#* }
        if (( epoch >= num_epoch - 1 )); then
            log "[${name}] 已完成 (epoch:${epoch}), ckpt: ${dir}"
            LAST_STAGE_DIR="${dir}"
            return 0
        fi
        local resume=()
        if (( epoch >= 0 )); then
            resume=("trainers.resume=${dir}")
            log "[${name}] 从 epoch:${epoch} 断点续训: ${dir}"
        else
            log "[${name}] 全新开始 (目标 epoch:$((num_epoch-1)))"
        fi
        local fab_log="${LOGDIR}/${name}_${TS}.log"
        fabric run --devices=${NGPU} --precision="bf16-mixed" \
            train_opt.py \
            trainers.prefix="${prefix}" trainers.num_gpu=${NGPU} \
            "$@" "${resume[@]}" \
            2>&1 | tee -a "${fab_log}" &
        local pipe_pid=$! done_min=0
        rc=""
        while kill -0 "${pipe_pid}" 2>/dev/null; do
            sleep 60
            if tail -n 5 "${fab_log}" | grep -q "^done$"; then
                done_min=$((done_min + 1))
                if (( done_min >= DONE_GRACE_MIN )); then
                    log "[${name}] 已打印 done 但 ${DONE_GRACE_MIN} 分钟未退出 (NCCL teardown 挂起), 清理进程树按正常结束处理"
                    pkill -TERM -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                    sleep 20
                    pkill -KILL -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                    wait "${pipe_pid}" 2>/dev/null
                    rc=0
                    break
                fi
            else
                done_min=0
            fi
        done
        if [[ -z "${rc}" ]]; then
            wait "${pipe_pid}"; rc=$?
        fi
        if (( rc == 0 )); then
            out=$(latest_complete "${prefix}")
            epoch=${out%% *}; dir=${out#* }
            if (( epoch >= num_epoch - 1 )); then
                log "[${name}] 完成, ckpt: ${dir}"
                LAST_STAGE_DIR="${dir}"
                return 0
            fi
            log "[${name}] 正常退出但未达目标 epoch (最大 ${epoch} < ${num_epoch}, 本战役无早停, 判定为异常), 终止。"
            log "[${name}] 请查看 ${LOGDIR}/${name}_${TS}.log"
            exit 1
        fi
        out=$(latest_complete "${prefix}"); epoch=${out%% *}
        if [ "${epoch}" -gt "${prev_epoch:--1}" ]; then
            try=0
        else
            try=$((try + 1))
        fi
        prev_epoch="${epoch}"
        if (( try >= MAX_RETRY )); then
            log "[${name}] 连续 ${try} 次无进展 (退出码 ${rc}), 终止。日志: ${LOGDIR}/${name}_${TS}.log"
            exit "${rc}"
        fi
        log "[${name}] 异常退出 (码 ${rc}, 重试 ${try}/${MAX_RETRY}), 30s 后自动续训"
        sleep 30
    done
}

# ----------------------- 公共参数: four_stage.sh 的 subcenter 分支 -----------------------
# (不含 models= 一项, 它在下面单独给: 带 lae 段的配置)
COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.external_eval=True
    trainers.external_eval_backend=trt
    trainers.external_eval_precision=fp16
    trainers.external_eval_fabric_bin=/root/miniconda3/envs/cvlface/bin/fabric
    "dataset=${DATASET_CFG}"
    dataset.model_save_dir="${SAVE_ROOT}"
    "evaluations=${EVAL_CFG}"
    trainers.skip_final_eval=True
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
)

log "==== s4 + LAE 启动 | campaign=${CAMPAIGN} | 起点=s3 ${S3_DIR} | model=${MODEL_CFG} | 无早停 | ${NGPU} 卡 | 输出根: ${SAVE_ROOT} ===="

################################################################################
# s4: 全模型微调 + 分类器 0.1x lr (cosine, 15 epoch), 参数逐项同 four_stage.sh 的 s4
################################################################################
run_stage s4 "${CAMPAIGN}_s4" 15 \
    trainers.batch_size=128 \
    "${COMMON[@]}" \
    "models=${MODEL_CFG}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.0004 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S4_DIR="${LAST_STAGE_DIR}"

log "==== s4 + LAE 训练完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终 test 评估 (逐轮评 s4 全部 epoch; project_name / name 按原战役 test 评估的写法):"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name test_v4 \\"
log "      --ckpt_dir $(dirname "${S4_DIR}") --project_name <与原战役 test 评估同一个 project> --name ${CAMPAIGN}_final --timeout_minutes 90"
