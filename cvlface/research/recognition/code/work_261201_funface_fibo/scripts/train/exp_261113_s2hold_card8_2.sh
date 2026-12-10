#!/usr/bin/env bash
################################################################################
# 实验 A (work_261113): 长高原 LR 四阶段 SubCenter —— s2 加长到 25 epoch 且
# 高原保持学习率, s4 同样保持一段 —— 在 card8_2 (qingsi, 8 卡) 上跑 train_rec_v2。
#
# 【实验目的】subcenter_261102 基线 (s2/s4 纯 cosine) 的 lr 从第一个 epoch 起就
#   持续下降, 高 lr 段训练不充分。本实验把 s2 拉长到 25 epoch = 3 预热 + 10 高原
#   (lr 0.008 不降) + 12 余弦衰减; s4 同样 2 预热 + 5 高原 (lr 0.0004 不降) + 8
#   余弦衰减。调度器 = 本区新增 cosine_hold (optims/lr_scheduler.py), 其余配方与
#   subcenter_261102 基线完全一致 (A/B 可比: 唯一变量 = s2/s4 的调度与 s2 轮数)。
#
# 【机器】card8_2 (qingsi 192.168.2.103, 8x RTX 4090), 环境 /root/anaconda3/envs/cvlface
#   数据: /data1/dataset_260918/train_rec_v2 (本地, 804,262 类 / 37,690,328 图)
#   评估: /data1/dataset_260918 下 val_34t/val_enhance/val_glint/fibo_val_rec_v1/facerec_val
#   输出: /data2/zkj-data/train_output (本机 ~772G 可用, 50 epoch x ~5.7G ≈ 285G)
#
# 阶段设计 (无早停, TRAIN_EARLY_STOP=0):
#   s1  分类器训练, backbone 全冻结                  step        lr=0.008, 5  epoch
#   s2  body.36~48+output_layer + 分类器 0.1x lr     cosine_hold lr=0.008, 25 epoch
#       = 3 预热 + 10 高原 + 12 余弦  (基线为 cosine 15 epoch, 无高原)
#   s3  分类器训练, backbone 全冻结                  step        lr=0.006, 5  epoch
#   s4  全模型训练     + 分类器 0.1x lr              cosine_hold lr=0.0004, 15 epoch
#       = 2 预热 + 5 高原 + 8 余弦   (基线为 cosine 15 epoch, 无高原)
#
# 断点续传: 直接重跑本脚本即可 (幂等); 分类器全程 K=3 804,262x3 分片。
# 用法:  bash scripts/train/exp_261113_s2hold_card8_2.sh   (放 tmux)
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
CAMPAIGN="${CAMPAIGN:-subcenter_261113_s2hold}"   # 战役前缀; 换超参开新战役时改它
NGPU=8                                            # card8_2 全 8 卡
MAX_RETRY=3
WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
SAVE_ROOT=/data2/zkj-data/train_output
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
DATA_ROOT=/data1/dataset_260918
DATASET_CFG=configs/dataset_261102_train_c82.yaml
EVAL_CFG=configs/val_261102_c82.yaml
TEST_CFG=configs/test_261102_c82.yaml

# ----------------------------- 环境 (card8_2/qingsi) -----------------------------
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/root/anaconda3/envs/cvlface
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
export TRAIN_EARLY_STOP=0
# wandb 走本地代理 (非交互 shell 不加载 .bashrc, 必须显式带, 否则 api.wandb.ai 403)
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
MASTER_LOG="${LOGDIR}/four_stage_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${PRETRAINED}" ] || { log "错误: 预训练模型不存在 ${PRETRAINED}"; exit 1; }
[ -f "${WORKDIR}/dataset/${DATASET_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${DATASET_CFG}"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在 evaluations/${EVAL_CFG}"; exit 1; }
for f in train_rec_v2/train.rec train_rec_v2/train.idx; do
    [ -f "${DATA_ROOT}/${f}" ] || { log "错误: 数据缺失 ${DATA_ROOT}/${f}"; exit 1; }
done
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 本战役 50 epoch (5+25+5+15) x ~5.7G ≈ 285G
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 300 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 300G (50 epoch x ~5.7G), 中途可能写满"
fi
for d in val_34t val_enhance val_glint fibo_val_rec_v1 facerec_val/cplfw facerec_val/calfw \
         facerec_val/agedb_30 facerec_val/tinyface_aligned_pad_0.1; do
    [ -d "${DATA_ROOT}/${d}" ] || log "警告: 评估集目录缺失 ${DATA_ROOT}/${d}"
done

# ----------------------- 断点检测 -----------------------
# 用法: latest_complete <prefix>  ->  stdout: "<epoch> <ckpt_dir>"; 无则 "-1 "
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

LAST_STAGE_DIR=""
# ----------------------- 阶段执行器 -----------------------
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
        # 注意: train_opt.py 内部自建 DDPStrategy, CLI 不能再传 --strategy (会冲突报错)
        # done 看门狗: train_opt.py 打印 done 后仅剩 fabric/NCCL 退出清理, 偶发
        # destroy_process_group 跨 rank 挂死。done 出现后 DONE_GRACE_MIN 分钟仍未退出
        # 则杀树按正常结束处理 —— checkpoint 在 done 前已全部落盘。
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
        # 非零退出: 有 epoch 进展则重置重试计数, 无进展则累计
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

# ----------------------- 公共参数 (四阶段一致) -----------------------
# 除调度与轮数外与 subcenter_261102 基线逐字一致; external_eval_fabric_bin 为本机
# (anaconda3) 路径。epoch 末评估走外挂 TRT 链路, TRT fp16 与进程内 bf16 有小口径差。
COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.external_eval=True
    trainers.external_eval_backend=trt
    trainers.external_eval_precision=fp16
    trainers.external_eval_fabric_bin=/root/anaconda3/envs/cvlface/bin/fabric
    models=iresnet/configs/v1_ir101.yaml
    "dataset=${DATASET_CFG}"
    dataset.model_save_dir="${SAVE_ROOT}"
    "evaluations=${EVAL_CFG}"
    trainers.skip_final_eval=True
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
)

log "==== 实验 A: 长高原 LR 四阶段 SubCenter | campaign=${CAMPAIGN} | card8_2 ${NGPU} 卡 | v2=train_rec_v2 |"
log "==== s2: 25ep = 3 预热 + 10 高原 + 12 余弦 | s4: 15ep = 2 预热 + 5 高原 + 8 余弦 | 无早停 | 输出根: ${SAVE_ROOT} ===="

################################################################################
# s1: 分类器训练 (K=3 随机初始化, backbone 全冻结, step 调度, 5 epoch) —— 同基线
################################################################################
run_stage s1 "${CAMPAIGN}_s1_cls" 5 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    models.freeze=True \
    data_augs=configs/basic_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
S1_DIR="${LAST_STAGE_DIR}"

################################################################################
# s2: body.36~48+output_layer 训练 + 分类器 0.1x lr (25 epoch, cosine_hold)
#     【本实验核心改动】基线 cosine 15ep -> 25ep = 3 预热 + 10 高原(lr 0.008 不降)
#     + 12 余弦衰减。其余 (bs/lr/0.1x 分类器 lr/解冻范围) 与基线逐字一致。
################################################################################
run_stage s2 "${CAMPAIGN}_s2_body36" 25 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=25 optims.warmup_epoch=3 \
    optims.scheduler=cosine_hold optims.hold_epoch=10 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.max_grad_norm=5.0 \
    optims.classifier_lr_scale=0.1
S2_DIR="${LAST_STAGE_DIR}"

################################################################################
# s3: 分类器再训练 (backbone 全冻结, step 调度, 5 epoch) —— 同基线
################################################################################
run_stage s3 "${CAMPAIGN}_s3_cls" 5 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${S2_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    pefts.classifier_ckpt_dir="${S2_DIR}" \
    optims=configs/step_sgd.yaml \
    optims.lr=0.006 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
S3_DIR="${LAST_STAGE_DIR}"

################################################################################
# s4: 全模型微调 + 分类器 0.1x lr (15 epoch, cosine_hold)
#     【本实验改动】基线 cosine -> 2 预热 + 5 高原(lr 0.0004 不降) + 8 余弦。
#     bs 128 沿用 2026-09-24 OOM 教训; 若 OOM 叠加 sample_rate=0.2/expandable_segments。
################################################################################
run_stage s4 "${CAMPAIGN}_s4_full" 15 \
    trainers.batch_size=128 \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.0004 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.scheduler=cosine_hold optims.hold_epoch=5 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.max_grad_norm=5.0 \
    optims.classifier_lr_scale=0.1
S4_DIR="${LAST_STAGE_DIR}"

log "==== 实验 A 四阶段全部完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估 (card8_2 本地路径版配置):"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name $(basename "${TEST_CFG}" .yaml) \\"
log "      --ckpt_dir ${S4_DIR} --project_name work_261113_test --name ${CAMPAIGN}_final --timeout_minutes 90"
