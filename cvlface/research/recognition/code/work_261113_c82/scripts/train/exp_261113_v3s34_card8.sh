#!/usr/bin/env bash
################################################################################
# 实验 B (work_261113): v3 域切换四阶段 SubCenter —— s1/s2 用 train_rec_v2,
# s3/s4 切到 train_rec_v3 (削减 glint 影响、只增强本地数据) —— 在 card8 (star, 7 卡)。
#
# 【实验目的】验证后半程换到低 glint 数据 (504,068 类 / 30.29M 图, 相比 v2 的
#   804,262 类 / 37.69M 图减少 30 万 glint 类) 能否在本地域上超越全程 v2 的
#   subcenter_261102 基线。s2 调度/轮数与基线完全一致 (本实验不动 LR), 唯一
#   变量 = s3/s4 的训练数据。
#
# 【关键设计: s3 必须重建分类器】v3 类数 (504,068x3 行) != v2 (804,262x3 行),
#   s2 的分类器 checkpoint 无法加载 (形状校验报错)。因此 s3 不传
#   pefts.classifier_ckpt_dir, K=3 分类器随机初始化重训 (与 s1 同法), backbone
#   仍从 s2 的 model.pt 续承 —— 分类器只训 5 epoch 在 s1 已验证可收敛。
#   s4 的分类器从 s3 加载 (v3 形状, 匹配)。
#
# 【前置条件】train_rec_v3 必须已传到 card8:/data1/dataset_0918/rec/train_rec_v3
#   (card8_2:/data1/dataset_260918/train_rec_v3 打包完成后, 跑
#    scripts/data/transfer_v3_to_card8.sh 于 card8_2)。预检会拦截缺数据的情况。
#
# 【机器】card8 (star 192.168.2.100, 7x RTX 4090, GPU7 故障禁用), miniconda3 环境
#   输出: /data2/zkj-data/train_output (本机 ~1.4T 可用)
#
# 阶段设计 (无早停, TRAIN_EARLY_STOP=0):
#   s1  分类器训练(v2), backbone 全冻结                step    lr=0.008, 5  epoch —— 同基线
#   s2  body.36~48+(v2) + 分类器 0.1x lr               cosine  lr=0.008, 15 epoch —— 同基线
#   s3  分类器重建(v3, 随机初始化), backbone 全冻结     step    lr=0.006, 5  epoch —— 换数据+新分类器
#   s4  全模型训练(v3) + 分类器 0.1x lr                cosine  lr=0.0004, 15 epoch —— 换数据
#
# 断点续传: 直接重跑本脚本即可 (幂等)。注意: 分类器 s1/s2 为 v2 形状 (804,262x3),
#   s3/s4 为 v3 形状 (504,068x3), 同一 campaign 内按阶段区分, 勿跨形状 resume。
# 用法:  bash scripts/train/exp_261113_v3s34_card8.sh   (放 tmux)
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
CAMPAIGN="${CAMPAIGN:-subcenter_261113_v3s34}"    # 战役前缀; 换超参开新战役时改它
NGPU=7                                            # card8 GPU7 故障禁用
MAX_RETRY=3
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261113
SAVE_ROOT=/data2/zkj-data/train_output
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
DATA_ROOT=/data1/dataset_0918/rec
V2_CFG=configs/dataset_261102_train.yaml          # s1/s2: train_rec_v2 (804,262 类)
V3_CFG=configs/dataset_v3_train.yaml              # s3/s4: train_rec_v3 (504,068 类)
EVAL_CFG=configs/val_261102.yaml
TEST_CFG=configs/test_261102.yaml

# ----------------------------- 环境 (card8/star) -----------------------------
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
MASTER_LOG="${LOGDIR}/four_stage_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${PRETRAINED}" ] || { log "错误: 预训练模型不存在 ${PRETRAINED}"; exit 1; }
[ -f "${WORKDIR}/dataset/${V2_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${V2_CFG}"; exit 1; }
[ -f "${WORKDIR}/dataset/${V3_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${V3_CFG}"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在 evaluations/${EVAL_CFG}"; exit 1; }
for f in train_rec_v2/train.rec train_rec_v2/train.idx; do
    [ -f "${DATA_ROOT}/${f}" ] || { log "错误: 数据缺失 ${DATA_ROOT}/${f}"; exit 1; }
done
# v3 前置检查: 未传完直接拦截 (传输脚本 scripts/data/transfer_v3_to_card8.sh)
for f in train_rec_v3/train.rec train_rec_v3/train.idx; do
    [ -f "${DATA_ROOT}/${f}" ] || { log "错误: v3 数据缺失 ${DATA_ROOT}/${f} —— 先在 card8_2 跑 scripts/data/transfer_v3_to_card8.sh (等待打包完成后自动传输)"; exit 1; }
done
# v3 半成品拦截: 传输中断会留 .train.rec.* 临时文件
if ls "${DATA_ROOT}"/train_rec_v3/.train.rec.* >/dev/null 2>&1 || ls "${DATA_ROOT}"/train_rec_v3/.train.idx.* >/dev/null 2>&1; then
    log "错误: ${DATA_ROOT}/train_rec_v3 下存在 .train.* 临时文件 (打包/传输未完成), 拒绝启动"
    exit 1
fi
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 40 epoch x ~5.7G ≈ 230G (v3 段每 epoch 略小)
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 240 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 240G, 中途可能写满"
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

# ----------------------- 公共参数 (四阶段一致; dataset 逐阶段传) -----------------------
COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.external_eval=True
    trainers.external_eval_backend=trt
    trainers.external_eval_precision=fp16
    trainers.external_eval_fabric_bin=/root/miniconda3/envs/cvlface/bin/fabric
    models=iresnet/configs/v1_ir101.yaml
    dataset.model_save_dir="${SAVE_ROOT}"
    "evaluations=${EVAL_CFG}"
    trainers.skip_final_eval=True
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
)

log "==== 实验 B: v3 域切换四阶段 SubCenter | campaign=${CAMPAIGN} | card8 ${NGPU} 卡 |"
log "==== s1/s2 = train_rec_v2 (804,262 类) | s3/s4 = train_rec_v3 (504,068 类, s3 随机重建分类器) | 调度同基线 | 无早停 ===="

################################################################################
# s1: 分类器训练 (v2, K=3 随机初始化, backbone 全冻结, step, 5 epoch) —— 同基线
################################################################################
run_stage s1 "${CAMPAIGN}_s1_cls" 5 \
    trainers.batch_size=512 \
    "dataset=${V2_CFG}" \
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
# s2: body.36~48+output_layer 训练 (v2) + 分类器 0.1x lr (cosine, 15 epoch) —— 同基线
################################################################################
run_stage s2 "${CAMPAIGN}_s2_body36" 15 \
    trainers.batch_size=512 \
    "dataset=${V2_CFG}" \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S2_DIR="${LAST_STAGE_DIR}"

################################################################################
# s3: 分类器重建 (v3, 随机初始化, backbone 全冻结, step, 5 epoch)
#     【本实验核心改动】dataset 切 v3; 分类器类数 504,068x3 != s2 的 804,262x3,
#     不传 pefts.classifier_ckpt_dir -> K=3 随机初始化 (同 s1), backbone 续承 s2。
################################################################################
run_stage s3 "${CAMPAIGN}_s3_cls_v3" 5 \
    trainers.batch_size=512 \
    "dataset=${V3_CFG}" \
    "${COMMON[@]}" \
    models.start_from="${S2_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    optims=configs/step_sgd.yaml \
    optims.lr=0.006 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
S3_DIR="${LAST_STAGE_DIR}"

################################################################################
# s4: 全模型微调 (v3) + 分类器 0.1x lr (cosine, 15 epoch)
#     分类器从 s3 加载 (v3 形状匹配); bs 128 沿用 OOM 教训。
################################################################################
run_stage s4 "${CAMPAIGN}_s4_full" 15 \
    trainers.batch_size=128 \
    "dataset=${V3_CFG}" \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    data_augs=configs/gridsample_v2_numpy.yaml \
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

log "==== 实验 B 四阶段全部完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估:"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name $(basename "${TEST_CFG}" .yaml) \\"
log "      --ckpt_dir ${S4_DIR} --project_name work_261113_test --name ${CAMPAIGN}_final --timeout_minutes 90"
