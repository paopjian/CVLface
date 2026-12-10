#!/usr/bin/env bash
################################################################################
# funface_fibo 分支: 只跑 s3 + s4, 其中 s4 不做全模型训练, 而是再走一遍 s2 的模式 (= 第二次 s2)
#
# 【与 four_stage.sh 的关系 (2026-12-08, 用户要求)】
#   用户在 funface_261207_fibo 战役的 s2 跑完后手动停了原链条, 想看"两次 s2 能否有性能提升"。
#   本脚本 = four_stage.sh (METHOD=funface_fibo) 的 s3 原样 + s4 换成 s2 的训练模式:
#     s3  分类器再训练 (backbone 全冻结, step, lr=0.006, 5 epoch) —— 覆盖参数与 four_stage.sh 逐字相同,
#         起点是已完成的 s2 (本脚本不跑 s1/s2, s2 没跑完直接报错退出)
#     s4  第二次 s2: models.freeze=True + pefts=part_freeze (target_modules=body.36),
#         即冻结 body.36 之前的层、只训 body.36~48 + output_layer, 分类器 0.1x lr 同步微调;
#         批大小/学习率/调度/轮数/权重衰减全部取 s2 的值 (bs 512, lr 0.008, 预热 2 轮 + 余弦, 15 epoch),
#         起点换成 s3 的最后一个 epoch (骨干 = s2 训完的骨干, 分类器 = s3 重训好的分类器)。
#   与正式 s4 (全模型 models.freeze=False + pefts=full, lr 0.0004, bs 128) 相比只改了这一处;
#   输出用独立前缀 <战役>_s4_body36, 所以同一个 s3 之后仍可以用 four_stage.sh 跑正式 s4 (<战役>_s4_full) 做对照。
#   环境/预检/断点续训/看门狗 (latest_complete / run_stage) 与 four_stage.sh 逐行相同。
#
# 【可调 (环境变量)】
#   S4_AUG=blur|noblur   s4 的增强。默认 blur = 与刚跑完的 s2 同一档 (configs/lm5_blur_gridsample_v2_numpy.yaml);
#                        noblur = configs/gridsample_v2_numpy.yaml (不做五点模糊, 即 261204_noblur 战役用的那档)。
#                        s3 固定用 gridsample_v2_numpy (原配方如此)。
#   S4_LR / S4_BS        s4 的学习率 / 每卡批大小, 默认 0.008 / 512 (= s2)
#   S4_EPOCH             s4 轮数, 默认 15
#   注意: 上面几项改了输出前缀也不变 —— 从断点续训时沿用的是旧目录里当时的设置; 改参重跑请先删旧的 _s4_body36_ 目录。
#
# 启动 (card8_2, tmux): bash /root/zhaokj/gpu_speed/launch_fibo_body36_card8_2.sh
#   (DRY_RUN=1 只做检查; 训练 rc=0 后自动接 s4 全部 15 个 epoch 的 test 评估)
# 日志: 总日志 ${SAVE_ROOT}/shell_logs/s3_s4_body36_<战役>_<时间>.log, 各阶段 s3_<时间>.log / s4_<时间>.log
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
METHOD=funface_fibo                       # 本脚本只跑这个分支 (分类器 strat_fibo04 = 34t+glint 0.4 / fibo 0.04, FunFace 损失)
CAMPAIGN="${CAMPAIGN:-funface_261207_fibo}"  # 战役前缀; s1/s2/s3 目录都按它找, 必须与已跑完的 s2 同一个战役
NGPU="${NGPU:-8}"                          # GPU 数 (分类器 partial_fc 按 rank 分片, 中途不可改; 本机 card8_2 全 8 卡)
MAX_RETRY=3                                # 阶段内连续无进展的最大重试次数
WORKDIR="${WORKDIR:-/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface_fibo}"
# checkpoint 输出根 (本机 /data2 常年 90% 满, 挪 /data1; 261102 ohem 战役同路径)
SAVE_ROOT="${SAVE_ROOT:-/data1/dataset_260918/train_output}"
# 数据根: train_v8 全套 rec (训练 train_rec_v4 + fibo v2 测试/评估 + 主三源 val/test)
DATA_ROOT=/data1/dataset_260918
# 数据集/评估配置 (数据集构建 v4 默认, card8_2 变体; 换数据集时改这三个)
DATASET_CFG="${DATASET_CFG:-configs/dataset_v4_train_c82.yaml}"
EVAL_CFG="${EVAL_CFG:-configs/val_v4_c82.yaml}"
TEST_CFG="${TEST_CFG:-configs/test_v4_c82.yaml}"

# s4 (第二次 s2) 的三个可调项, 默认值都等于 s2
S4_AUG="${S4_AUG:-blur}"
case "${S4_AUG}" in
    blur)   S4_AUG_CFG=configs/lm5_blur_gridsample_v2_numpy.yaml ;;
    noblur) S4_AUG_CFG=configs/gridsample_v2_numpy.yaml ;;
    *) echo "错误: 未知 S4_AUG='${S4_AUG}' (可选 blur|noblur)"; exit 1 ;;
esac
S4_LR="${S4_LR:-0.008}"
S4_BS="${S4_BS:-512}"
S4_EPOCH="${S4_EPOCH:-15}"
S4_PREFIX="${CAMPAIGN}_s4_body36"         # 与正式 s4 的 <战役>_s4_full 区分开

# ----------------------------- 环境 (card8_2/qingsi 192.168.2.103) -----------------------------
# 注: 本机 cvlface 环境在 anaconda3 下; /root/miniconda3/envs/cvlface 是 card8
# (star) 的路径, 不可混用。
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/root/anaconda3/envs/cvlface
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
# 无早停 (train_opt.py 2026-11-03 补丁: TRAIN_EARLY_STOP=0 -> patience 置 1e9)
export TRAIN_EARLY_STOP=0
# wandb 走本地代理 (非交互 shell 不加载 .bashrc, 必须显式带, 否则 api.wandb.ai 403)
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8

# done 看门狗宽限期 (分钟): train_opt.py 打印 done 后超过此时长进程仍未退出,
# 视为 NCCL teardown 挂死, 杀进程树按正常结束处理
DONE_GRACE_MIN=10

LOGDIR="${SAVE_ROOT}/shell_logs"
mkdir -p "${SAVE_ROOT}" "${LOGDIR}"
cd "${WORKDIR}"

TS=$(date +%m%d_%H%M%S)
MASTER_LOG="${LOGDIR}/s3_s4_body36_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 ------------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${WORKDIR}/dataset/${DATASET_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${DATASET_CFG}"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在 evaluations/${EVAL_CFG}"; exit 1; }
[ -f "${WORKDIR}/data_augs/configs/gridsample_v2_numpy.yaml" ] || { log "错误: s3 的增强配置不存在 data_augs/configs/gridsample_v2_numpy.yaml"; exit 1; }
[ -f "${WORKDIR}/data_augs/${S4_AUG_CFG}" ] || { log "错误: s4 的增强配置不存在 data_augs/${S4_AUG_CFG}"; exit 1; }
[ -f "${WORKDIR}/pefts/configs/part_freeze.yaml" ] || { log "错误: peft 配置不存在 pefts/configs/part_freeze.yaml"; exit 1; }
[ -f "${WORKDIR}/classifiers/configs/partial_fc_subcenter_k3_strat_fibo04.yaml" ] || { log "错误: 分类器配置不存在 classifiers/configs/partial_fc_subcenter_k3_strat_fibo04.yaml"; exit 1; }
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 每 epoch ~10G (K=3 x 1,490,256 类分片, 一个分类器存档), s3 5 轮 + s4 15 轮
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 240 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 240G (20 epoch x ~10G), 中途可能写满"
fi
# epoch 末验证集 (val_261102.yaml) + fibo 新增集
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
# 用法: run_stage <名> <prefix> <num_epoch> [hydra 覆盖参数...]
# 本战役无早停: 训练退出而未达 epoch 上限一律按异常处理 (重试/终止)。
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
        # destroy_process_group 跨 rank 挂死 (2026-10-28 ohem s2 epoch17 实测)。
        # done 出现后 DONE_GRACE_MIN 分钟仍未退出则杀树按正常结束处理 ——
        # checkpoint 在 done 前已全部落盘。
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

# ----------------------- 公共参数 (与 four_stage.sh 的 funface_fibo 分支相同) -----------------------
# epoch 末评估走外挂 TRT 单进程链路 (eval_all_trt_single: nvjpeg 解码 + TRT fp16
# + v7 匹配, 无 NCCL/fabric), 比进程内评估快数倍; 结果 JSON 回读后走同一套
# summary/best 逻辑, 指标键名一致 (如 work_261102_34t/tpir_at_far_1e-10)。
# 注意: TRT fp16 与进程内 torch bf16 评估存在可预期的小口径差, 跨阶段对比时以此解释。
# external_eval_fabric_bin 显式覆盖为本机 (miniconda3): default.yaml 里现存的是
# card8_2 (qingsi) 的路径。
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
    classifiers=configs/partial_fc_subcenter_k3_strat_fibo04.yaml
    losses=configs/funface.yaml
)
BS123=512

log "==== s3 + s4 (s4 = 第二次 s2: 冻结 body.36 之前) 训练启动 | method=${METHOD} | campaign=${CAMPAIGN} | dataset=${DATASET_CFG} | 无早停 | ${NGPU} 卡 | 输出根: ${SAVE_ROOT} ===="
log "s4 设置: 前缀=${S4_PREFIX} | 增强=${S4_AUG} (${S4_AUG_CFG}) | lr=${S4_LR} | 每卡 bs=${S4_BS} | ${S4_EPOCH} epoch | 骨干冻结到 body.36 之前, 分类器 0.1x lr"

# s2 必须已经跑完 (s3 的起点); 本脚本不跑 s1/s2
out=$(latest_complete "${CAMPAIGN}_s2_body36"); S2_EPOCH=${out%% *}; S2_DIR=${out#* }
if [ "${S2_EPOCH}" -lt 14 ] || [ ! -f "${S2_DIR}/model.pt" ]; then
    log "错误: s2 (${CAMPAIGN}_s2_body36) 没有跑完 (最大完整 epoch = ${S2_EPOCH}, 应为 14), 本脚本只跑 s3/s4; 请先用 four_stage_funface_fibo.sh 把 s1/s2 跑完"
    exit 1
fi
log "s2 起点: epoch:${S2_EPOCH} ${S2_DIR}"
if ls -d "${SAVE_ROOT}"/${S4_PREFIX}_* >/dev/null 2>&1; then
    log "警告: ${S4_PREFIX} 已有输出目录, s4 将从其中最大完整 epoch 断点续训 (沿用旧目录当时的设置; 改过 S4_AUG/S4_LR/S4_BS 请先删旧目录)"
fi

################################################################################
# s3: 分类器再训练 (backbone 全冻结, step 调度, 5 epoch), 承接 s2 后的 backbone
#     覆盖参数与 four_stage.sh 的 s3 逐字相同
################################################################################
run_stage s3 "${CAMPAIGN}_s3_cls" 5 \
    trainers.batch_size=${BS123} \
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
# s4: 第二次 s2 —— 训练模式与超参同 s2 (见文件头), 起点换成 s3 的最后一个 epoch
#     冻结段 BN 维持 eval, 解冻段 BN 随 train 更新 (train_opt.py 内建, 同 s2)
#     (正式 s4 = 全模型 models.freeze=False + pefts=configs/full.yaml, lr 0.0004, bs 128, 在 four_stage.sh 里)
################################################################################
run_stage s4 "${S4_PREFIX}" "${S4_EPOCH}" \
    trainers.batch_size=${S4_BS} \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=True \
    data_augs="${S4_AUG_CFG}" \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=${S4_LR} optims.num_epoch=${S4_EPOCH} optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S4_DIR="${LAST_STAGE_DIR}"

log "==== s3 + s4 (s4 = 第二次 s2) 训练全部完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "全部 epoch 的 test 评估 (启动器在 rc=0 后自动执行; 手动):"
log "  IGNORE_NO_AUTO_EVAL=1 S4=$(dirname "${S4_DIR}") NAME=${CAMPAIGN}_body36_final SESSION=test_261207_fibo_body36 bash /root/zhaokj/gpu_speed/launch_test_eval.sh 120 all"
