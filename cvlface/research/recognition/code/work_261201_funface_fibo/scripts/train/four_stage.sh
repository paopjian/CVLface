#!/usr/bin/env bash
################################################################################
# 四阶段微调训练 — work_261113 统一入口 (adaface / subcenter / ohem / qgface)
#
# 【work_261201_funface = try_slackedface 的副本 (2026-11-28), card8_2 / funface 分支】
#   (try_slackedface = work_261113 + funface/slackedface 两个损失 + card8_2 本机适配)
#   默认配置换成数据集构建 v4: train_rec_v4 (train_v8, 1,490,255 类 / 43,864,265 图 =
#   34t+glint + fibo v2 的 85%); 验证/测试 val_v4_c82 / test_v4_c82 (fibo 换成
#   fibo_val_rec_v2 / fibo_test_rec_v2, 评估集是测试集的子集); 默认战役前缀
#   <METHOD>_261201。启动: METHOD=funface bash scripts/train/four_stage.sh
#   二轮微调 (2026-12-01): bash scripts/train/four_stage_funface_ft2.sh = 本脚本 + PRETRAINED=一轮 s4 epoch:13
#   + CAMPAIGN=funface_261201_ft2 (其余不变)
#   增强改动 (用户 2026-11-28 定): s2 / s4 的 data_augs 换成 configs/lm5_blur_gridsample_v2_numpy.yaml
#   (= gridsample_v2_numpy 之前先按该图自己的五个点做局部高斯模糊: 五点各自独立 20%、半径最大 15、
#   sigma 最高 3、圆心取检测记录的点、fibo 与真实图都做); s1 / s3 不做。
#
# 【work_261201_funface_fibo = work_261201_funface 的副本 (2026-12-07), card8_2, 分类器分层采样分支】
#   在上面这个工作区的基础上只多一个方法分支 METHOD=funface_fibo: 与 funface 逐项相同 (FunFace 损失、K=3、
#   五点模糊、起点、阶段参数), 唯独分类器配置换成 configs/partial_fc_subcenter_k3_strat_fibo04.yaml
#   = PFC 抽负类时按类号分两段: 34t+glint (类号 0..719,261) 采样率 0.4 与原来相同, fibo (719,262 起) 0.04。
#   8 卡每步抽到的类 596,096 -> 318,540 (34t+glint 287,702 + fibo 30,838; 原来按比例约 287,702 + 308,394)。
#   其余 METHOD 在这个工作区里照常可用 (class_strata 不写 = 原来的路径).
#   启动: bash scripts/train/four_stage_funface_fibo.sh (战役前缀 funface_261207_fibo)
#
# 【本脚本 = 四个方法分支的合并版, 阶段参数逐字取自各自战役的实测脚本】
#   METHOD=adaface   K=1 PFC 基线          (源: four_stage_260922.sh, 260922 战役)
#   METHOD=subcenter K=3 SubCenter PFC     (源: four_stage_subcenter_261102.sh)
#   METHOD=ohem      subcenter + OHEM 挖掘 (源: work_260922_subcenter_ohem 四阶段)
#   METHOD=qgface    subcenter + QGFace 双视图对比损失 (源: four_stage_qgface_subcenter.sh)
# 除分类器/损失/管线外四方法阶段超参一致 (A/B 可比); qgface 因双视图每样本两路
# 图, bs 减半 (256/256/256/64) 且走双优化器 (qgface_sgd + classifier_lr)。
#
# 【服务器环境 — 本脚本默认适配 card8/star, 换机器必改】
#   服务器:   star (192.168.2.100, 7x RTX 4090, GPU7 故障禁用)
#   cvlface:  /root/miniconda3/envs/cvlface (torch 2.12+cu126, python 3.12)
#   必改:     ① export 的环境路径 ② trainers.external_eval_fabric_bin 覆盖值
#             ③ WORKDIR/PRETRAINED/SAVE_ROOT 等绝对路径
#   对照:     qingsi 机 (card8_2, 192.168.2.103, 8 卡) 环境在 /root/anaconda3/envs/cvlface,
#             两台机器路径不可混用。
#
# 模型:   iResNet-101 (AdaFace, WebFace12M 预训练起点)
# 数据:   默认 train_rec_v4 (train_v8, 1,490,255 类 / 43.9M 图), DATASET_CFG 可换
# 输出:   /data1/dataset_260918/train_output/<prefix>_MM-DD_N/checkpoints_every_epoch/epoch:N
#
# 阶段设计 (无早停, TRAIN_EARLY_STOP=0):
#   s1  分类器训练, backbone 全冻结                  step  lr=0.008, 5  epoch
#   s2  body.36~48+output_layer 训练 + 分类器 0.1x lr  cos  lr=0.008, 15 epoch
#       (qgface: contrast_weight=1.0, classifier_lr=0.0008)
#   s3  分类器训练, backbone 全冻结                  step  lr=0.006, 5  epoch
#   s4  全模型训练     + 分类器 0.1x lr              cos  lr=0.0004, 15 epoch (bs 128; qgface bs 64)
#
# 断点续传 (直接重跑本脚本即可, 幂等):
#   - 阶段内: 扫描该 prefix 的所有 run 目录, 取"全局最大完整 epoch"(pipeline.pt+
#     model.pt+classifier_rank$((NGPU-1)).pt 齐全, pipeline.pt 由 rank0 最后写入即完整性标记),
#     通过 trainers.resume 恢复 model/classifier/optimizer/scheduler, 从 epoch+1 继续。
#   - 阶段间: s2/s3/s4 自动读取上一阶段最后一个 epoch
#     (models.start_from=上阶段/model.pt 加载 backbone, pefts.classifier_ckpt_dir
#     加载分类器; 优化器/调度器按新阶段重置)。
#   - 分类器断点/衔接要求全程同 K (subcenter/ohem/qgface 为 K=3 1490255x3 分片),
#     勿与 K=1 campaign 的 checkpoint 目录混用 (world_size 相同时形状校验会报错拦截)。
#
# 用法:  METHOD=subcenter bash scripts/train/four_stage.sh     (放 tmux 里)
#        METHOD=qgface   bash scripts/train/four_stage.sh
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件 (tee 同时输出到终端)
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
# 方法开关 (也可用环境变量传入): adaface | subcenter | ohem | qgface | funface | slackedface | funface_fibo
#   funface    = subcenter K=3 + FunFace 损失 (FG 2026, 官方代码移植)
#   funface_fibo= 同 funface, 只把分类器换成 strat_fibo04 (34t+glint 0.4 / fibo 0.04 分层采样), 见文件头
#   slackedface= subcenter K=3 + SlackedFace 损失 (BMVC 2023, 按论文实现)
METHOD="${METHOD:-subcenter}"
case "${METHOD}" in
    adaface|subcenter|ohem|qgface|funface|slackedface|funface_fibo) ;;
    *) echo "错误: 未知 METHOD='${METHOD}' (可选 adaface|subcenter|ohem|qgface|funface|slackedface|funface_fibo)"; exit 1 ;;
esac
IS_QG=0; [ "${METHOD}" = "qgface" ] && IS_QG=1

CAMPAIGN="${CAMPAIGN:-${METHOD}_261201}"  # 战役前缀; 换超参数开新战役时改它, 避免误续旧目录
NGPU="${NGPU:-8}"                          # GPU 数 (分类器 partial_fc 按 rank 分片, 中途不可改; 本机 card8_2 全 8 卡)
MAX_RETRY=3                                # 阶段内连续无进展的最大重试次数
WORKDIR="${WORKDIR:-/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface_fibo}"
# checkpoint 输出根 (本机 /data2 常年 90% 满, 挪 /data1; 261102 ohem 战役同路径)
SAVE_ROOT="${SAVE_ROOT:-/data1/dataset_260918/train_output}"
# 起点模型 (2026-12-01 起可用环境变量 PRETRAINED 覆盖): 默认与 260922/261102 基线战役相同 (一轮全新训练);
# 二轮微调 (ft2) 指到一轮 s4 的 model.pt (如 scripts/train/four_stage_funface_ft2.sh), 分类器仍在 s1 重训
PRETRAINED="${PRETRAINED:-/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt}"
# 数据根: train_v8 全套 rec (训练 train_rec_v4 + fibo v2 测试/评估 + 主三源 val/test)
DATA_ROOT=/data1/dataset_260918
# 数据集/评估配置 (数据集构建 v4 默认, card8_2 变体; 换数据集时改这三个)
DATASET_CFG="${DATASET_CFG:-configs/dataset_v4_train_c82.yaml}"
EVAL_CFG="${EVAL_CFG:-configs/val_v4_c82.yaml}"
TEST_CFG="${TEST_CFG:-configs/test_v4_c82.yaml}"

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
MASTER_LOG="${LOGDIR}/four_stage_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${PRETRAINED}" ] || { log "错误: 预训练模型不存在 ${PRETRAINED}"; exit 1; }
[ -f "${WORKDIR}/dataset/${DATASET_CFG}" ] || { log "错误: 数据集配置不存在 dataset/${DATASET_CFG}"; exit 1; }
[ -f "${WORKDIR}/evaluations/${EVAL_CFG}" ] || { log "错误: 评估配置不存在 evaluations/${EVAL_CFG}"; exit 1; }
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 每 epoch ~5.7G (K=3 x 804,262 类分片, 参照 ft2 实测 5.8G),
# 全战役 40 epoch
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 240 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 240G (40 epoch x ~5.7G), 中途可能写满"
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

# ----------------------- 公共参数 (四阶段一致) -----------------------
# epoch 末评估走外挂 TRT 单进程链路 (eval_all_trt_single: nvjpeg 解码 + TRT fp16
# + v7 匹配, 无 NCCL/fabric), 比进程内评估快数倍; 结果 JSON 回读后走同一套
# summary/best 逻辑, 指标键名一致 (如 work_261102_34t/tpir_at_far_1e-10)。
# 注意: TRT fp16 与进程内 torch bf16 评估存在可预期的小口径差, 跨阶段对比时以此解释。
# external_eval_fabric_bin 显式覆盖为本机 (miniconda3): default.yaml 里现存的是
# card8_2 (qingsi) 的路径。
COMMON_BASE=(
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
)

# ---- 方法分支: 只换分类器/损失/管线, 阶段超参四方法一致 (A/B 可比) ----
#   adaface   : K=1 PFC (sample_rate=0.40), adaface 损失
#   subcenter : K=3 SubCenter PFC, adaface 损失
#   ohem      : subcenter + OHEM 困难样本挖掘 (ohem_ratio 等见 ..._ohem.yaml)
#   qgface    : subcenter + QGFace 双视图对比损失 (TrainQGFacePipeline 双优化器,
#               data_augs 固定 qgface.yaml — key 视图干净图, 质量信号来自降质视图)
case "${METHOD}" in
    adaface)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_sample10.yaml
            classifiers.sample_rate=0.40
            losses=configs/adaface.yaml)
        ;;
    subcenter)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
            losses=configs/adaface.yaml)
        ;;
    ohem)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_sample40_ohem.yaml
            losses=configs/adaface.yaml)
        ;;
    qgface)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
            losses=configs/qgface_adaface.yaml
            data_augs=configs/qgface.yaml
            pipelines=configs/train_qgface.yaml)
        ;;
    funface)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
            losses=configs/funface.yaml)
        ;;
    funface_fibo)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_strat_fibo04.yaml
            losses=configs/funface.yaml)
        ;;
    slackedface)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
            losses=configs/slackedface.yaml)
        ;;
esac

# 每阶段 batch size: qgface 双视图每样本两路图, 为与非 qg 方法对齐每卡图像数减半
if [ "${IS_QG}" = 1 ]; then BS123=256; BS4=64; else BS123=512; BS4=128; fi

log "==== 四阶段训练启动 | method=${METHOD} | campaign=${CAMPAIGN} | 起点=${PRETRAINED} | dataset=${DATASET_CFG} | 无早停 | ${NGPU} 卡 | 输出根: ${SAVE_ROOT} ===="

################################################################################
# s1: 分类器训练 (分类器随机初始化, backbone 全冻结, step 调度, 5 epoch)
#     qgface: QG 对比损失关闭 (contrast_weight=0.0), 双优化器 lr 同 0.008
################################################################################
if [ "${IS_QG}" = 1 ]; then
run_stage s1 "${CAMPAIGN}_s1_cls" 5 \
    trainers.batch_size=${BS123} \
    "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    models.freeze=True \
    pipelines.contrast_weight=0.0 \
    pefts=configs/freeze.yaml \
    optims=configs/qgface_sgd.yaml \
    optims.lr=0.008 optims.classifier_lr=0.008 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.max_grad_norm=5.0 \
    optims.scheduler=step
else
run_stage s1 "${CAMPAIGN}_s1_cls" 5 \
    trainers.batch_size=${BS123} \
    "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    models.freeze=True \
    data_augs=configs/basic_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
fi
S1_DIR="${LAST_STAGE_DIR}"

################################################################################
# s2: body.36~48+output_layer 训练 + 分类器 0.1x lr 同步微调 (cosine, 15 epoch)
#     冻结段 BN 维持 eval, 解冻段 BN 随 train 更新 (train_opt.py 内建)
#     qgface: QG 对比损失开启 (contrast_weight=1.0), 分类器独立 lr=0.0008
################################################################################
if [ "${IS_QG}" = 1 ]; then
run_stage s2 "${CAMPAIGN}_s2_body36" 15 \
    trainers.batch_size=${BS123} \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    pipelines.contrast_weight=1.0 \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/qgface_sgd.yaml \
    optims.lr=0.008 optims.classifier_lr=0.0008 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.max_grad_norm=5.0 \
    optims.scheduler=cosine
else
run_stage s2 "${CAMPAIGN}_s2_body36" 15 \
    trainers.batch_size=${BS123} \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
fi
S2_DIR="${LAST_STAGE_DIR}"

################################################################################
# s3: 分类器再训练 (backbone 全冻结, step 调度, 5 epoch), 承接 s2 后的 backbone
################################################################################
if [ "${IS_QG}" = 1 ]; then
run_stage s3 "${CAMPAIGN}_s3_cls" 5 \
    trainers.batch_size=${BS123} \
    "${COMMON[@]}" \
    models.start_from="${S2_DIR}/model.pt" \
    models.freeze=True \
    pipelines.contrast_weight=0.0 \
    pefts=configs/freeze.yaml \
    pefts.classifier_ckpt_dir="${S2_DIR}" \
    optims=configs/qgface_sgd.yaml \
    optims.lr=0.006 optims.classifier_lr=0.006 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.max_grad_norm=5.0 \
    optims.scheduler=step
else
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
fi
S3_DIR="${LAST_STAGE_DIR}"

################################################################################
# s4: 全模型微调 + 分类器 0.1x lr 同步微调 (cosine, 15 epoch)
#     非 qg bs 128: 2026-09-24 OOM 教训 (提交 d66022d, K=3+sr0.4 下 bs256 全模型
#     backward 激活+logits 超 24G), lr 按线性缩放规则减半到 0.0004;
#     qgface bs 64 (双视图 = 每卡 128 图, 与非 qg 同图像预算)。
#     若仍 OOM: 叠加 classifiers.sample_rate=0.2 和/或
#     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。
################################################################################
if [ "${IS_QG}" = 1 ]; then
run_stage s4 "${CAMPAIGN}_s4_full" 15 \
    trainers.batch_size=${BS4} \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    pipelines.contrast_weight=1.0 \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/qgface_sgd.yaml \
    optims.lr=0.0004 optims.classifier_lr=0.00004 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.max_grad_norm=5.0 \
    optims.scheduler=cosine
else
run_stage s4 "${CAMPAIGN}_s4_full" 15 \
    trainers.batch_size=${BS4} \
    "${COMMON[@]}" \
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
fi
S4_DIR="${LAST_STAGE_DIR}"

log "==== 四阶段 ${METHOD} 训练全部完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估:"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name $(basename "${TEST_CFG}" .yaml) \\"
log "      --ckpt_dir ${S4_DIR} --project_name work_261113_test --name ${CAMPAIGN}_final --timeout_minutes 90"
