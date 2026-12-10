#!/usr/bin/env bash
################################################################################
# 四阶段微调训练 — try_dqm 工作区入口 (DQM-Face, 基于 work_261113 复制)
#
# 【本脚本 = work_261113/scripts/train/four_stage.sh 的 card8_2 + DQM 适配版】
#   METHOD=dqm       K=1 PFC (sample_rate=0.40) + DQMFaceLoss 双重质量间隔
#                    (q_mag 范数 + q_sem SE 语义 → 自适应吸引 m1; 排斥 m2 课程式)
#   其余 METHOD (adaface/subcenter/ohem/qgface) 原样保留可跑。
#   阶段超参与 work_261113 基线逐字一致 (A/B 可比), 仅损失换 DQM。
#
# 【DQM 排斥间隔 m2 课程】paper Eq.10 = 0.05/0.10/0.15 (25ep 从零), 本战役 40ep
#   四阶段折算: s1/s2=0.05, s3=0.10, s4=0.15 (按阶段粒度覆盖 losses.m2)。
#   l_a/u_a=20/27 已按 adaface_webface12m@train_rec_v2 实测 norm 带 (p5=20.4,
#   p95=26.8) 校准, lambda_g 默认 0 — 详见 losses/dqmface.py 头注释。
#
# 【服务器环境 — 本脚本适配 card8_2/qingsi (192.168.2.103, 8x RTX 4090)】
#   cvlface: /root/anaconda3/envs/cvlface (torch 2.12+cu126, python 3.12)
#
# 模型:   iResNet-101 (AdaFace, WebFace12M 预训练起点)
# 数据:   train_rec_v2 (train_v6, 804,262 类 / 37.7M 图), 本机 /data1/dataset_260918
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
#   - 分类器断点/衔接要求全程同 K (subcenter/ohem/qgface 为 K=3 804262x3 分片),
#     勿与 K=1 campaign 的 checkpoint 目录混用 (world_size 相同时形状校验会报错拦截)。
#
# 用法:  METHOD=subcenter bash scripts/train/four_stage.sh     (放 tmux 里)
#        METHOD=qgface   bash scripts/train/four_stage.sh
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件 (tee 同时输出到终端)
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
# 方法开关 (也可用环境变量传入): dqm | adaface | subcenter | ohem | qgface
METHOD="${METHOD:-dqm}"
case "${METHOD}" in
    dqm|adaface|subcenter|ohem|qgface) ;;
    *) echo "错误: 未知 METHOD='${METHOD}' (可选 dqm|adaface|subcenter|ohem|qgface)"; exit 1 ;;
esac
IS_QG=0; [ "${METHOD}" = "qgface" ] && IS_QG=1
IS_DQM=0; [ "${METHOD}" = "dqm" ] && IS_DQM=1

# DQM 排斥间隔 m2 课程 (paper Eq.10 的 40ep 四阶段折算, 仅 IS_DQM=1 时注入)
M2_S1=0.05; M2_S2=0.05; M2_S3=0.10; M2_S4=0.15
DQM_M2_ARGS_S1=(); [ "${IS_DQM}" = 1 ] && DQM_M2_ARGS_S1=("losses.m2=${M2_S1}")
DQM_M2_ARGS_S2=(); [ "${IS_DQM}" = 1 ] && DQM_M2_ARGS_S2=("losses.m2=${M2_S2}")
DQM_M2_ARGS_S3=(); [ "${IS_DQM}" = 1 ] && DQM_M2_ARGS_S3=("losses.m2=${M2_S3}")
DQM_M2_ARGS_S4=(); [ "${IS_DQM}" = 1 ] && DQM_M2_ARGS_S4=("losses.m2=${M2_S4}")

CAMPAIGN="${CAMPAIGN:-${METHOD}_261124}"   # 战役前缀; 换超参数开新战役时改它, 避免误续旧目录
NGPU="${NGPU:-8}"                          # GPU 数 (分类器 partial_fc 按 rank 分片, 中途不可改; card8_2 全 8 卡)
MAX_RETRY=3                                # 阶段内连续无进展的最大重试次数
WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/try_dqm
# checkpoint 输出根 (card8_2 /data2 仅 ~337G 偏紧, 挪 /data1 1.4T; 数据/评估集同盘)
SAVE_ROOT="${SAVE_ROOT:-/data1/dataset_260918/train_output}"
# 起点模型: 与 260922/261102 基线战役相同 (adaface_ir101_webface12m)
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
# 数据根: train_v6 全套 rec (训练 train_rec_v2 + fibo 测试/评估 + 主三源 val/test), card8_2 本地
DATA_ROOT=/data1/dataset_260918
# 数据集/评估配置 (261102 代 card8_2 专属: data_root=/data1/dataset_260918)
DATASET_CFG="${DATASET_CFG:-configs/dataset_261102_train_c82.yaml}"
EVAL_CFG="${EVAL_CFG:-configs/val_261102_c82.yaml}"
TEST_CFG="${TEST_CFG:-configs/test_261102_c82.yaml}"

# ----------------------------- 环境 (card8_2/qingsi 192.168.2.103) -----------------------------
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
# external_eval_fabric_bin 显式覆盖为本机 (anaconda3): default.yaml 里现存的是
# card8 (miniconda3) 的路径。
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
#   dqm       : K=1 PFC (sample_rate=0.40) + DQMFaceLoss (q_mag+q_sem 自适应
#               吸引 m1, 排斥 m2; m2 课程按阶段注入, 见 DQM_M2_ARGS_*)
#   adaface   : K=1 PFC (sample_rate=0.40), adaface 损失
#   subcenter : K=3 SubCenter PFC, adaface 损失
#   ohem      : subcenter + OHEM 困难样本挖掘 (ohem_ratio 等见 ..._ohem.yaml)
#   qgface    : subcenter + QGFace 双视图对比损失 (TrainQGFacePipeline 双优化器,
#               data_augs 固定 qgface.yaml — key 视图干净图, 质量信号来自降质视图)
case "${METHOD}" in
    dqm)
        COMMON=("${COMMON_BASE[@]}"
            classifiers=configs/partial_fc_sample10.yaml
            classifiers.sample_rate=0.40
            losses=configs/dqmface.yaml)
        ;;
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
esac

# 每阶段 batch size: qgface 双视图每样本两路图, 为与非 qg 方法对齐每卡图像数减半
if [ "${IS_QG}" = 1 ]; then BS123=256; BS4=64; else BS123=512; BS4=128; fi

log "==== 四阶段训练启动 | method=${METHOD} | campaign=${CAMPAIGN} | 起点=adaface_ir101_webface12m | dataset=${DATASET_CFG} | 无早停 | ${NGPU} 卡 | 输出根: ${SAVE_ROOT} ===="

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
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0 \
    "${DQM_M2_ARGS_S1[@]}"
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
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1 \
    "${DQM_M2_ARGS_S2[@]}"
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
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0 \
    "${DQM_M2_ARGS_S3[@]}"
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
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.0004 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1 \
    "${DQM_M2_ARGS_S4[@]}"
fi
S4_DIR="${LAST_STAGE_DIR}"

log "==== 四阶段 ${METHOD} 训练全部完成 | campaign=${CAMPAIGN} ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估:"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name $(basename "${TEST_CFG}" .yaml) \\"
log "      --ckpt_dir ${S4_DIR} --project_name try_dqm_test --name ${CAMPAIGN}_final --timeout_minutes 90"
