#!/usr/bin/env bash
# v4 训练冒烟 (card8 / card8_2 通用): 用本工作区的真实训练代码 (train_opt.py) 和 v4 的配置, 把一个阶段按
# 正式参数跑几十到一百多个 batch, 验证数据能读入、分类器能建立、一轮结束能存档, 并量实际速度和显存峰值.
# 不记 wandb、不做外部评估; checkpoint 写到内存盘上的一次性目录, 跑完即删. 只用于启动正式训练前的预检,
# 不产生任何正式产物.
#
# 用法: bash scripts/train/smoke_v4.sh [s1|s2|s4] [batch 数 / epoch] [GPU 数]
#   s1 = 分类器训练、骨干冻结 (bs 512; 与正式 s1 同参)
#   s2 = body.36 以后 + 分类器 (bs 512; 与正式 s2 同参, 区别只在这里骨干从预训练权重起步、分类器随机初始化)
#   s4 = 全模型训练 (bs 128; 与正式 s4 同参, 同上)
#   s2 / s4 的 cosine 调度器要求 epoch 数大于预热 epoch 数, 所以各跑 3 个 epoch (每个 epoch = batch 数)
# 工作区按机器自动选: card8 -> work_261201_subcenter (7 卡, AdaFace), card8_2 -> work_261201_funface_fibo (8 卡, FunFace);
# 用环境变量 WORKDIR 可换成别的工作区 (2026-12-07: 拿旧工作区的代码跑同一条对照), 日志目录用 SMOKE_LOG_DIR 换.
# 分类器配置用 CLS_CFG 换 (2026-12-07, 分层采样分支): card8_2 默认 configs/partial_fc_subcenter_k3_strat_fibo04.yaml
#   (34t+glint 0.4 / fibo 0.04); 传 CLS_CFG=configs/partial_fc_subcenter_k3_sample40.yaml 跑不分层的原配置做对照.
# 日志: tee 到终端, 同时存 <工作区>/smoke_v4_<stage>_<分类器配置去掉 partial_fc_subcenter_k3_ 前缀>.log
set -uo pipefail

STAGE="${1:-s1}"
NBATCH="${2:-100}"
if [ -d /root/anaconda3/envs/cvlface ]; then            # card8_2 (qingsi, 8 卡)
    ENVPREFIX=/root/anaconda3/envs/cvlface
    DEVICES=0,1,2,3,4,5,6,7
    DEFAULT_NGPU=8
    DEFAULT_WS=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface_fibo
    PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
    DATASET_CFG=configs/dataset_v4_train_c82.yaml
    DATA_ROOT=/data1/dataset_260918
    LOSS_CFG=configs/funface.yaml
    CLS_CFG="${CLS_CFG:-configs/partial_fc_subcenter_k3_strat_fibo04.yaml}"
else                                                    # card8 (star, 7 卡, GPU7 故障禁用)
    ENVPREFIX=/root/miniconda3/envs/cvlface
    DEVICES=0,1,2,3,4,5,6
    DEFAULT_NGPU=7
    DEFAULT_WS=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter
    PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/adaface_ir101_webface12m/model.pt
    DATASET_CFG=configs/dataset_v4_train.yaml
    DATA_ROOT=/data1/dataset_0918/rec
    LOSS_CFG=configs/adaface.yaml
    CLS_CFG="${CLS_CFG:-configs/partial_fc_subcenter_k3_sample40.yaml}"
fi
# 工作区可用环境变量换 (例: WORKDIR=<旧工作区> 跑旧代码的对照); 日志默认存工作区根目录, SMOKE_LOG_DIR 可改
WORKDIR="${WORKDIR:-${DEFAULT_WS}}"
TAG=$(basename "${CLS_CFG}" .yaml); TAG="${TAG#partial_fc_subcenter_k3_}"
export DATA_ROOT                                     # evaluations/configs/skip_eval.yaml 里 data_root 读这个环境变量
NGPU="${3:-${NGPU:-${DEFAULT_NGPU}}}"
SMOKE_ROOT=/dev/shm/_v4_smoke                  # 一次性输出(内存盘), 跑完删除
LOG_DIR="${SMOKE_LOG_DIR:-${WORKDIR}}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/smoke_v4_${STAGE}_${TAG}.log"
MEMLOG=/dev/shm/_v4_smoke_mem.log

export CUDA_VISIBLE_DEVICES="${DEVICES}"
export CUDA_HOME="${ENVPREFIX}"
export PATH="${ENVPREFIX}/bin:$PATH"
export LD_LIBRARY_PATH="${ENVPREFIX}/lib:${LD_LIBRARY_PATH:-}"   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
export TRAIN_EARLY_STOP=0

cd "${WORKDIR}" || exit 1
rm -rf "${SMOKE_ROOT}" "${MEMLOG}"
mkdir -p "${SMOKE_ROOT}"

COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.using_wandb=False
    trainers.external_eval=False
    trainers.skip_final_eval=True
    trainers.limit_num_batch="${NBATCH}"
    models=iresnet/configs/v1_ir101.yaml
    "dataset=${DATASET_CFG}"
    "dataset.model_save_dir=${SMOKE_ROOT}"
    "evaluations=configs/skip_eval.yaml"          # 冒烟不做任何评估
    "classifiers=${CLS_CFG}"
    "losses=${LOSS_CFG}"
)
case "${STAGE}" in
    s4)
        BS=128
        ARGS=(
            optims.num_epoch=3                         # cosine: 轮数须大于预热轮数
            models.freeze=False
            data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml
            pefts=configs/full.yaml
            classifiers.freeze=False
            optims=configs/step_sgd.yaml
            optims.lr=0.0004 optims.warmup_epoch=2
            optims.momentum=0.9 optims.weight_decay=0.0005
            optims.lr_lambda=0.1 optims.max_grad_norm=5.0
            optims.scheduler=cosine
            optims.classifier_lr_scale=0.1
        ) ;;
    s2)
        BS=512
        ARGS=(
            optims.num_epoch=3                         # cosine: 轮数须大于预热轮数
            models.freeze=True
            data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml
            pefts=configs/part_freeze.yaml pefts.target_modules=body.36
            classifiers.freeze=False
            optims=configs/step_sgd.yaml
            optims.lr=0.008 optims.warmup_epoch=2
            optims.momentum=0.9 optims.weight_decay=0.0005
            optims.lr_lambda=0.1 optims.max_grad_norm=5.0
            optims.scheduler=cosine
            optims.classifier_lr_scale=0.1
        ) ;;
    *)
        STAGE=s1
        BS=512
        ARGS=(
            optims.num_epoch=1
            models.freeze=True
            data_augs=configs/basic_v2_numpy.yaml
            pefts=configs/freeze.yaml
            optims=configs/step_sgd.yaml
            optims.lr=0.008
            optims.momentum=0.9 optims.weight_decay=0.0001
            optims.lr_lambda=0.3 optims.max_grad_norm=5.0
        ) ;;
esac

# 显存采样: 每 5 秒记一次各卡已用显存, 跑完报峰值
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';'; echo " $(date +%s)"; sleep 5; done ) > "${MEMLOG}" 2>&1 &
SAMPLER=$!

T0=$(date +%s)
echo "[smoke] host=$(hostname) stage=${STAGE} batches/epoch=${NBATCH} gpus=${NGPU} bs=${BS} workdir=${WORKDIR} classifiers=${CLS_CFG}  log=${LOG}"
fabric run --devices="${NGPU}" --precision="bf16-mixed" \
    train_opt.py \
    trainers.task=v4_smoke trainers.prefix="smoke_v4_${STAGE}_${TAG}" trainers.num_gpu="${NGPU}" \
    trainers.batch_size="${BS}" \
    models.start_from="${PRETRAINED}" \
    "${COMMON[@]}" "${ARGS[@]}" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
kill "${SAMPLER}" 2>/dev/null
echo "[smoke] fabric exit code: ${rc}, 总耗时 $(( ($(date +%s) - T0) / 60 )) 分 $(( ($(date +%s) - T0) % 60 )) 秒 (含读索引/建分类器/编译/存一次性 checkpoint)"

echo "[smoke] 提速开关的日志:"
tr '\r' '\n' < "${LOG}" | grep -E "\[speed\]|compatible keys|Loaded pretrained" | sort | uniq -c | sed -E 's/^ +//' | cut -c1-200 | head -8
echo "[smoke] 速度与 loss (每个 epoch 的最后几条; Speed = 全部卡合计 图/秒):"
tr '\r' '\n' < "${LOG}" | grep -E "Speed [0-9]" | sed -E 's/.*(Epoch [0-9]+ \| Step [0-9]+ \| Batch [0-9]+).*(Speed [0-9]+).*(LR [0-9.]+).*(Loss [0-9.]+).*([0-9.]+it\/s).*/\1 | \2 | \3 | \4 | \5/' | grep -E "Batch (0|5|10|20|40|60|80|99|100|119|149|199|239|299) \|" | uniq | tail -n 24
echo "[smoke] loss 轨迹 (每个记录点; 同种子同数据, 可与旧代码路径逐点对比):"
tr '\r' '\n' < "${LOG}" | grep -oE "Epoch [0-9]+ \| Step [0-9]+ \| Batch [0-9]+ \| Speed [0-9]+ \| LR [0-9.]+ \| Loss [0-9.]+" \
    | awk '!seen[$2" "$8]++ {printf "e%s b%s:%s  ", $2, $8, $17}'; echo
echo "[smoke] 对照口径: 不分层的原配置在 v4 上 s1 (学习率升到 0.008) 第 80~90 步 Loss 从 41.5000 变 41.2500; 一直不动 = 分类器没在学."
echo "[smoke]   分层配置 (fibo 0.04) 每步负类少一半, 起始 Loss 应比原配置低, 同样看第 80~90 步前后是否开始下降."
echo "[smoke] 分层采样实况 (分类器自己打的 [pfc_strata] 行; all ranks 应是 rate=0.4 n=287702, rate=0.04 n=30838; 这一行在各卡上核对真实抽到的类数 = 名额、正类全在, 不符会直接报错; 没有这一节 = 走的不分层路径):"
grep -a "\[pfc_strata\]" "${LOG}" | head -3
grep -ac "\[pfc_strata\]" "${LOG}" | sed -E 's/^/[smoke] [pfc_strata] lines in log: /'
echo "[smoke] 各卡显存峰值 (MiB):"
awk -F';' '{for(i=1;i<=NF;i++){n=split($i,a,","); if(n>=2){gsub(/ /,"",a[1]); gsub(/ /,"",a[2]); if(a[2]+0>m[a[1]]+0) m[a[1]]=a[2]}}} END {for(k=0;k<16;k++) if(k in m) printf "gpu%s=%s ", k, m[k]; print ""}' "${MEMLOG}"
echo "[smoke] 存档与结束:"
grep -E "Evaluation Finished and Model Saved|Epoch Time|done" "${LOG}" | sed -E 's/^ +//' | sort | uniq -c | head -6
echo "[smoke] 报错/异常行 (若有):"
grep -n -E "Traceback|OutOfMemoryError|Killed|CUDA error|NCCL WARN|verification failed|Error" "${LOG}" | head -10
rm -rf "${SMOKE_ROOT}" "${MEMLOG}"
echo "[smoke] 一次性输出已删除; 日志保留在 ${LOG}"
