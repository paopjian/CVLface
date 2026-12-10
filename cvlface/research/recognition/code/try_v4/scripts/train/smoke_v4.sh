#!/usr/bin/env bash
# v4 训练冒烟 (card8 / card8_2 通用): 用 v4 的配置跑几十个 batch, 验证数据能读入、分类器能
# 建立, 并量实际速度和显存峰值. 不记 wandb、不做 epoch 末评估; checkpoint 写到内存盘上的
# 一次性目录, 跑完即删. 只用于启动正式训练前的预检, 不产生任何正式产物.
#
# 用法: bash scripts/train/smoke_v4.sh [s1|s4] [batch 数] [GPU 数]
#   s1 = 分类器训练、骨干冻结 (bs 512, 与正式 s1 同参)
#   s4 = 全模型训练 (bs 128, 与正式 s4 同参; 分类器随机初始化, 只看速度和显存)
# 工作区按机器自动选: card8 -> try_funface (7 卡), card8_2 -> try_v4 (8 卡)
# 日志: tee 到终端, 同时存 <工作区>/smoke_v4_<stage>.log
set -uo pipefail

STAGE="${1:-s1}"
NBATCH="${2:-60}"
if [ -d /root/anaconda3/envs/cvlface ]; then            # card8_2 (qingsi, 8 卡)
    ENVPREFIX=/root/anaconda3/envs/cvlface
    DEVICES=0,1,2,3,4,5,6,7
    DEFAULT_NGPU=8
    WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/try_v4
    DATASET_CFG=configs/dataset_v4_train_c82.yaml
    DATA_ROOT=/data1/dataset_260918
else                                                    # card8 (star, 7 卡, GPU7 故障禁用)
    ENVPREFIX=/root/miniconda3/envs/cvlface
    DEVICES=0,1,2,3,4,5,6
    DEFAULT_NGPU=7
    WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/try_funface
    DATASET_CFG=configs/dataset_v4_train.yaml
    DATA_ROOT=/data1/dataset_0918/rec
fi
export DATA_ROOT                                     # evaluations/configs/skip_eval.yaml 里 data_root 读这个环境变量
NGPU="${3:-${NGPU:-${DEFAULT_NGPU}}}"
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
SMOKE_ROOT=/dev/shm/_v4_smoke                  # 一次性输出(内存盘), 跑完删除
LOG="${WORKDIR}/smoke_v4_${STAGE}.log"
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
    optims.num_epoch=1
    models=iresnet/configs/v1_ir101.yaml
    "dataset=${DATASET_CFG}"
    "dataset.model_save_dir=${SMOKE_ROOT}"
    "evaluations=configs/skip_eval.yaml"          # 冒烟不做任何评估
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
)
if [ "${STAGE}" = "s4" ]; then
    BS=128
    ARGS=(
        models.freeze=False
        data_augs=configs/gridsample_v2_numpy.yaml
        pefts=configs/full.yaml
        optims=configs/step_sgd.yaml
        optims.lr=0.0004 optims.warmup_epoch=2
        optims.momentum=0.9 optims.weight_decay=0.0005
        optims.lr_lambda=0.1 optims.max_grad_norm=5.0
        optims.scheduler=cosine
        optims.classifier_lr_scale=0.1
    )
else
    STAGE=s1
    BS=512
    ARGS=(
        models.freeze=True
        data_augs=configs/basic_v2_numpy.yaml
        pefts=configs/freeze.yaml
        optims=configs/step_sgd.yaml
        optims.lr=0.008
        optims.momentum=0.9 optims.weight_decay=0.0001
        optims.lr_lambda=0.3 optims.max_grad_norm=5.0
    )
fi

# 显存采样: 每 10 秒记一次各卡已用显存, 跑完报峰值
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';'; echo " $(date +%s)"; sleep 10; done ) > "${MEMLOG}" 2>&1 &
SAMPLER=$!

T0=$(date +%s)
echo "[smoke] host=$(hostname) stage=${STAGE} batches=${NBATCH} gpus=${NGPU} bs=${BS} workdir=${WORKDIR}  log=${LOG}"
fabric run --devices="${NGPU}" --precision="bf16-mixed" \
    train_opt.py \
    trainers.task=v4_smoke trainers.prefix="smoke_v4_${STAGE}" trainers.num_gpu="${NGPU}" \
    trainers.batch_size="${BS}" \
    models.start_from="${PRETRAINED}" \
    "${COMMON[@]}" "${ARGS[@]}" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
kill "${SAMPLER}" 2>/dev/null
echo "[smoke] fabric exit code: ${rc}, 总耗时 $(( ($(date +%s) - T0) / 60 )) 分钟 (含读索引/建分类器/存一次性 checkpoint)"

echo "[smoke] 速度(最后几条, Speed = 全部卡合计 图/秒):"
tr '\r' '\n' < "${LOG}" | grep -E "Speed [0-9]" | tail -4 | sed -E 's/.*(Epoch [0-9]+ \| Step [0-9]+).*(Speed [0-9]+).*(Loss [0-9.]+).*( [0-9.]+it\/s).*/\1 \2 \3\4/' | cut -c1-120
echo "[smoke] 各卡显存峰值 (MiB):"
awk -F';' '{for(i=1;i<=NF;i++){n=split($i,a,","); if(n>=2){gsub(/ /,"",a[1]); gsub(/ /,"",a[2]); if(a[2]+0>m[a[1]]+0) m[a[1]]=a[2]}}} END {for(k=0;k<16;k++) if(k in m) printf "gpu%s=%s ", k, m[k]; print ""}' "${MEMLOG}"
echo "[smoke] 报错/异常行 (若有):"
grep -n -E "Traceback|OutOfMemoryError|Killed|CUDA error|NCCL WARN|verification failed" "${LOG}" | head -10
rm -rf "${SMOKE_ROOT}" "${MEMLOG}"
echo "[smoke] 一次性输出已删除; 日志保留在 ${LOG}"
