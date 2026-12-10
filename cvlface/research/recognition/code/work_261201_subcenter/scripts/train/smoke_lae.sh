#!/usr/bin/env bash
# LAE s4 冒烟 (card8): 用本工作区的真实训练代码 (train_opt.py), 从原战役 s3 的最新完整轮出发, 按正式
# s4+LAE (scripts/train/s4_lae.sh) 的参数跑若干个 batch, 验证 s3 权重能加载、LAE 分支在学、loss 在降、
# lambda 按轮次变、一轮结束能存档, 并量速度与显存. 默认不记 wandb、不做评估; checkpoint 写内存盘上的
# 一次性目录, 跑完即删 (LAE_SMOKE_KEEP=1 时保留, 供评估链路检查用). 只用于启动正式训练前的预检.
#
# 用法: bash scripts/train/smoke_lae.sh [batch 数 / epoch, 默认 400] [GPU 数, 默认 7] [额外 hydra 参数...]
#   例: LAE_GRAD_PROBE=100,280 LAE_SMOKE_KEEP=1 bash scripts/train/smoke_lae.sh 400 7 models.lae.ramp_epochs=2
#       跑 3 个 "epoch"; ramp_epochs=2 让 lambda 走到 0.10 / 0.30 / 0.50, 熵正则系数走到 0 / 0.005 / 0.01;
#       LAE_GRAD_PROBE 指定的 batch 上量熵正则项的梯度占比; 训练日志每 200 步记一次 LAE 统计量.
# 日志: tee 到终端, 同时存 <工作区>/smoke_lae.log
set -uo pipefail

NBATCH="${1:-400}"
NGPU="${2:-7}"
if [ $# -ge 2 ]; then shift 2; elif [ $# -ge 1 ]; then shift 1; fi

ENVPREFIX=/root/miniconda3/envs/cvlface
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter
DATASET_CFG=configs/dataset_v4_train.yaml
S3_ROOT=/data2/zkj-data/train_output
SMOKE_ROOT=/dev/shm/_lae_smoke                  # 一次性输出 (内存盘), 跑完删除
LOG="${WORKDIR}/smoke_lae.log"
MEMLOG=/dev/shm/_lae_smoke_mem.log

if [ "${NGPU}" -gt 7 ]; then echo "错误: card8 只有 7 张可用卡"; exit 1; fi
export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU-1)))"
export CUDA_HOME="${ENVPREFIX}"
export PATH="${ENVPREFIX}/bin:$PATH"
export LD_LIBRARY_PATH="${ENVPREFIX}/lib:${LD_LIBRARY_PATH:-}"   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
export TRAIN_EARLY_STOP=0

# s3 起点: 原战役 s3 的最新完整轮 (要求带本卡数的分类器分片)
S3_DIR=""; best=-1
for ed in "${S3_ROOT}"/subcenter_261201_s3_cls_*/checkpoints_every_epoch/epoch:*; do
    [ -f "${ed}/pipeline.pt" ] || continue
    [ -f "${ed}/model.pt" ] || continue
    [ -f "${ed}/classifier_rank$((NGPU-1)).pt" ] || continue
    n="${ed##*:}"
    if (( n > best )); then best="${n}"; S3_DIR="${ed}"; fi
done
if [ -z "${S3_DIR}" ]; then echo "错误: 找不到 s3 的完整 checkpoint (classifier_rank$((NGPU-1)).pt)"; exit 1; fi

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
    "models=iresnet/configs/v1_ir101_lae.yaml"
    models.start_from="${S3_DIR}/model.pt"
    models.freeze=False
    "dataset=${DATASET_CFG}"
    "dataset.model_save_dir=${SMOKE_ROOT}"
    "evaluations=configs/skip_eval.yaml"          # 冒烟不做评估 (评估链路另行检查)
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
    data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml
    pefts=configs/full.yaml
    pefts.classifier_ckpt_dir="${S3_DIR}"
    classifiers.freeze=False
    optims=configs/step_sgd.yaml
    optims.num_epoch=3                             # cosine: 轮数须大于预热轮数
    optims.lr=0.0004 optims.warmup_epoch=2
    optims.momentum=0.9 optims.weight_decay=0.0005
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0
    optims.scheduler=cosine
    optims.classifier_lr_scale=0.1
)

# 显存采样: 每 5 秒记一次各卡已用显存, 跑完报峰值
( while true; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';'; echo " $(date +%s)"; sleep 5; done ) > "${MEMLOG}" 2>&1 &
SAMPLER=$!

T0=$(date +%s)
echo "[smoke-lae] batches/epoch=${NBATCH} gpus=${NGPU} bs=128 s3=${S3_DIR} extra=[$*] LAE_GRAD_PROBE=${LAE_GRAD_PROBE:-} log=${LOG}"
fabric run --devices="${NGPU}" --precision="bf16-mixed" \
    train_opt.py \
    trainers.task=v4_smoke trainers.prefix="smoke_lae_s4" trainers.num_gpu="${NGPU}" \
    trainers.batch_size=128 \
    "${COMMON[@]}" "$@" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
kill "${SAMPLER}" 2>/dev/null
echo "[smoke-lae] fabric exit code: ${rc}, 总耗时 $(( ($(date +%s) - T0) / 60 )) 分 $(( ($(date +%s) - T0) % 60 )) 秒 (含读索引/建分类器/编译/存一次性 checkpoint)"

echo "[smoke-lae] 加载与开关:"
tr '\r' '\n' < "${LOG}" | grep -E "\[lae\]|\[speed\]|compatible keys|Loaded pretrained|Unmatch|missing|LaE|lae" | grep -v -E "lae-probe|train/lae" | sort | uniq -c | sed -E 's/^ +//' | cut -c1-200 | head -14
echo "[smoke-lae] 梯度占比诊断 (熵正则项 / 原损失):"
tr '\r' '\n' < "${LOG}" | grep -E "lae-probe" | cut -c1-260
echo "[smoke-lae] LAE 统计量 (每个记录点): lambda 混合比例 | entropy 注意力熵 (上限 ln12=2.48) | max_anchor_share 最大锚占比 (均匀=0.083) | cos_main_lae 两路特征夹角余弦 | 模长"
MCSV=$(ls -t experiments/work_261201_subcenter/smoke_lae_s4_*/lightning_logs/version_*/metrics.csv 2>/dev/null | head -1)   # output_dir 的 task = 工作区目录名 (prepare_output_dir 会覆盖 trainers.task)
if [ -n "${MCSV}" ]; then
python - "${MCSV}" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get('train/lae_lambda') not in (None, '')]
print('记录点数:', len(rows))
for r in rows:
    keys = [k for k in r if k.startswith('train/lae_')]
    print('  epoch %s step %s | ' % (r.get('epoch'), r.get('step')) + ' '.join('%s=%.4f' % (k.split('lae_')[1], float(r[k])) for k in keys if r[k] not in (None, '')) + ' | loss=%s' % r.get('train/loss'))
PY
else
    echo "(没找到 metrics.csv)"
fi
echo "[smoke-lae] 速度与 loss (Speed = 全部卡合计 图/秒):"
tr '\r' '\n' < "${LOG}" | grep -E "Speed [0-9]" | sed -E 's/.*(Epoch [0-9]+ \| Step [0-9]+ \| Batch [0-9]+).*(Speed [0-9]+).*(LR [0-9.]+).*(Loss [0-9.]+).*([0-9.]+it\/s).*/\1 | \2 | \3 | \4 | \5/' | grep -E "Batch (0|10|50|100|150|200|250|300|350|399) \|" | uniq | tail -n 30
echo "[smoke-lae] loss 轨迹 (每个记录点):"
tr '\r' '\n' < "${LOG}" | grep -oE "Epoch [0-9]+ \| Step [0-9]+ \| Batch [0-9]+ \| Speed [0-9]+ \| LR [0-9.]+ \| Loss [0-9.]+" \
    | awk '!seen[$2" "$8]++ {printf "e%s b%s:%s  ", $2, $8, $17}'; echo
echo "[smoke-lae] 各卡显存峰值 (MiB):"
awk -F';' '{for(i=1;i<=NF;i++){n=split($i,a,","); if(n>=2){gsub(/ /,"",a[1]); gsub(/ /,"",a[2]); if(a[2]+0>m[a[1]]+0) m[a[1]]=a[2]}}} END {for(k=0;k<16;k++) if(k in m) printf "gpu%s=%s ", k, m[k]; print ""}' "${MEMLOG}"
echo "[smoke-lae] 存档与结束:"
grep -E "Evaluation Finished and Model Saved|Epoch Time|done" "${LOG}" | sed -E 's/^ +//' | sort | uniq -c | head -8
echo "[smoke-lae] 存档目录内容 (最后一个 epoch):"
LAST=$(ls -d "${SMOKE_ROOT}"/*/checkpoints_every_epoch/epoch:* 2>/dev/null | sort | tail -1)
[ -n "${LAST}" ] && ls -la "${LAST}" | head -12
echo "[smoke-lae] 报错/异常行 (若有):"
grep -n -E "Traceback|OutOfMemoryError|Killed|CUDA error|NCCL WARN|verification failed|Error" "${LOG}" | head -10
if [ "${LAE_SMOKE_KEEP:-0}" = "1" ]; then
    echo "[smoke-lae] LAE_SMOKE_KEEP=1, 一次性 checkpoint 保留在: ${LAST}"
else
    rm -rf "${SMOKE_ROOT}" "${MEMLOG}"
    echo "[smoke-lae] 一次性输出已删除; 日志保留在 ${LOG}"
fi
