#!/usr/bin/env bash
# Smoke test of the GIF training path in try_GIF: short real runs of train_opt.py with the real
# dataset, pretrained backbone, targets and address codes — no wandb, no evaluation, 40 batches
# per epoch — on 2 GPUs by default (the production path: fabric run + DDP).
#   A  stage-1 style: backbone frozen, only the GIF heads train
#   B  stage-2 style: body.36+ unfrozen, heads loaded from A, cosine schedule, heads at 0.1x lr
#   C  resume A for a second epoch from its checkpoint
# Afterwards it lists the checkpoint files, checks the heads are identical on both ranks, and
# prints the GIF metrics logged by A and B — including the measured push of each loss term on the
# feature (g_feat_code / g_feat_regress), which is what the weights in the classifier config are
# set from.
#   bash scripts/debug/smoke_gif.sh [GPUS=1,2] [DEVICES=2] [CLASSIFIER CONFIG=gif_balanced]
# (With DEVICES=1 the script is started directly, because train_opt.py launches itself when
#  num_gpu == 1 and must not be wrapped in `fabric run`.)
set -uo pipefail
GPUS=${1:-1,2}
DEVICES=${2:-2}
CLS=${3:-gif_balanced}
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${GPUS}
export CUDA_HOME=/root/miniconda3/envs/cvlface
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/miniconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
export DECODE_BACKEND=turbojpeg
export DATA_ROOT=/data1/dataset_0918/rec
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
SMOKE=/data2/zkj-data/try_gif/_smoke_train
DONE=/data2/zkj-data/try_gif/logs/smoke_gif.done
rm -rf "${SMOKE}"
mkdir -p "${SMOKE}"
rm -f "${DONE}"

launch() {
    if [ "${DEVICES}" = "1" ]; then
        python train_opt.py "$@"
    else
        fabric run --devices=${DEVICES} --precision="bf16-mixed" train_opt.py "$@"
    fi
}

COMMON=(
    trainers.num_gpu=${DEVICES} trainers.batch_size=128 trainers.num_workers=6
    trainers.using_wandb=False trainers.limit_num_batch=40
    trainers.external_eval=False trainers.skip_final_eval=True
    models=iresnet/configs/v1_ir101.yaml models.freeze=True
    dataset=configs/dataset_261102_train.yaml dataset.model_save_dir=${SMOKE}
    classifiers=configs/${CLS}.yaml losses=configs/gif.yaml evaluations=configs/skip_eval.yaml
    optims=configs/step_sgd.yaml optims.warmup_epoch=0 optims.momentum=0.9
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
)

echo "==== A: stage-1 style (frozen backbone), ${DEVICES} device(s), classifier config ${CLS} ===="
launch \
    trainers.prefix=gif_smoke_s1 "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    data_augs=configs/basic_v2_numpy.yaml pefts=configs/freeze.yaml \
    optims.lr=0.008 optims.num_epoch=1 "optims.lr_milestones=[99]" optims.weight_decay=0.0001
echo "A exit=$?"
S1=$(ls -d "${SMOKE}"/gif_smoke_s1_*/checkpoints_every_epoch/epoch:0 2>/dev/null | tail -1)
[ -n "${S1}" ] || { echo "no checkpoint after A"; echo "EXIT=1" > "${DONE}"; exit 1; }

echo "==== B: stage-2 style (body.36+ unfrozen), heads from A ===="
launch \
    trainers.prefix=gif_smoke_s2 "${COMMON[@]}" \
    models.start_from="${S1}/model.pt" \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 pefts.classifier_ckpt_dir="${S1}" \
    classifiers.freeze=False \
    optims.lr=0.008 optims.num_epoch=1 optims.weight_decay=0.0005 \
    optims.scheduler=cosine optims.classifier_lr_scale=0.1
echo "B exit=$?"

echo "==== C: resume A for a second epoch ===="
launch \
    trainers.prefix=gif_smoke_s1 "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    data_augs=configs/basic_v2_numpy.yaml pefts=configs/freeze.yaml \
    optims.lr=0.008 optims.num_epoch=2 "optims.lr_milestones=[99]" optims.weight_decay=0.0001 \
    trainers.resume="${S1}"
echo "C exit=$?"

echo "==== checkpoints ===="
ls "${S1}" | tr '\n' ' '; echo
ls "${S1%/epoch:0}"/epoch:1 | tr '\n' ' '; echo
S2=$(ls -d "${SMOKE}"/gif_smoke_s2_*/checkpoints_every_epoch/epoch:0 | tail -1)
ls "${S2}" | tr '\n' ' '; echo
echo "==== heads identical on both ranks after DDP (s2 epoch 0)? ===="
python - "${S2}" <<'EOF'
import sys, torch
d = sys.argv[1]
a, b = (torch.load('%s/classifier_rank%d.pt' % (d, r), map_location='cpu') for r in (0, 1))
print('head tensors:', len(a), '| max abs difference rank0 vs rank1:',
      max(float((a[k] - b[k]).abs().max()) for k in a))
print('table buffers saved in the checkpoint:', [k for k in a if 'targets' in k or 'codes' in k])
EOF
echo "==== logged GIF metrics (last row of each run) ===="
EXP=/root/zhaokj/CVLface_rec/cvlface/research/recognition/experiments/try_GIF
python - "${EXP}" <<'EOF'
import glob, os, sys
import pandas as pd
pd.set_option("display.width", 250)
for stage in ("gif_smoke_s1_*", "gif_smoke_s2_*"):
    fs = sorted(glob.glob(os.path.join(sys.argv[1], stage, "lightning_logs", "version_*", "metrics.csv")))
    for f in fs:
        d = pd.read_csv(f)
        rows = d.dropna(subset=["train/gif_loss_code"])
        if len(rows) == 0:
            continue
        cols = ["epoch", "step", "train/loss", "train/gif_loss_code", "train/gif_loss_regress", "train/gif_target_cos",
                "train/gif_digit_acc", "train/gif_feat_norm", "train/gif_g_feat_code", "train/gif_g_feat_regress",
                "train/gif_g_feat_code_over_reg", "train/grad_norm_backbone", "train/grad_norm_classifier"]
        print("--", f.split("experiments/")[1].split("/lightning_logs")[0])
        print(rows[[c for c in cols if c in rows]].round(4).to_string(index=False))
EOF
echo "EXIT=0" > "${DONE}"
