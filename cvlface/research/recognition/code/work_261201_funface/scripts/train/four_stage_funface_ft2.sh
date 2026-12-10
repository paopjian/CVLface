#!/usr/bin/env bash
# funface 二轮微调 (ft2) — work_261201_funface / card8_2 (2026-12-01)
#   与一轮完全相同的四阶段 (s1 5 / s2 15 / s3 5 / s4 15 epoch, 无早停)、同一份 train_rec_v4 与五点模糊增强,
#   只是 backbone 的起点换成一轮 s4 里加权分最高的 checkpoint (epoch:13, test 加权 78.942; epoch:14 为 78.931),
#   分类器在 s1 重新训练. 战役前缀 funface_261201_ft2, 日志 ${SAVE_ROOT}/shell_logs/four_stage_funface_261201_ft2_*.log
#   用法 (放 tmux): bash scripts/train/four_stage_funface_ft2.sh
set -u
export METHOD=funface
export CAMPAIGN=funface_261201_ft2
export PRETRAINED=/data1/dataset_260918/train_output/funface_261201_s4_full_11-29_0/checkpoints_every_epoch/epoch:13/model.pt
[ -f "${PRETRAINED}" ] || { echo "错误: 一轮 s4 起点 model.pt 不存在 ${PRETRAINED}"; exit 1; }
WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface
exec bash "${WORKDIR}/scripts/train/four_stage.sh"
