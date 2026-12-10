#!/usr/bin/env bash
# subcenter 二轮微调 (ft2) — work_261201_subcenter / card8 (2026-12-02)
#   与一轮完全相同的四阶段 (s1 5 / s2 15 / s3 5 / s4 15 epoch, 无早停)、同一份 train_rec_v4 与五点模糊增强,
#   只是 backbone 的起点换成一轮 s4 里加权分最高的 checkpoint (epoch:11, test 加权 78.922; epoch:13 为 78.914、
#   epoch:14 为 78.834), 分类器在 s1 重新训练. 战役前缀 subcenter_261201_ft2, 日志 ${SAVE_ROOT}/shell_logs/four_stage_subcenter_261201_ft2_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_subft2.sh 启动, 训完自动接 test 评估): bash scripts/train/four_stage_subcenter_ft2.sh
set -u
export METHOD=subcenter
export CAMPAIGN=subcenter_261201_ft2
export PRETRAINED=/data2/zkj-data/train_output/subcenter_261201_s4_full_11-29_0/checkpoints_every_epoch/epoch:11/model.pt
[ -f "${PRETRAINED}" ] || { echo "错误: 一轮 s4 起点 model.pt 不存在 ${PRETRAINED}"; exit 1; }
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter
exec bash "${WORKDIR}/scripts/train/four_stage.sh"
