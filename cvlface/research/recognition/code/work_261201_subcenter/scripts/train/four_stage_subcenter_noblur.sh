#!/usr/bin/env bash
# subcenter 一轮四阶段, 不做五点模糊的对照 (2026-12-04) — work_261201_subcenter / card8
#   = four_stage_noblur.sh (four_stage.sh 只把 s2 / s4 的增强换回 gridsample_v2_numpy.yaml, 不接五点模糊) + METHOD=subcenter;
#   起点 (WebFace12M 预训练)、数据 (train_rec_v4)、阶段参数与带五点模糊的一轮 subcenter_261201 完全相同。
#   战役前缀 subcenter_261204_noblur, 日志 ${SAVE_ROOT}/shell_logs/four_stage_subcenter_261204_noblur_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_noblur_card8.sh 启动, 训完自动接 test 评估): bash scripts/train/four_stage_subcenter_noblur.sh
set -u
export METHOD=subcenter
export CAMPAIGN=subcenter_261204_noblur
exec bash /root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter/scripts/train/four_stage_noblur.sh
