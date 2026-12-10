#!/usr/bin/env bash
# funface 一轮四阶段, 不做五点模糊的对照 (2026-12-04) — work_261201_funface / card8_2
#   = four_stage_noblur.sh (four_stage.sh 只把 s2 / s4 的增强换回 gridsample_v2_numpy.yaml, 不接五点模糊) + METHOD=funface;
#   起点 (WebFace12M 预训练)、数据 (train_rec_v4)、阶段参数与带五点模糊的一轮 funface_261201 完全相同。
#   战役前缀 funface_261204_noblur, 日志 ${SAVE_ROOT}/shell_logs/four_stage_funface_261204_noblur_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_noblur_card8_2.sh 启动, 训完自动接 test 评估): bash scripts/train/four_stage_funface_noblur.sh
set -u
export METHOD=funface
export CAMPAIGN=funface_261204_noblur
exec bash /root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface/scripts/train/four_stage_noblur.sh
