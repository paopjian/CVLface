#!/usr/bin/env bash
# funface 一轮四阶段 + 分类器分层采样 (2026-12-07) — work_261201_funface_fibo / card8_2
#   = four_stage.sh + METHOD=funface_fibo: 与 funface_261201 (带五点模糊的一轮) 只差分类器配置一个文件 ——
#   PFC 抽负类时 34t+glint 的类采样率 0.4 (不变), fibo 的类 0.04 (原来 0.4); 起点、数据 (train_rec_v4)、
#   FunFace 损失、增强、阶段参数全部相同.
#   战役前缀 funface_261207_fibo, 日志 ${SAVE_ROOT}/shell_logs/four_stage_funface_261207_fibo_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_fibo_card8_2.sh 启动, 训完自动接 test 评估): bash scripts/train/four_stage_funface_fibo.sh
set -u
export METHOD=funface_fibo
export CAMPAIGN="${CAMPAIGN:-funface_261207_fibo}"
exec bash /root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface_fibo/scripts/train/four_stage.sh
