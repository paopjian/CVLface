#!/usr/bin/env bash
# subcenter 一轮四阶段, PFC 采样率 0.1 的对照 (2026-12-08) — work_261201_subcenter / card8
#   = four_stage_noblur_pfc10.sh (相对 four_stage_noblur.sh 只改两处非注释行: 默认战役前缀 subcenter_261208_pfc10、
#   subcenter 分支分类器配置换成 partial_fc_subcenter_k3_sample10.yaml 即 sample_rate 0.1, K=3 不变);
#   起点 (WebFace12M 预训练)、数据 (train_rec_v4)、不模糊增强、阶段参数与 subcenter_261204_noblur 完全相同。
#   战役前缀 subcenter_261208_pfc10, 日志 ${SAVE_ROOT}/shell_logs/four_stage_subcenter_261208_pfc10_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_pfc10_card8.sh 启动, 训完自动接 test 评估): bash scripts/train/four_stage_subcenter_pfc10.sh
set -u
export METHOD=subcenter
export CAMPAIGN=subcenter_261208_pfc10
exec bash /root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter/scripts/train/four_stage_noblur_pfc10.sh
