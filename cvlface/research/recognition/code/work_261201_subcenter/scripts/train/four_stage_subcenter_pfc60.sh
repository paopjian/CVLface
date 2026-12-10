#!/usr/bin/env bash
# subcenter PFC 采样率 0.6 探针, 只跑 s1+s2 (2026-12-08) — work_261201_subcenter / card8
#   = four_stage_noblur_pfc60.sh (相对 four_stage_noblur.sh: 默认战役前缀 subcenter_261208_pfc60、
#   分类器配置 partial_fc_subcenter_k3_sample60.yaml 即 sample_rate 0.6, K=3 不变、s3/s4 删除 s2 完即停);
#   起点 (WebFace12M)、数据 (train_rec_v4)、不模糊增强、s1/s2 参数与 subcenter_261204_noblur 完全相同。
#   战役前缀 subcenter_261208_pfc60, 日志 ${SAVE_ROOT}/shell_logs/four_stage_subcenter_261208_pfc60_*.log
#   用法 (放 tmux, 由 /root/zhaokj/gpu_speed/launch_pfc60_card8_s2.sh 启动): bash scripts/train/four_stage_subcenter_pfc60.sh
set -u
export METHOD=subcenter
export CAMPAIGN=subcenter_261208_pfc60
exec bash /root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261201_subcenter/scripts/train/four_stage_noblur_pfc60.sh
