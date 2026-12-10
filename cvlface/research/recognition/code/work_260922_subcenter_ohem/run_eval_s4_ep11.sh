#!/bin/bash
# card8: 补跑 s4_subcenter_ohem 的 epoch:11 单 ckpt
# 目的: 原 run 当时默认五档且 stdout 未存档 -> 阈值丢失; 本次十档 + 日志落盘
# 用法: nohup bash run_eval_s4_ep11.sh > eval3_results/s4_subcenter_ohem_ep11.log 2>&1 &
cd /root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_260922_subcenter_ohem || exit 1
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export https_proxy=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export TRT_TARGET_FARS=1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12
/root/miniconda3/envs/cvlface/bin/python eval_all_trt_launcher.py \
  --num_gpu 7 \
  --eval_config_name test_20260922 \
  --ckpt_dir /data1/dataset_260918/train_output/subcenter_ohem_260922_s4_full_10-30_0/ckpt_only_ep11 \
  --project_name work_260922_test \
  --name s4_subcenter_ohem_ep11
rc=$?
if [ $rc -eq 0 ]; then touch eval3_results/s4_subcenter_ohem_ep11.DONE; else touch eval3_results/s4_subcenter_ohem_ep11.FAILED; fi
exit $rc
