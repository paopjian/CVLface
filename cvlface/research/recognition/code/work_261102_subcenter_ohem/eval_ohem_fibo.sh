#!/usr/bin/env bash
# subcenter_ohem_261102 s4 的 fibo_test 补评估 (16 epoch, 只评 fibo, 8 卡 TRT)
# 结果 JSON 落 /data2/zkj-data/260911_eval/ohem_fibo/fibo_ep{N}.json, 断点续跑幂等
set -uo pipefail
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export CUDA_HOME=/root/anaconda3/envs/cvlface
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
export WANDB_MODE=disabled

cd /root/zhaokj/CVLface/cvlface/research/recognition/code/work_261102_subcenter_ohem
CKPT=/data1/dataset_260918/train_output/subcenter_ohem_261102_s4_full_11-09_0/checkpoints_every_epoch
OUT=/data2/zkj-data/260911_eval/ohem_fibo
mkdir -p "${OUT}"
LOG="${OUT}/eval_ohem_fibo.log"
exec > >(tee -a "${LOG}") 2>&1

for e in $(seq 0 15); do
    d="${CKPT}/epoch:${e}"
    r="${OUT}/fibo_ep${e}.json"
    [ -f "${r}" ] && { echo "[skip] ep${e} 已完成"; continue; }
    [ -f "${d}/model.pt" ] || { echo "[err] 缺 ${d}/model.pt"; exit 1; }
    echo "=== [$(date '+%F %T')] epoch:${e} ==="
    python eval_all_trt_single.py --num_gpu 8 --eval_config_name test_261102_fiboonly \
        --ckpt_path "${d}" --name "ohem_fibo_ep${e}" --precision fp16 \
        --result_path "${r}" --timing
done
echo ALL_DONE
