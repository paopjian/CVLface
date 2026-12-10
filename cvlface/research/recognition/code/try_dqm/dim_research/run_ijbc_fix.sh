#!/bin/bash
# ijbc001 修复重算: 两战役全 epoch ijbc 基准 x {none,pca384,pca256} + e14 proj384, 然后重建受影响 wandb runs
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log(){ echo "[$(date '+%F %T')] $*"; }

for CAMPAIGN in long noglint; do
    S4=/data2/zkj-data/train_output/subcenter_261113_${CAMPAIGN}_s4_full_11-14_0/checkpoints_every_epoch
    log "[${CAMPAIGN}] ijbc 重算 e0-14 x none/pca384/pca256"
    ${PY} dim_research/sweep_campaign.py --campaign "${CAMPAIGN}" --s4_dir "${S4}" \
        --transforms_dir "dim_research/transforms_${CAMPAIGN}" --epochs 0,14 \
        --tfs none,pca384,pca256 --benches ijbc --ignore_done || exit 1
    log "[${CAMPAIGN}] ijbc 重算 e14 proj384"
    ${PY} dim_research/sweep_campaign.py --campaign "${CAMPAIGN}" --s4_dir "${S4}" \
        --transforms_dir "dim_research/transforms_${CAMPAIGN}" --epochs 14,14 \
        --tfs proj384 --benches ijbc --ignore_done || exit 1
done
log "ijbc 重算完成, 校验 001 键:"
for f in long_s4_e14_ijbc_none long_s4_e14_ijbc_pca384 noglint_s4_e14_ijbc_pca256 long_s4_e14_ijbc_proj384; do
    ${PY} -c "import json; d=json.load(open('dim_research/results/${f}.json')); print('${f}', '001@1e-4 =', round(d.get('001_tpir_at_far_0.0001', -1), 2))"
done
log "==== IJBC FIX DONE ===="
