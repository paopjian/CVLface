#!/usr/bin/env bash
# 在 3 张卡上并行跑 verify_strat_gpu.py 的三种卡 (real = 0~2 卡只有 34t+glint / mixed = 3 卡两段都有 / fibo = 4~7 卡只有
# fibo), 日志 gpu_speed/verify_strat_<kind>.log, 结尾打印 VERIFY_RC (0 = 三种都 PASS). 用哪三张卡用 GPUS="0 1 2" 改.
# card8_2: bash gpu_speed/run_verify_strat.sh        (只占 3 张卡, 各约 15 GB 显存, 几分钟)
set -u
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENVPREFIX=/root/anaconda3/envs/cvlface
export CUDA_HOME="${ENVPREFIX}"
export PATH="${ENVPREFIX}/bin:$PATH"
export LD_LIBRARY_PATH="${ENVPREFIX}/lib:${LD_LIBRARY_PATH:-}"
cd "${WS}" || exit 1
read -r -a gpus <<< "${GPUS:-0 1 2}"
kinds=(real mixed fibo)
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" "${ENVPREFIX}/bin/python" gpu_speed/verify_strat_gpu.py --kind "${kinds[$i]}" \
        > "gpu_speed/verify_strat_${kinds[$i]}.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in "${kinds[@]}"; do
    grep -a -E "^host=|^\[shape|^  A |^  B |^RESULT|Error|Traceback|pfc_strata\] step 1 " "gpu_speed/verify_strat_${k}.log" | cut -c1-520
done
echo "VERIFY_RC=${rc}"
