#!/usr/bin/env bash
# 分层 PFC (class_strata) 的测试入口 (card8_2): 带好环境跑 scripts/train/test_stratified_pfc.py. 第 1~6 项只用 CPU,
# 第 7 项 (两张卡的 NCCL 短检查, 各占约 1 GB 显存、十几秒) 只在显卡空闲时跑, 不想跑给 NCCL_GPUS=0.
# 用法: bash scripts/train/run_test_stratified.sh [改前的 partial_fc.py]     默认取 _orig_261207/ 里的改前副本
# 结尾打印 STRAT_TEST_RC=<退出码> (0 = 全部通过); 跳板机会吞退出码, 以这一行为准.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORIG="${1:-${WS}/_orig_261207/classifiers/partial_fc/partial_fc.py}"
ENVPREFIX=/root/anaconda3/envs/cvlface
NCCL_GPUS="${NCCL_GPUS-0,1}"
export CUDA_VISIBLE_DEVICES=""
export CUDA_HOME="${ENVPREFIX}"
export PATH="${ENVPREFIX}/bin:$PATH"
export LD_LIBRARY_PATH="${ENVPREFIX}/lib:${LD_LIBRARY_PATH:-}"   # scipy libstdc++ 冲突
cd "${WS}" || exit 1
[ -f "${ORIG}" ] || { echo "STRAT_TEST_RC=127 (pre-change file not found: ${ORIG})"; exit 127; }
NCCL_ARG=()
if [ -n "${NCCL_GPUS}" ] && [ "${NCCL_GPUS}" != 0 ] \
   && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q '[0-9]'; then
    export CUDA_VISIBLE_DEVICES="${NCCL_GPUS}"
    NCCL_ARG=(--nccl "$(( $(printf '%s' "${NCCL_GPUS}" | tr -cd ',' | wc -c) + 1 ))")
else
    echo "[7] nccl check skipped (NCCL_GPUS=${NCCL_GPUS} or a GPU is in use)"
fi
T0=$(date +%s)
"${ENVPREFIX}/bin/python" scripts/train/test_stratified_pfc.py --orig "${ORIG}" ${NCCL_ARG[@]+"${NCCL_ARG[@]}"}
rc=$?
echo "STRAT_TEST_RC=${rc} ($(( $(date +%s) - T0 )) s)"
exit "${rc}"
