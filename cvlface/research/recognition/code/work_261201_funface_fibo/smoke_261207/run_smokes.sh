#!/usr/bin/env bash
# 分层采样的冒烟链 (2026-12-07, card8_2, 8 卡依次跑; 每一段都用 scripts/train/smoke_v4.sh, 一次性产物跑完即删):
#   A 旧代码 + 原配置: 旧工作区 work_261201_funface 里的代码 (本工作区的 smoke 脚本只是驱动)   s1 100 步 -> 改前的 loss 轨迹
#   B 新代码 + 原配置 (不分层)                                                          s1 100 步 -> 应与 A 逐点相同
#   C 新代码 + 分层配置 (34t+glint 0.4 / fibo 0.04)                                      s1 100 步 -> 抽到的类数、loss 在降
#   D 分层配置                                                                          s2 3x100 步 -> 跑通、显存、速度
#   E 分层配置                                                                          s4 3x100 步 -> 同上
# 用法 (工作区根目录): nohup bash smoke_261207/run_smokes.sh > smoke_261207/chain.out 2>&1 &
#   只跑其中几段: SEGMENTS="B C D E" bash smoke_261207/run_smokes.sh
# 每段结束往 smoke_261207/chain.log 写一行 SMOKE_<段>_RC=<fabric 的退出码>, 任何一段不为 0 就停; 全部通过写 SMOKE_CHAIN_DONE.
# A 段会在旧工作区的代码目录里跑, 训练日志目录落在 experiments/work_261201_funface/smoke_v4_s1_sample40_<时间>_N.
# 段之间不留空档: 上一段一结束就起下一段. 比较轨迹看 smoke_261207/compare.sh.
set -u
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLDWS=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface
LOGS="${WS}/smoke_261207/logs"
OLD=configs/partial_fc_subcenter_k3_sample40.yaml
NEW=configs/partial_fc_subcenter_k3_strat_fibo04.yaml
SEGMENTS="${SEGMENTS-A B C D E}"
[ "${SEGMENTS}" = "A B C D E" ] && rm -f "${WS}/smoke_261207/chain.log"
mkdir -p "${LOGS}"
export SMOKE_LOG_DIR="${LOGS}"
run() {    # run <段> <代码所在工作区> <分类器配置> <阶段> <每轮步数>
    local name=$1 ws=$2 cfg=$3 stage=$4 n=$5 rc
    echo "[chain] $(date '+%F %T') start ${name}: code=$(basename "${ws}") classifiers=${cfg} stage=${stage} batches=${n}"
    WORKDIR="${ws}" CLS_CFG="${cfg}" bash "${WS}/scripts/train/smoke_v4.sh" "${stage}" "${n}" > "${LOGS}/${name}.out" 2>&1
    rc=$(grep -a -oE "fabric exit code: [0-9]+" "${LOGS}/${name}.out" | head -n 1 | grep -oE "[0-9]+")
    rc=${rc:-99}                      # 99 = 日志里没有退出码那一行 (脚本自己没跑完)
    echo "[chain] $(date '+%F %T') SMOKE_${name}_RC=${rc}"
    echo "SMOKE_${name}_RC=${rc}" >> "${WS}/smoke_261207/chain.log"
    [ "${rc}" = 0 ] || { echo "[chain] stopped: ${name} ended with ${rc}"; echo "SMOKE_CHAIN_STOPPED" >> "${WS}/smoke_261207/chain.log"; exit 1; }
}
for seg in ${SEGMENTS}; do
    case "${seg}" in
        A) run A_oldcode_oldcfg_s1 "${OLDWS}" "${OLD}" s1 100 ;;
        B) run B_newcode_oldcfg_s1 "${WS}" "${OLD}" s1 100 ;;
        C) run C_newcode_newcfg_s1 "${WS}" "${NEW}" s1 100 ;;
        D) run D_newcfg_s2 "${WS}" "${NEW}" s2 100 ;;
        E) run E_newcfg_s4 "${WS}" "${NEW}" s4 100 ;;
        *) echo "[chain] unknown segment ${seg}"; exit 2 ;;
    esac
done
echo "[chain] $(date '+%F %T') done"
echo "SMOKE_CHAIN_DONE" >> "${WS}/smoke_261207/chain.log"
