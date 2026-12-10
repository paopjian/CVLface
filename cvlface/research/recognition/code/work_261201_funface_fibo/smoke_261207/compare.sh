#!/usr/bin/env bash
# 冒烟链的结果汇总 (card8_2): 各段退出码、A 对 B 的逐步记录是否一致、C/D/E 的分层实况与 loss 记录、速度和显存.
# 用法 (工作区根目录): bash smoke_261207/compare.sh      只读日志, 不占显卡
set -u
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="${WS}/smoke_261207/logs"
records() {    # records <段的输出文件> -> 去重后的 (epoch step batch lr loss) 记录
    tr '\r' '\n' < "${LOGS}/$1.out" | grep -a -oE "Epoch [0-9]+ \| Step [0-9]+ \| Batch [0-9]+ \| Speed [0-9]+ \| LR [0-9.]+ \| Loss [0-9.]+" \
        | awk '{print $2, $5, $8, $14, $17}' | sort -u -k1,1n -k2,2n
}
summary() {    # summary <段名> <该段训练日志文件名>
    local out="${LOGS}/$1.out" log="${LOGS}/$2"
    echo "  fabric: $(grep -a -oE 'fabric exit code: [0-9]+, [^(]*' "${out}" | head -n 1)"
    echo "  (epoch step batch lr loss), $(records "$1" | wc -l) distinct records: $(records "$1" | awk '{printf "s%s:%s ", $2, $5}')"
    echo "  speed img/s (all 8 GPUs): $(tr '\r' '\n' < "${out}" | grep -a -oE 'Batch (50|100|149|199|299) \| Speed [0-9]+' | sort -u | tr '\n' ';')"
    echo "  peak memory MiB: $(grep -a -A1 '显存峰值' "${out}" | tail -n 1 | sed -E 's/^ +//' | cut -c1-150)"
    echo "  pfc_strata lines: $(grep -a -c 'pfc_strata' "${log}" 2>/dev/null); first: $(grep -a -m1 'pfc_strata' "${log}" 2>/dev/null | cut -c1-330)"
    echo "  error lines: $(grep -a -c 'Traceback\|OutOfMemoryError\|CUDA error\|NCCL WARN' "${log}" 2>/dev/null)"
}
echo "--- chain.log:"; cat "${WS}/smoke_261207/chain.log" 2>/dev/null
echo "--- A (pre-change code, old config) vs B (new code, old config), s1:"
if [ -f "${LOGS}/A_oldcode_oldcfg_s1.out" ] && [ -f "${LOGS}/B_newcode_oldcfg_s1.out" ]; then
    records A_oldcode_oldcfg_s1 > /tmp/_cmp_A.txt; records B_newcode_oldcfg_s1 > /tmp/_cmp_B.txt
    if cmp -s /tmp/_cmp_A.txt /tmp/_cmp_B.txt; then echo "  STEP RECORDS IDENTICAL ($(wc -l < /tmp/_cmp_A.txt) records): $(awk '{printf "s%s:%s ", $2, $5}' /tmp/_cmp_A.txt)"; else echo "  STEP RECORDS DIFFER"; diff /tmp/_cmp_A.txt /tmp/_cmp_B.txt | head -10; fi
else echo "  (not both run)"; fi
for seg in C_newcode_newcfg_s1 D_newcfg_s2 E_newcfg_s4; do
    [ -f "${LOGS}/${seg}.out" ] || continue
    case "${seg}" in C*) l=smoke_v4_s1_strat_fibo04.log ;; D*) l=smoke_v4_s2_strat_fibo04.log ;; E*) l=smoke_v4_s4_strat_fibo04.log ;; esac
    echo "--- ${seg} (new code, stratified config):"; summary "${seg}" "${l}"
done
