#!/usr/bin/env bash
# Launch the stratified-sampling funface training on card8_2 inside tmux session train_261207_fibo_fun: the funface four
# stages from the WebFace12M-pretrained start with the same recipe as funface_261201 (five-point blur on), except that PFC
# samples the fibo classes with rate 0.04 instead of 0.4 (34t+glint classes stay at 0.4). When the stages finish with rc=0
# the same session evaluates every s4 epoch (wandb work_261201_test, run funface_261207_fibo_final).  The shell stays open
# afterwards.   card8_2: bash /root/zhaokj/gpu_speed/launch_fibo_card8_2.sh
# (written 2026-12-07; the free-space guard can be bypassed with LAUNCH_SKIP_DISK_CHECK=1)
# DRY_RUN=1 = do every check and print the summary, but do not launch.
set -u
WS=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface_fibo
OLDWS=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261201_funface
SESSION=train_261207_fibo_fun
CAMP=funface_261207_fibo
SAVE=/data1/dataset_260918/train_output
STRAT_NAME=partial_fc_subcenter_k3_strat_fibo04.yaml
STRAT_FILE="${WS}/classifiers/configs/${STRAT_NAME}"
touch /root/zhaokj/gpu_speed/.launch_marker
if [ ! -d /root/anaconda3/envs/cvlface ]; then echo "REFUSING: this is not card8_2"; exit 1; fi
[ -d "${WS}" ] || { echo "REFUSING: workspace ${WS} does not exist"; exit 1; }
if ls -d "${SAVE}"/${CAMP}_* >/dev/null 2>&1; then echo "REFUSING: campaign directories already exist:"; ls -d "${SAVE}"/${CAMP}_*; exit 1; fi
if ls -d "${WS}"/../../experiments/work_261201_funface_fibo/${CAMP}_* >/dev/null 2>&1; then echo "REFUSING: experiment output directories already exist"; exit 1; fi
if tmux has-session -t "${SESSION}" 2>/dev/null; then echo "tmux session ${SESSION} already exists - not launching"; exit 1; fi
if ps -eo cmd | grep -E "train_opt\.py|eval_all_trt|scripts/train/(four_stage|smoke_v4|s4_)" | grep -v -E "grep|tmux new-session" | grep -q .; then echo "REFUSING: training or evaluation processes are running:"; ps -eo pid,etime,cmd | grep -E "train_opt\.py|eval_all_trt|scripts/train/(four_stage|smoke_v4|s4_)" | grep -v -E "grep|tmux new-session" | cut -c1-150; exit 1; fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then echo "REFUSING: GPUs are in use:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; exit 1; fi
# 40 epoch x about 10G (K=3 x 1,490,256 classes x 512, one classifier checkpoint per epoch)
AVAIL_GB=$(df -BG --output=avail "${SAVE}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 420 ]; then
    if [ "${LAUNCH_SKIP_DISK_CHECK:-0}" = 1 ]; then echo "WARNING: ${SAVE} has only ${AVAIL_GB}G free and the check is bypassed (LAUNCH_SKIP_DISK_CHECK=1); the run stops writing when the disk is full"; else echo "REFUSING: ${SAVE} has only ${AVAIL_GB}G free (40 epochs need about 400G); free space or set LAUNCH_SKIP_DISK_CHECK=1"; exit 1; fi
fi
for f in four_stage.sh four_stage_funface_fibo.sh smoke_v4.sh; do bash -n "${WS}/scripts/train/${f}" || { echo "REFUSING: syntax error in ${f}"; exit 1; }; done
bash -n /root/zhaokj/gpu_speed/launch_test_eval.sh || { echo "REFUSING: syntax error in launch_test_eval.sh"; exit 1; }
# the workspace must be the funface workspace plus exactly the intended changes
[ -f "${STRAT_FILE}" ] || { echo "REFUSING: ${STRAT_FILE} missing"; exit 1; }
# ... whose strata are: classes below 719,262 at 0.4 (top-level sample_rate and the first stratum), the rest at 0.04
grep -q '^  - max_label: 719262$' "${STRAT_FILE}" && [ "$(grep -c 'sample_rate: 0.4$' "${STRAT_FILE}")" = 2 ] && [ "$(grep -c '^  - sample_rate: 0.04$' "${STRAT_FILE}")" = 1 ] || { echo "REFUSING: ${STRAT_NAME} is not the 0.4 / 0.04 split at class 719262"; exit 1; }
[ "$(grep -v '^[[:space:]]*#' "${WS}/scripts/train/four_stage.sh" | grep -c "classifiers=configs/${STRAT_NAME}")" = 1 ] || { echo "REFUSING: four_stage.sh does not select configs/${STRAT_NAME} in exactly one place"; exit 1; }
grep -q 'slackedface|funface_fibo) ;;' "${WS}/scripts/train/four_stage.sh" || { echo "REFUSING: METHOD funface_fibo is not in the whitelist of four_stage.sh"; exit 1; }
grep -qF "WORKDIR=\"\${WORKDIR:-${WS}}\"" "${WS}/scripts/train/four_stage.sh" || { echo "REFUSING: WORKDIR of four_stage.sh is not ${WS}"; exit 1; }
[ "$(grep -v '^[[:space:]]*#' "${WS}/scripts/train/four_stage.sh" | grep -c 'data_augs=configs/lm5_blur_gridsample_v2_numpy.yaml')" = 2 ] || { echo "REFUSING: expected the five-point blur augmentation in the s2 and s4 stages"; exit 1; }
grep -q 'export METHOD=funface_fibo' "${WS}/scripts/train/four_stage_funface_fibo.sh" && grep -q "CAMPAIGN:-${CAMP}" "${WS}/scripts/train/four_stage_funface_fibo.sh" || { echo "REFUSING: four_stage_funface_fibo.sh does not set METHOD=funface_fibo and campaign ${CAMP}"; exit 1; }
# the classifier code in the workspace must carry the stratified sampler
grep -q '_plan_class_strata' "${WS}/classifiers/partial_fc/partial_fc.py" && grep -qF "class_strata=getattr(classifier_cfg, 'class_strata', None)" "${WS}/classifiers/partial_fc/__init__.py" || { echo "REFUSING: the classifier code in the workspace has no stratified sampler"; exit 1; }
[ -f "${WS}/_orig_261207/classifiers/partial_fc/partial_fc.py" ] || { echo "REFUSING: pre-change copy _orig_261207/ missing"; exit 1; }
echo "--- what differs from the funface workspace (non-comment lines of scripts/train/four_stage.sh):"
diff "${OLDWS}/scripts/train/four_stage.sh" "${WS}/scripts/train/four_stage.sh" | grep -E "^[<>]" | grep -v -E "^[<>] #" | cut -c1-150
echo "--- classifier code differs from the pre-change copy in $(diff "${WS}/_orig_261207/classifiers/partial_fc/partial_fc.py" "${WS}/classifiers/partial_fc/partial_fc.py" | grep -c '^[<>]') lines; config ${STRAT_NAME}:"
grep -v '^[[:space:]]*#' "${STRAT_FILE}"
CMD="bash scripts/train/four_stage_funface_fibo.sh; rc=\$?; echo \"[launcher] four_stage_funface_fibo.sh exited rc=\$rc at \$(date '+%F %T')\"; if [ \"\$rc\" = 0 ]; then S4=\$(ls -d ${SAVE}/${CAMP}_s4_full_* 2>/dev/null | tail -1); if [ -n \"\$S4\" ]; then IGNORE_NO_AUTO_EVAL=1 S4=\"\$S4\" NAME=${CAMP}_final SESSION=test_261207_fibo_fun bash /root/zhaokj/gpu_speed/launch_test_eval.sh 120 all; echo \"[launcher] test evaluation chain returned at \$(date '+%F %T')\"; else echo '[launcher] s4 checkpoint directory not found, test evaluation not started'; fi; else echo '[launcher] training ended with an error, test evaluation not started'; fi; exec bash"
printf '%s\n' "${CMD}" | bash -n || { echo "REFUSING: syntax error in the tmux command"; exit 1; }
if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: every check passed, not launching (free on ${SAVE}: ${AVAIL_GB}G)"; exit 0; fi
tmux new-session -d -s "${SESSION}" -c "${WS}" "${CMD}"
echo "TRAIN_LAUNCHED session=${SESSION} campaign=${CAMP} at $(date '+%F %T')" | tee -a "${SAVE}/shell_logs/chain_status.log"
sleep 45
tmux capture-pane -p -t "${SESSION}" | grep -v "^$" | grep -a -E "Loaded pretrained|All keys matched|Traceback|Error|REFUSING|pfc_strata" | sed -E 's#/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/#…/#' | sort | uniq -c | cut -c1-160 | head -n 6
