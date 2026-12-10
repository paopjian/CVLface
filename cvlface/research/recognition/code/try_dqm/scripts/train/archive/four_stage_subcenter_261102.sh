#!/usr/bin/env bash
################################################################################
# 四阶段微调训练 — SubCenter 变体, train_v6 新数据集 (work_261102_subcenter)
#
# 【实验目的】在数据集构建 v3 定版的 train_v6 上重跑一轮完整四阶段 SubCenter
#   训练 (起点 = adaface_ir101_webface12m, 与 subcenter_260922 基线战役同配方),
#   验证新数据集 (剔 enhance + 新增 fibo 9 视图) 本身的收益:
#     - 旧战役: subcenter_260922 (旧 train_rec, 823,875 类 / 38.8M 图)
#     - 本战役: subcenter_261102 (train_rec_v2, 804,262 类 / 37.69M 图)
#   数据说明: /root/zhaokj/cv_datapipe6/6.数据集构建/数据集构建v3.md
#   (旧战役脚本在 ../work_260922_subcenter 原样保留, 本工作区由其复制而来)
#
# 【服务器环境 — 本脚本仅适配此机器, 换机器必改下面三处路径】
#   服务器:   star (192.168.2.100, 7x RTX 4090, GPU7 故障禁用)
#   cvlface:  /root/miniconda3/envs/cvlface (torch 2.12+cu126, python 3.12)
#   必改三处: ① 本节 export 的环境路径 ② COMMON 里 trainers.external_eval_fabric_bin
#             覆盖值 (default.yaml 当前是对面 qingsi 机的值, 本脚本显式覆盖回本机)
#             ③ WORKDIR/PRETRAINED/SAVE_ROOT 等绝对路径
#   对照:     qingsi 机 (192.168.2.103, 8 卡) 的环境在 /root/anaconda3/envs/cvlface,
#             两台机器路径不可混用。
#
# 相对 work_260922_subcenter 的 four_stage_subcenter_ft2.sh (脚本基底) 的差异:
#   - 数据集换 train_rec_v2 (train_v6): 804,262 类 / 37,690,328 图,
#     dataset=configs/dataset_261102_train.yaml (data_root=/data1/dataset_0918/rec)
#   - epoch 末验证集新增 fibo_val_rec_v1 (5,000 类 / 45,000 图),
#     evaluations=configs/val_261102.yaml; 最终测试评估走 test_261102.yaml
#     (新增 fibo_test_rec_v1, 10,000 类 / 90,000 图), 指标名 work_261102_fibo_*
#   - PRETRAINED 用回 adaface_ir101_webface12m (一轮全新训练, 非 ft2 的
#     s4_0922_sub 二轮起点), 与旧基线战役同一起点保证 A/B 可比
#   - 无早停 / done 看门狗 / wandb 本地代理 / SAVE_ROOT 放 /data2 等
#     工程改进全部沿用 ft2 骨架
#   - 注意: K=3 + sample_rate=0.40 使每卡激活中心行数 x3 (804,262x3 分片),
#     logit 显存/耗时高于 K=1 基线; 若 OOM 优先降 classifiers.sample_rate。
#
# 模型:   iResNet-101 (AdaFace, WebFace12M 预训练起点)
# 数据:   /data1/dataset_0918/rec/train_rec_v2 (RecordIO, 804,262 类, 37.7M 图)
# 输出:   /data2/zkj-data/train_output/<prefix>_MM-DD_N/checkpoints_every_epoch/epoch:N
#
# 阶段设计 (超参数同 subcenter_260922 基线一轮, 无早停):
#   s1  分类器训练, backbone 全冻结                  step  lr=0.008, 5  epoch
#   s2  body.36~48+output_layer 训练 + 分类器 0.1x lr  cos  lr=0.008, 15 epoch
#   s3  分类器训练, backbone 全冻结                  step  lr=0.006, 5  epoch
#   s4  全模型训练     + 分类器 0.1x lr              cos  lr=0.0004, 15 epoch (bs 128, 见 s4 注)
#
# 断点续传 (直接重跑本脚本即可, 幂等):
#   - 阶段内: 扫描该 prefix 的所有 run 目录, 取"全局最大完整 epoch"(pipeline.pt+
#     model.pt+classifier_rank$((NGPU-1)).pt 齐全, pipeline.pt 由 rank0 最后写入即完整性标记),
#     通过 trainers.resume 恢复 model/classifier/optimizer/scheduler, 从 epoch+1 继续。
#   - 阶段间: s2/s3/s4 自动读取上一阶段最后一个 epoch
#     (models.start_from=上阶段/model.pt 加载 backbone, pefts.classifier_ckpt_dir
#     加载分类器; 优化器/调度器按新阶段重置)。
#   - 分类器断点/衔接均要求全程 K=3 (804262x3 分片), 勿与 K=1 或 823875x3
#     campaign 的 checkpoint 目录混用 (world_size 相同时形状校验会直接报错拦截)。
#
# 用法:  bash scripts/train/four_stage_subcenter_261102.sh  (放 tmux 里, 见文件尾)
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件 (tee 同时输出到终端)
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
CAMPAIGN="subcenter_261102"      # 本次战役前缀; 换超参数开新战役时改它, 避免误续旧目录
NGPU=7                         # GPU 数 (分类器 partial_fc 按 rank 分片, 中途不可改; GPU7 故障禁用)
MAX_RETRY=3                    # 阶段内连续无进展的最大重试次数
WORKDIR=/root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261102_subcenter
# checkpoint 输出根 (/data1 剩余空间装不下本战役 ~230G, 挪 /data2; 数据/评估集仍读 /data1)
SAVE_ROOT=/data2/zkj-data/train_output
# 起点模型: 与 subcenter_260922 基线战役相同 (一轮全新训练)
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
# 数据根: train_v6 全套 rec (训练 train_rec_v2 + fibo 测试/评估 + 主三源 val/test)
DATA_ROOT=/data1/dataset_0918/rec

# ----------------------------- 环境 (star 192.168.2.100) -----------------------------
# 注: 本机 cvlface 环境在 miniconda3 下; /root/anaconda3/envs/cvlface 是另一台
# 8 卡机的路径, 不可混用 (见文件头【服务器环境】)。
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export CUDA_HOME=/root/miniconda3/envs/cvlface
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/miniconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
# 无早停 (train_opt.py 2026-11-03 补丁: TRAIN_EARLY_STOP=0 -> patience 置 1e9)
export TRAIN_EARLY_STOP=0
# wandb 走本地代理 (非交互 shell 不加载 .bashrc, 必须显式带, 否则 api.wandb.ai 403)
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8

# done 看门狗宽限期 (分钟): train_opt.py 打印 done 后超过此时长进程仍未退出,
# 视为 NCCL teardown 挂死, 杀进程树按正常结束处理
DONE_GRACE_MIN=10

LOGDIR="${SAVE_ROOT}/shell_logs"
mkdir -p "${SAVE_ROOT}" "${LOGDIR}"
cd "${WORKDIR}"

TS=$(date +%m%d_%H%M%S)
MASTER_LOG="${LOGDIR}/four_stage_${CAMPAIGN}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

# ----------------------------- 预检 -----------------------------
command -v fabric >/dev/null || { log "错误: fabric 不在 PATH (conda env cvlface?)"; exit 1; }
[ -f "${PRETRAINED}" ] || { log "错误: 预训练模型不存在 ${PRETRAINED}"; exit 1; }
for f in train_rec_v2/train.rec train_rec_v2/train.idx; do
    [ -f "${DATA_ROOT}/${f}" ] || { log "错误: 数据缺失 ${DATA_ROOT}/${f}"; exit 1; }
done
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 每 epoch ~5.7G (K=3 x 804,262 类分片, 参照 ft2 实测 5.8G),
# 全战役 40 epoch
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 240 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 240G (40 epoch x ~5.7G), 中途可能写满"
fi
# epoch 末验证集 (val_261102.yaml) + fibo 新增集
for d in val_34t val_enhance val_glint fibo_val_rec_v1 facerec_val/cplfw facerec_val/calfw \
         facerec_val/agedb_30 facerec_val/tinyface_aligned_pad_0.1; do
    [ -d "${DATA_ROOT}/${d}" ] || log "警告: 评估集目录缺失 ${DATA_ROOT}/${d}"
done

# ----------------------- 断点检测 -----------------------
# 用法: latest_complete <prefix>  ->  stdout: "<epoch> <ckpt_dir>"; 无则 "-1 "
latest_complete() {
    local best=-1 bdir="" root ed n
    for root in "${SAVE_ROOT}"/${1}_*/checkpoints_every_epoch; do
        [ -d "${root}" ] || continue
        for ed in "${root}"/epoch:*; do
            [ -f "${ed}/pipeline.pt" ] || continue                       # rank0 最后写, 完整性标记
            [ -f "${ed}/model.pt" ] || continue
            [ -f "${ed}/classifier_rank$((NGPU-1)).pt" ] || continue
            n="${ed##*:}"
            if (( n > best )); then best="${n}"; bdir="${ed}"; fi
        done
    done
    echo "${best} ${bdir}"
}

LAST_STAGE_DIR=""
# ----------------------- 阶段执行器 -----------------------
# 用法: run_stage <名> <prefix> <num_epoch> [hydra 覆盖参数...]
# 本战役无早停: 训练退出而未达 epoch 上限一律按异常处理 (重试/终止)。
run_stage() {
    local name=$1 prefix=$2 num_epoch=$3; shift 3
    local out epoch dir rc try=0 prev_epoch
    while :; do
        out=$(latest_complete "${prefix}")
        epoch=${out%% *}; dir=${out#* }
        if (( epoch >= num_epoch - 1 )); then
            log "[${name}] 已完成 (epoch:${epoch}), ckpt: ${dir}"
            LAST_STAGE_DIR="${dir}"
            return 0
        fi
        local resume=()
        if (( epoch >= 0 )); then
            resume=("trainers.resume=${dir}")
            log "[${name}] 从 epoch:${epoch} 断点续训: ${dir}"
        else
            log "[${name}] 全新开始 (目标 epoch:$((num_epoch-1)))"
        fi
        # 注意: train_opt.py 内部自建 DDPStrategy, CLI 不能再传 --strategy (会冲突报错)
        # done 看门狗: train_opt.py 打印 done 后仅剩 fabric/NCCL 退出清理, 偶发
        # destroy_process_group 跨 rank 挂死 (2026-10-28 ohem s2 epoch17 实测)。
        # done 出现后 DONE_GRACE_MIN 分钟仍未退出则杀树按正常结束处理 ——
        # checkpoint 在 done 前已全部落盘。
        local fab_log="${LOGDIR}/${name}_${TS}.log"
        fabric run --devices=${NGPU} --precision="bf16-mixed" \
            train_opt.py \
            trainers.prefix="${prefix}" trainers.num_gpu=${NGPU} \
            "$@" "${resume[@]}" \
            2>&1 | tee -a "${fab_log}" &
        local pipe_pid=$! done_min=0
        rc=""
        while kill -0 "${pipe_pid}" 2>/dev/null; do
            sleep 60
            if tail -n 5 "${fab_log}" | grep -q "^done$"; then
                done_min=$((done_min + 1))
                if (( done_min >= DONE_GRACE_MIN )); then
                    log "[${name}] 已打印 done 但 ${DONE_GRACE_MIN} 分钟未退出 (NCCL teardown 挂起), 清理进程树按正常结束处理"
                    pkill -TERM -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                    sleep 20
                    pkill -KILL -f "train_opt.py trainers.prefix=${prefix}" 2>/dev/null
                    wait "${pipe_pid}" 2>/dev/null
                    rc=0
                    break
                fi
            else
                done_min=0
            fi
        done
        if [[ -z "${rc}" ]]; then
            wait "${pipe_pid}"; rc=$?
        fi
        if (( rc == 0 )); then
            out=$(latest_complete "${prefix}")
            epoch=${out%% *}; dir=${out#* }
            if (( epoch >= num_epoch - 1 )); then
                log "[${name}] 完成, ckpt: ${dir}"
                LAST_STAGE_DIR="${dir}"
                return 0
            fi
            log "[${name}] 正常退出但未达目标 epoch (最大 ${epoch} < ${num_epoch}, 本战役无早停, 判定为异常), 终止。"
            log "[${name}] 请查看 ${LOGDIR}/${name}_${TS}.log"
            exit 1
        fi
        # 非零退出: 有 epoch 进展则重置重试计数, 无进展则累计
        out=$(latest_complete "${prefix}"); epoch=${out%% *}
        if [ "${epoch}" -gt "${prev_epoch:--1}" ]; then
            try=0
        else
            try=$((try + 1))
        fi
        prev_epoch="${epoch}"
        if (( try >= MAX_RETRY )); then
            log "[${name}] 连续 ${try} 次无进展 (退出码 ${rc}), 终止。日志: ${LOGDIR}/${name}_${TS}.log"
            exit "${rc}"
        fi
        log "[${name}] 异常退出 (码 ${rc}, 重试 ${try}/${MAX_RETRY}), 30s 后自动续训"
        sleep 30
    done
}

# ----------------------- 公共参数 (四阶段一致) -----------------------
# epoch 末评估走外挂 TRT 单进程链路 (eval_all_trt_single: nvjpeg 解码 + TRT fp16
# + v7 匹配, 无 NCCL/fabric), 比进程内评估快数倍; 结果 JSON 回读后走同一套
# summary/best 逻辑, 指标键名一致 (如 work_261102_34t/tpir_at_far_1e-10)。
# 注意: TRT fp16 与进程内 torch bf16 评估存在可预期的小口径差, 跨阶段对比时以此解释。
# external_eval_fabric_bin 显式覆盖为本机 (miniconda3): default.yaml 里现存的是
# 对面 qingsi 机的 anaconda3 路径, 指错则每 epoch 评估 FileNotFoundError。
COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.external_eval=True
    trainers.external_eval_backend=trt
    trainers.external_eval_precision=fp16
    trainers.external_eval_fabric_bin=/root/miniconda3/envs/cvlface/bin/fabric
    models=iresnet/configs/v1_ir101.yaml
    dataset=configs/dataset_261102_train.yaml
    dataset.model_save_dir="${SAVE_ROOT}"
    classifiers=configs/partial_fc_subcenter_k3_sample40.yaml
    losses=configs/adaface.yaml
    evaluations=configs/val_261102.yaml
    trainers.skip_final_eval=True
)

log "==== 四阶段 SubCenter 训练 (train_v6) 启动 | campaign=${CAMPAIGN} | 起点=adaface_ir101_webface12m | K=3 sr=0.40 | 804,262 类 | 无早停 | ${NGPU} 卡 | 输出根: ${SAVE_ROOT} ===="

################################################################################
# s1: 分类器训练 (SubCenter K=3 随机初始化, backbone 全冻结, step 调度, 5 epoch)
################################################################################
run_stage s1 "${CAMPAIGN}_s1_cls" 5 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${PRETRAINED}" \
    models.freeze=True \
    data_augs=configs/basic_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
S1_DIR="${LAST_STAGE_DIR}"

################################################################################
# s2: body.36~48+output_layer 训练 + 分类器 0.1x lr 同步微调 (cosine, 15 epoch)
#     冻结段 BN 维持 eval, 解冻段 BN 随 train 更新 (train_opt.py 内建)
################################################################################
run_stage s2 "${CAMPAIGN}_s2_body36" 15 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S2_DIR="${LAST_STAGE_DIR}"

################################################################################
# s3: 分类器再训练 (backbone 全冻结, step 调度, 5 epoch), 承接 s2 后的 backbone
################################################################################
run_stage s3 "${CAMPAIGN}_s3_cls" 5 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${S2_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/freeze.yaml \
    pefts.classifier_ckpt_dir="${S2_DIR}" \
    optims=configs/step_sgd.yaml \
    optims.lr=0.006 optims.num_epoch=5 "optims.lr_milestones=[2,4]" \
    optims.momentum=0.9 optims.weight_decay=0.0001 \
    optims.lr_lambda=0.3 optims.max_grad_norm=5.0
S3_DIR="${LAST_STAGE_DIR}"

################################################################################
# s4: 全模型微调 + 分类器 0.1x lr 同步微调 (cosine, 15 epoch)
#     bs 128: 2026-09-24 OOM 教训 (提交 d66022d, K=3+sr0.4 下 bs256 全模型
#     backward 激活+logits 超 24G), lr 按线性缩放规则减半到 0.0004;
#     若仍 OOM: 叠加 classifiers.sample_rate=0.2 和/或
#     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。
################################################################################
run_stage s4 "${CAMPAIGN}_s4_full" 15 \
    trainers.batch_size=128 \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.0004 optims.num_epoch=15 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S4_DIR="${LAST_STAGE_DIR}"

log "==== 四阶段 SubCenter 训练 (train_v6) 全部完成 ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估 (含 fibo_test_rec_v1):"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name test_261102 \\"
log "      --ckpt_dir ${S4_DIR} --project_name work_261102_test --name ${CAMPAIGN}_final --timeout_minutes 90"
