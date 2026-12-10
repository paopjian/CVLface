#!/usr/bin/env bash
################################################################################
# 四阶段训练 — SubCenter + OHEM, train_v6 新数据集一轮战役 (work_261102_subcenter_ohem)
#
# 【本战役与 subcenter_ohem_260922 (二轮微调) 的区别】
#   - 数据: train_rec_v2 (train_v6 口径, 数据集构建 v3, 2026-11-06 定版):
#     剔除全部 enhance 源/id_enhance/纯 enhance 档, 新增 fibo 9 视图 85,000 类;
#     804,262 类 / 37,690,328 图 (旧 train_rec: 823,875 类 / 38.8M 图)
#   - 起点: adaface_ir101_webface12m 官方预训练 (一轮从头微调, 同 adaface_260922
#     战役起点; 不再是 s4_0922_sub —— 那是旧数据上的二轮产物, 换数据集必须重训)
#   - 每轮评估新增 fibo_val_rec_v1 (新增强类型的在域评估集); 最终测试配置
#     test_261102 相应新增 fibo_test_rec_v1
#
# 【服务器环境 — 本脚本仅适配 qingsi (card8_2, 192.168.2.103, 8x RTX 4090)】
#   cvlface:  /root/anaconda3/envs/cvlface (torch 2.12+cu126)
#   数据与训练输出都在 /data1/dataset_260918 (输出在 train_output/, 与历史战役同根;
#   2026-11-08 用户定案用 /data1, 启动时容量预检不足 240G 会告警)
#
# 配方与 four_stage_subcenter_ohem.sh (star 二轮) 一致:
#   - SubCenter K=3, sample_rate=0.40 + OHEM (ratio 0.7, 前 1000 step 从 1.0 退火,
#     全四阶段生效; ohem 计数器存分类器 ckpt, 跨阶段累计, 即 warmup 只在 s1 一次)
#   - 相对 four_stage_260922.sh (adaface_260922 一轮基线, 同起点): 分类器换
#     SubCenter+OHEM, s2/s4 轮次拉长 + 早停; 其余超参同源
#
# 模型:   iResNet-101 (基础 = adaface_ir101_webface12m 官方预训练)
# 数据:   /data1/dataset_260918/train_rec_v2 (RecordIO, 804,262 类, 37.69M 图)
# 输出:   /data1/dataset_260918/train_output/<prefix>_MM-DD_N/checkpoints_every_epoch/epoch:N
#
# 阶段设计 (s2/s4 训到无收益策略, 同 ohem 二轮):
#   s1  分类器训练 (K=3 随机初始化), backbone 全冻结   step  lr=0.008, 5  epoch
#   s2  body.36~48+output_layer 训练 + 分类器 0.1x lr  cos  lr=0.008, 30 epoch 上限
#   s3  分类器训练, backbone 全冻结                   step  lr=0.006, 5  epoch (不变)
#   s4  全模型训练     + 分类器 0.1x lr               cos  lr=0.0004, 16 epoch (bs 128, 见 s4 注)
# 轮次策略: s2 上限 30, 验证指标连续 10 epoch 无改进即早停 (train_opt.py 内建
#   patience=10); 早停时已练 >= 15 (EARLYSTOP_ACCEPT_MIN, 不低于一轮基线训练量)
#   则视为阶段完成并衔接下一阶段。s4 cap 16 (epoch 0..15)。s1/s3 不拉长: 分类器-only
#   阶段 backbone 冻结、验证走 embedding 不变, 指标无信号可早停, 拉长无法证伪。
#
# 断点续传 (直接重跑本脚本即可, 幂等):
#   - 阶段内: 扫描该 prefix 的所有 run 目录, 取"全局最大完整 epoch"(pipeline.pt+
#     model.pt+classifier_rank$((NGPU-1)).pt 齐全, pipeline.pt 由 rank0 最后写入即完整性标记),
#     通过 trainers.resume 恢复 model/classifier/optimizer/scheduler, 从 epoch+1 继续。
#     注意每次重启 fabric 会新建 run 目录 (日期+trial 命名), 旧目录保留, 属预期。
#   - 阶段间: s2/s3/s4 自动读取上一阶段最后一个 epoch
#     (models.start_from=上阶段/model.pt 加载 backbone, pefts.classifier_ckpt_dir
#     加载分类器; 优化器/调度器按新阶段重置)。
#   - 阶段完成判定: 存在完整 epoch:$(N-1)。早停等导致未达标时会中止并提示。
#   - 分类器断点/衔接均要求全程 K=3 (804262x3 分片), 勿与其他 num_classes /
#     world_size 的 checkpoint 目录混用 (形状校验会直接报错拦截)。
#
# 用法:  bash scripts/train/four_stage_subcenter_ohem_261102.sh   (放 tmux, 见文件尾)
# 日志:  ${SAVE_ROOT}/shell_logs/ 下每阶段一个文件 (tee 同时输出到终端)
################################################################################
set -uo pipefail

# ----------------------------- 可调参数 -----------------------------
CAMPAIGN="subcenter_ohem_261102"     # 本次战役前缀; 换超参数开新战役时改它, 避免误续旧目录
NGPU=8                         # GPU 数 (分类器 partial_fc 按 rank 分片, 中途不可改)
MAX_RETRY=3                    # 阶段内连续无进展的最大重试次数
# 早停被接受为"阶段完成"的最少 epoch 数 (= 一轮基线 s2 轮次)。
# 训练策略 (同二轮): 只要不明显掉点就训到完全没收益 —— 验证指标连续 patience=10
# epoch 无改进时早停收工, 但训练量不得低于一轮基线。
EARLYSTOP_ACCEPT_MIN=15
# done 看门狗宽限期 (分钟): train_opt.py 打印 done 后超过此时长进程仍未退出,
# 视为 NCCL teardown 挂死, 杀进程树按正常结束处理
DONE_GRACE_MIN=10
WORKDIR=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261102_subcenter_ohem
SAVE_ROOT=/data1/dataset_260918/train_output
# 基础模型: AdaFace IR101 WebFace12M 官方预训练 (一轮战役起点, 同 adaface_260922)
PRETRAINED=/root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt
TRAIN_REC=train_rec_v2          # train_v6 数据 (804,262 类); 旧 train_rec (823,875) 勿混

# ----------------------------- 环境 (qingsi 192.168.2.103, 8 卡) -----------------------------
# 注: 本机 cvlface 环境在 anaconda3 下; star 机的 /root/miniconda3/envs/cvlface
# 路径在本机不存在, 不可混用 (default.yaml 里 external_eval_fabric_bin 是 star 值,
# COMMON 已显式覆盖回本机)。
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_HOME=/root/anaconda3/envs/cvlface
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}   # scipy libstdc++ 冲突
export DECODE_BACKEND=turbojpeg
# wandb 走本地代理 (非交互 shell 不加载 .bashrc, 必须显式带, 否则 api.wandb.ai 403)
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8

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
for f in "${TRAIN_REC}/train.rec" "${TRAIN_REC}/train.idx" "${TRAIN_REC}/train.tsv"; do
    [ -f "/data1/dataset_260918/${f}" ] || { log "错误: 数据缺失 /data1/dataset_260918/${f}"; exit 1; }
done
NGPU_REAL=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NGPU_REAL}" -lt "${NGPU}" ]; then
    log "错误: 仅可见 ${NGPU_REAL} 卡, 需要 ${NGPU}"; exit 1
fi
# 输出盘容量预检: 每 epoch ~5.8G, 全战役 40+ epoch
AVAIL_GB=$(df -BG --output=avail "${SAVE_ROOT}" | tail -1 | tr -dc '0-9')
if [ "${AVAIL_GB}" -lt 240 ]; then
    log "警告: ${SAVE_ROOT} 仅剩 ${AVAIL_GB}G < 240G (40 epoch x 5.8G), 中途可能写满"
fi
for d in val_34t val_enhance val_glint fibo_val_rec_v1 facerec_val/cplfw facerec_val/calfw \
         facerec_val/agedb_30 facerec_val/tinyface_aligned_pad_0.1; do
    [ -d "/data1/dataset_260918/${d}" ] || log "警告: 评估集目录缺失 /data1/dataset_260918/${d}"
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
run_stage() {
    local name=$1 prefix=$2 num_epoch=$3; shift 3
    local out epoch dir rc try=0 prev_epoch
    while :; do
        out=$(latest_complete "${prefix}")
        epoch=${out%% *}; dir=${out#* }
        # 早停完成标记: 整脚本重跑时不再把已早停的阶段续训到上限 (保持幂等)
        if (( epoch >= 0 )) && [ -f "${dir}/earlystop.done" ]; then
            log "[${name}] 已早停完成 (epoch:${epoch}, 标记存在), ckpt: ${dir}"
            LAST_STAGE_DIR="${dir}"
            return 0
        fi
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
        # destroy_process_group 跨 rank 挂死。done 出现后 DONE_GRACE_MIN 分钟进程
        # 仍未退出则杀树按正常结束处理 —— checkpoint 在 done 前已全部落盘。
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
            # 早停即完成: "训到无收益" (验证指标连续 patience=10 个 epoch 无改进) 是
            # 本战役的预期终止方式。但至少要练满 EARLYSTOP_ACCEPT_MIN (= 一轮基线
            # 同阶段轮次) 才接受, 保证 A/B 对比训练量不低于基线。
            if (( epoch >= EARLYSTOP_ACCEPT_MIN )); then
                touch "${dir}/earlystop.done"
                log "[${name}] 早停完成 (验证无收益, 已练 ${epoch} epoch >= 下限 ${EARLYSTOP_ACCEPT_MIN}), ckpt: ${dir}"
                LAST_STAGE_DIR="${dir}"
                return 0
            fi
            log "[${name}] 正常退出但未达目标 epoch (最大 ${epoch} < 下限 ${EARLYSTOP_ACCEPT_MIN}), 判定为异常, 终止。"
            log "[${name}] 请查看 ${LOGDIR}/${name}_${TS}.log; 确认要继续可调大 num_epoch/早停耐心后重跑本脚本"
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
# summary/best/早停 逻辑, 指标键名一致 (如 work_260922_34t/tpir_at_far_1e-10)。
# 注意: TRT fp16 与进程内 torch bf16 评估存在可预期的小口径差, 跨阶段对比时以此解释。
COMMON=(
    trainers.num_workers=8
    trainers.precision=bf16-mixed
    trainers.external_eval=True
    trainers.external_eval_backend=trt
    trainers.external_eval_precision=fp16
    trainers.external_eval_fabric_bin=/root/anaconda3/envs/cvlface/bin/fabric
    models=iresnet/configs/v1_ir101.yaml
    dataset=configs/dataset_261102_train.yaml
    dataset.model_save_dir="${SAVE_ROOT}"
    classifiers=configs/partial_fc_subcenter_k3_sample40_ohem.yaml
    losses=configs/adaface.yaml
    evaluations=configs/val_261102.yaml
    trainers.skip_final_eval=True
)

log "==== 四阶段 SubCenter+OHEM 训练启动 (train_v6 一轮) | campaign=${CAMPAIGN} | K=3 sr=0.40 ohem=0.7(warmup 1k) | ${NGPU} 卡 | 数据=${TRAIN_REC} (804262 类/37.69M 图) | 起点=adaface_ir101_webface12m | 输出根: ${SAVE_ROOT} ===="

################################################################################
# s1: 分类器训练 (SubCenter K=3 随机初始化, backbone=adaface 预训练全冻结,
#     step 调度, 5 epoch)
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
# s2: body.36~48+output_layer 训练 + 分类器 0.1x lr 同步微调 (cosine, 30 epoch 上限)
#     冻结段 BN 维持 eval, 解冻段 BN 随 train 更新 (train_opt.py 内建)
#     15 -> 30 上限: 拉长训练轮次; 验证指标 10 epoch 无改进则早停 (>=15 才接受)。
################################################################################
run_stage s2 "${CAMPAIGN}_s2_body36" 30 \
    trainers.batch_size=512 \
    "${COMMON[@]}" \
    models.start_from="${S1_DIR}/model.pt" \
    models.freeze=True \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/part_freeze.yaml pefts.target_modules=body.36 \
    pefts.classifier_ckpt_dir="${S1_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.008 optims.num_epoch=30 optims.warmup_epoch=2 \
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
# s4: 全模型微调 + 分类器 0.1x lr 同步微调 (cosine, 16 epoch = epoch 0..15)
# bs 128 + lr 0.0004: K=3+sr0.4 下 bs 256/lr 0.0008 在 epoch0 第一个 backward 即
# OOM (激活中心行 ~14.1万/卡, 全模型 backward 激活+logits fp32 临时超 24G), 线性
# 缩放规则减半; 若仍 OOM 下一档: 叠加 classifiers.sample_rate=0.2 和/或
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。
################################################################################
run_stage s4 "${CAMPAIGN}_s4_full" 16 \
    trainers.batch_size=128 \
    "${COMMON[@]}" \
    models.start_from="${S3_DIR}/model.pt" \
    models.freeze=False \
    data_augs=configs/gridsample_v2_numpy.yaml \
    pefts=configs/full.yaml \
    pefts.classifier_ckpt_dir="${S3_DIR}" \
    classifiers.freeze=False \
    optims=configs/step_sgd.yaml \
    optims.lr=0.0004 optims.num_epoch=16 optims.warmup_epoch=2 \
    optims.momentum=0.9 optims.weight_decay=0.0005 \
    optims.lr_lambda=0.1 optims.max_grad_norm=5.0 \
    optims.scheduler=cosine \
    optims.classifier_lr_scale=0.1
S4_DIR="${LAST_STAGE_DIR}"

log "==== 四阶段 SubCenter+OHEM (train_v6) 训练全部完成 ===="
log "最终 checkpoint: ${S4_DIR}"
log "最终测试评估示例 (含 fibo_test):"
log "  python eval_all_trt_launcher.py --num_gpu ${NGPU} --eval_config_name test_261102 \\"
log "      --ckpt_dir ${S4_DIR} --project_name ${CAMPAIGN} --name final --timeout_minutes 120"
