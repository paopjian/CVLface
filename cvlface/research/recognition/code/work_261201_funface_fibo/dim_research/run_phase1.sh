#!/bin/bash
# 降维调研 · Phase 1 (特征空间手段, card8_2 8卡):
#   1) base512 stub + 5 基准特征提取落盘 + 基线指标
#   2) 训练集 30 万抽样特征 (拟合数据, 与评估集隔离)
#   3) PCA 384/256 拟合
#   4) 线性投影 384/256 训练 (余弦 CE)
#   5) 四个特征级变换逐一复算 5 基准
# 结果: dim_research/results/<tag>.json
set -uo pipefail
CODE=/root/zhaokj/CVLface/cvlface/research/recognition/code/work_261113
PY=/root/anaconda3/envs/cvlface/bin/python
cd "${CODE}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PATH=/root/anaconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/cvlface/lib:${LD_LIBRARY_PATH:-}
log() { echo "[$(date '+%F %T')] $*"; }

# ---- stub: 基础模型 adaface_webface12m (512 维) ----
STUB=${CODE}/dim_research/ckpts/base512
mkdir -p "${STUB}"
cp -a /root/zhaokj/CVLface/cvlface/pretrained_models/recognition/adaface_ir101_webface12m/model.pt "${STUB}/model.pt"
cat > "${STUB}/model.yaml" <<'EOF'
input_size: [3, 112, 112]
color_space: 'RGB'
name: 'ir101'
output_dim: 512
yaml_path: '/iresnet/configs/v1_ir101.yaml'
start_from: ''
freeze: False
EOF
log "stub 就绪: ${STUB}"

# ---- 1) 基线特征 + 指标 ----
log "Phase1.1 base512 基准提取+评估 (5 基准, 特征落盘)"
${PY} dim_research/extract_and_eval.py --ckpt_dir "${STUB}" --tag base512 --num_gpu 8 --save_feats || exit 1

# ---- 2) 训练集抽样特征 (单卡) ----
log "Phase1.2 训练集抽样 30 万特征"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/extract_train_sample.py --ckpt_dir "${STUB}" --n 300000 || exit 1

# ---- 3) PCA ----
log "Phase1.3 PCA 384/256 拟合"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode pca --dims 384,256 || exit 1

# ---- 4) 线性投影训练 ----
log "Phase1.4 proj 384 训练"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 384 --epochs 8 || exit 1
log "Phase1.5 proj 256 训练"
CUDA_VISIBLE_DEVICES=0 ${PY} dim_research/fit_transforms.py --mode proj --dim 256 --epochs 8 || exit 1

# ---- 5) 特征级变换复算 ----
for t in pca384 pca256 proj384 proj256; do
    log "Phase1.6 eval ${t}"
    ${PY} dim_research/eval_transform.py --transform "${t}" --tag "${t}" --num_gpu 8 || exit 1
done

log "==== Phase 1 完成, 结果在 dim_research/results/ ===="
ls -la dim_research/results/
