# AGENTS.md — work_261113 工作区指南（统一训练工作区）

人脸识别 (CVLFace) 训练/评估工作区，**2026-11-13 由 work_260922 系列四个变体文件夹合并而成**，是下一代训练的唯一起点。
模型 iResNet-101 (AdaFace, WebFace12M 预训练起点, 512d)，硬件 card8/star 7×RTX 4090 (GPU7 故障禁用)。

## 本工作区 = work_261201_funface 的副本 + 分类器分层采样分支（2026-12-07，card8_2）

与 work_261201_funface 只差下面这些，其余文件逐个相同（下面的"四方法"等章节照旧适用，这里实际在 card8_2 跑 8 卡、FunFace 损失、train_rec_v4）：

- **多了 `METHOD=funface_fibo`**（`bash scripts/train/four_stage_funface_fibo.sh`，战役前缀 `funface_261207_fibo`）：与 funface 逐项相同，只把分类器配置换成 `classifiers/configs/partial_fc_subcenter_k3_strat_fibo04.yaml`。
- **分层采样（`class_strata`）**：PFC 每步抽负类时按全局类号分段、各段用自己的采样率——类号 0..719,261（34t+glint）0.4 不变，719,262 起（fibo v2）0.04。每张卡每步在落在自己身上的每段里各抽 int(采样率 × 该段本卡类数) 个类，本批正类必入选并占名额（与不分层同一个做法）。8 卡每步抽到的类：34t+glint 287,702 + fibo 30,838 = 318,540（不分层 596,096，按比例约 287,702 + 308,394）。第 3 张卡上两段都有类（64,166 + 1,034），0~2 卡只有 34t+glint（74,512），4~7 卡只有 fibo（7,451）。
- **不写 `class_strata` 就是原来的路径**，结果与改前逐位一致（CPU 两种损失 × 6 步、显卡真实尺寸 × 两种形状、真实数据 s1 逐步 loss 都核过）；改前的 4 个文件在 `_orig_261207/`。
- **训练日志里的 `[pfc_strata]` 行**：第 1 步及之后每 500 步（环境变量 `PFC_STRATA_LOG_EVERY` 改）一张，all ranks 是按分片公式算的各卡名额合计；每张卡同时核对自己真实抽到的类（每段数量 = 名额、正类全在），不符直接报错停训。这一行不做卡间通信（放过两次：NCCL 不认 CPU 张量；各卡张量形状不一致时 all_reduce 不返回）。
- **验证入口**（都不产生正式产物）：`bash scripts/train/run_test_stratified.sh`（CPU + 两卡 NCCL，35 秒，结尾 `STRAT_TEST_RC=0`）；`GPUS="0 1 2" bash gpu_speed/run_verify_strat.sh`（单卡真实尺寸逐位对拍，约 4 分钟，结尾 `VERIFY_RC=0`）；`SEGMENTS="B C D E" bash smoke_261207/run_smokes.sh` + `bash smoke_261207/compare.sh`（真实 v4 数据 8 卡冒烟，A 段 = 旧工作区代码做对照，约 18 分钟）。
- **启动**：`bash /root/zhaokj/gpu_speed/launch_fibo_card8_2.sh`（tmux `train_261207_fibo_fun`，训完自动接 test 评估；剩盘 < 420G 会拒绝，`LAUNCH_SKIP_DISK_CHECK=1` 可越过）。2026-12-08 00:12（北京）用它启动过一次，s1/s2 跑完后用户在 s2 结束处手动停了原链条（s3 没出 checkpoint），之后改用下面这条。
- **只跑 s3 + s4、s4 换成 s2 的模式（"第二次 s2"，2026-12-08 用户要求）**：`scripts/train/s3_s4_body36_funface_fibo.sh`（启动器 `bash /root/zhaokj/gpu_speed/launch_fibo_body36_card8_2.sh`，tmux `train_261207_fibo_body36`，`DRY_RUN=1` 只做检查；要求 s2 已完成，s3/s4 从最大完整 epoch 断点续训）。s3 与 four_stage.sh 逐字相同；s4 = s2 的模式与超参（冻结 body.36 之前、bs 512、lr 0.008、预热 2 轮 + 余弦 15 轮、五点模糊增强），起点换成 s3 最后一轮，输出前缀 `funface_261207_fibo_s4_body36`（与正式 s4 的 `_s4_full` 分开，同一个 s3 之后还能用 four_stage.sh 跑正式 s4 做对照）；`S4_AUG=noblur` 换增强，`S4_LR` / `S4_BS` / `S4_EPOCH` 改参数（改参重跑先删旧的 `_s4_body36_` 目录）；训完 rc=0 自动接 s4 全部 15 轮的 test 评估（run `funface_261207_fibo_body36_final`），`EVAL_S2=1` 再评 s2 的 15 轮。静态核对：`python3 scripts/train/check_s3_s4_body36.py scripts/train/four_stage.sh scripts/train/s3_s4_body36_funface_fibo.sh`（结尾 `STATIC_CHECK_RC=0`）；看状态：`bash /root/zhaokj/gpu_speed/check_body36_run.sh poll|detail`。2026-12-08 13:20 UTC（北京 21:20）启动。
- **只在这个布局下才会踩的坑**：gloo 认 CPU 张量而 NCCL 不认；段界落在某张卡中间时各卡的段数不一样（测试要专门造这种布局）；冒烟脚本原来的预训练路径在 card8_2 上不存在（真实路径多一层 `recognition/`，已改）；跳板机上 `pgrep -f`/`kill` 的模式会匹配到自己这条 ssh 命令（用 `name[.]sh` 这种写法或直接用 nvidia-smi 的 PID）。

合并来源（旧文件夹**原样保留作历史档案，勿再从那里跑训练**）：

| 来源 | 并入了什么 |
|---|---|
| `work_261102_subcenter` | 基底全部（最新 subcenter + fibo 评估配置 + TRAIN_EARLY_STOP 补丁 + wandb 续训重连） |
| `work_260922_subcenter_ohem` | partial_fc OHEM（ratio=1.0 时与基线零差异）+ mlflow 线程绑定补丁 + ohem 配置/冒烟脚本 |
| `work_260922_qgface_subcenter` | QGFace 双视图/双优化器/双损失全套（losses/dataset/data_augs/optims/pipelines）+ 合并评估 v7 升级 |
| `work_260922_subcenter` | errset 工具、bench_* 评估配置等散件 |

## 环境（card8/star 192.168.2.100，必须先设）

```bash
export CUDA_HOME=/root/miniconda3/envs/cvlface
export PATH=/root/miniconda3/envs/cvlface/bin:$PATH
export LD_LIBRARY_PATH=/root/miniconda3/envs/cvlface/lib:$LD_LIBRARY_PATH  # scipy libstdc++ CXXABI 冲突，不设则 import scipy 即崩
```

- 换机器（card8_2/qingsi）：环境路径改 `/root/anaconda3/envs/cvlface`，`trainers/configs/default.yaml` 的 `external_eval_fabric_bin` 和 four_stage.sh 里 COMMON 的同名覆盖也要改，两台机器路径不可混用（2026-09-24 s2 全程 eval 失败事故）。
- 手动 import 本区模块需 `PYTHONPATH=/root/zhaokj/CVLface_rec/cvlface`（general_utils 等仓库级包在仓库根）。
- wandb 必须走本地代理：`export https_proxy=http://127.0.0.1:7890`（非交互 shell 不加载 .bashrc，不带则 api.wandb.ai 403）。

## 四个训练方法（一个脚本切换）

```bash
cd /root/zhaokj/CVLface_rec/cvlface/research/recognition/code/work_261113
METHOD=subcenter bash scripts/train/four_stage.sh   # 放 tmux
```

## 261113 实验（subcenter 变体）

- **降维实验**（11-16 启动，双机两档并行）：`exp_261113_dim_card8.sh` / `_card8_2.sh`，`EMB_DIM=384|256|128`（512 亦可作 s1 改动对照臂）。e256=card8 tmux `train_e256`；e384=card8_2 tmux `watch_e384` 看门狗在 s4 评估结束后自动起 `train_e384`。降维三件套：`v1_ir101_e*.yaml` / s1 改训 output_layer+分类器（pefts `target_modules=output_layer`）/ models/base 加载形状过滤（512 维 ckpt 只丢 output_layer 4 键）。campaign=`subcenter_261113_e<dim>`。

- **实验 A** `scripts/train/exp_261113_s2hold_card8_2.sh`（card8_2 8 卡，train_rec_v2@/data1/dataset_260918）：长高原 LR —— s2 25ep = 3 预热 + 10 高原(lr 0.008 不降) + 12 余弦；s4 15ep = 2 + 5 + 8。用新增 `cosine_hold` 调度器（`optims.scheduler=cosine_hold optims.hold_epoch=N`，N=0 退化为 warmup+cosine；`step_sgd.yaml` 已加 hold_epoch 键）。其余配方与 subcenter_261102 逐字一致（A/B 可比）。campaign=`subcenter_261113_s2hold`。
- **实验 B** `scripts/train/exp_261113_v3s34_card8.sh`（card8 7 卡）：s1/s2 用 v2、**s3/s4 切 train_rec_v3**（504,068 类/30.29M 图，低 glint；数据在 card8 本地 `/data1/dataset_0918/rec/train_rec_v3` = `/data1/dataset_260918/train_rec_v3` 同一份）。**s3 不传 classifier_ckpt_dir、K=3 分类器随机重建**（v3 类数≠v2，s2 分类器形状装不下），backbone 续承 s2。调度同基线。campaign=`subcenter_261113_v3s34`。
- 双机注意：card8_2 部署在 `/root/zhaokj/CVLface/.../work_261113`（tar 拉取，双机 rsync 不可用），其专属配置 `dataset_261102_train_c82.yaml` / `val_261102_c82.yaml` / `test_261102_c82.yaml`（data_root=/data1/dataset_260918）。

`METHOD` 可选，默认 subcenter；`CAMPAIGN`/`NGPU`/`DATASET_CFG`/`EVAL_CFG`/`TEST_CFG`/`SAVE_ROOT` 均可用环境变量覆盖：

| METHOD | 分类器 | 损失 | 管线 | bs (s1-s3/s4) |
|---|---|---|---|---|
| `adaface` | `partial_fc_sample10` + sample_rate=0.40（K=1 基线） | adaface | 默认 TrainModelClsPipeline | 512/128 |
| `subcenter` | `partial_fc_subcenter_k3_sample40`（K=3） | adaface | 默认 | 512/128 |
| `ohem` | `..._k3_sample40_ohem`（K=3 + ohem_ratio 等见 yaml） | adaface | 默认 | 512/128 |
| `qgface` | 同 subcenter | `qgface_adaface`（+quality_scale） | `TrainQGFacePipeline` 双优化器 | 256/64（双视图每样本两路图） |

四方法除上述选择外阶段超参一致（A/B 可比）；qgface 的 s1/s3 `contrast_weight=0.0`、s2/s4=1.0 已内建于脚本。
旧战役脚本在 `scripts/train/archive/`（260922/261102 各战役原版，仅供对照）。
断点续跑：直接重跑脚本即可（幂等，阶段内/阶段间自动衔接；K=3 分类器分片勿与 K=1 checkpoint 混用，形状校验会拦）。
默认数据 = train_rec_v2 (train_v6, 804,262 类/37.7M 图, `/data1/dataset_0918/rec`)；输出 `/data2/zkj-data/train_output`。

## wandb（训练与评估全链路）

- 训练：`trainers/configs/default.yaml` `using_wandb: True`（实体 mckim，project=trainers.task）。断点续训自动重连旧 run（`wandb_run_id` 留空自动解析：checkpoint config > 旧 run 目录 > 新建）。
- 评估：`eval_all_trt_launcher.py` 按 `--project_name`（如 `work_261113_test`）把每个 epoch 的 summary CSV 逐条 `wandb.log`，支持断点续评（已记录 epoch 跳过，project 不存在时自动建）。
- 不想用 wandb 时 `trainers.using_wandb=False`，或环境 `WANDB_MODE=offline`。

## 评估 summary 自动提取（本区新行为，重要变更）

`evaluations/__init__.py:summary()` **不再维护手工 key 白名单**——评估结果里出现什么数据集，summary 就自动带出什么指标，新增数据集/评估配置**无需改代码**。

- 判定规则（只看 key 最后一个 `/` 之后的指标名）：精确保留 `acc`/`auc`/`eer`；前缀 `rank-`；包含 `tpir_at_far_`/`tpr_at_fpr_`（覆盖 `Norm:True_Det:True_`、`all_`、`001_` 等任意前缀形态）；含 `thresh` 的排除（阈值不是性能）、`std` 排除。
- **阈值溯源记录**：TPIR 计算函数（`compute_tpir_from_hist`/`_from_heap`/`_at_far`）现在把每个 FAR 档的判定阈值随指标一起产出（`thresh_at_far_*` 键，IJBC 系原有 `thresh_at_fpr_*` 不变）；summary() 把这些阈值键记为 `summary/<数据集>_thresh_*` 写进 epoch_N_summary.csv 和 wandb，**但不计入 mean**（阈值是 0~1 相似度刻度，混进均值会污染选优）。评估后从 CSV/wandb 直接查到各 FAR 档阈值，无需回捞原始分数。
- 产物键名 `summary/<数据集>_<指标>`（`/`→`_`，`_gt_aligned` 剥离）；`mean` = 全部提取指标的均值（IsBestTracker 选优依据）。
- 与旧版差异：旧版把 2 个 IJBB/IJBC key 改名成 `TPR@FPR0.01`，本区保留原名不再改名（跨代 wandb 图表这两条不连续，其余全兼容）。
- 旧白名单的两类事故就此消除：新数据集走 fallback 全量均值把 threshold 混进 mean 污染选优（261102 fibo 首评）；漏补 key 静默丢指标。

## 评估入口

```bash
# 训练 epoch 末自动评估已内建（外挂 TRT 后端, external_eval=True）
# 训练后批量评估 checkpoint:
python eval_all_trt_launcher.py --num_gpu 7 --eval_config_name test_261102 \
    --ckpt_dir <S4_DIR> --project_name work_261113_test --name <campaign>_final --timeout_minutes 90
# 单卡/单 checkpoint 明细: eval_all_trt_single.py; torch 口径对拍: eval_all_torch_*
```

- 评估配置 `evaluations/configs/`：`val_261102`/`test_261102` 现行（含 fibo 集）；`bench_260922_*` 系列 = 6rec/34t/ijbc/open/smoke 基准；`val_20260922`/`test_20260922` = 旧数据集口径。
- `TRT_TARGET_FARS` 环境变量可覆盖目标 FAR 列表（默认 1e-10..1e-6）；`EVAL_NUM_GPUS` 覆盖合并评估 GPU 数。
- 服务化 1:1/深尾分析工具：`fa_harvest.py`、`errset_harvest.py`、`errset_cmp_subcenter.py`、`harvest_full.py`、`build_errset_kit.py`。

## 目录速览（相对旧区的主要变化）

| 路径 | 说明 |
|---|---|
| `train_opt.py` | **唯一训练入口**（已合并 ohem 统计 + qgface 双优化器 + TRAIN_EARLY_STOP 开关）；`train.py` 等旧入口仅保留 |
| `scripts/train/four_stage.sh` | **统一四方法入口**（METHOD 切换）；旧战役脚本在 `archive/` |
| `classifiers/partial_fc/` | 合并版：subcenter(K)+OHEM(ratio)+pad_classes 三特性共存，默认参数 = 基线行为 |
| `losses/` | adaface(+quality_scale) + qgface 双损失共存 |
| `pipelines/` | TrainModelCls + TrainQGFace 双管线共存（工厂按 cfg.pipelines.name 分支） |
| `evaluations/` | summary 自动提取 + 合并评估 v7 CUDA 核 |
| `bench_260922/` `portable_eval/` `opt_eval/` `docs/` | 沿用 260922（基准/可迁移评测包/历史优化/专题文档） |

## 已验证（2026-11-13 建区时）

- 全量 `py_compile` 通过；16 个合并涉及模块 import 通过（带 PYTHONPATH + LD_LIBRARY_PATH）。
- `test_ohem_smoke.py` ALL PASS（ratio=1.0 与标准 CE 零差异 / OHEM 梯度 / warmup / 断点 / bf16 / stats）。
- summary() 合成数据单测通过（fibo 新数据集自动提取、IJBB Norm 前缀键、thresh/std/未知排除、mean 干净、空兜底）。
- 四方法配置选择（classifiers/losses/pipelines/dataset/evaluations yaml）全部可解析。
- **尚未跑真实训练**——首次真跑前建议先 `METHOD=subcenter NGPU=1` 之外的全量冒烟（或直接按四阶段起跑，断点机制兜底）。
