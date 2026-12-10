"""LAE 接入的单元测试 (card8, 单卡). 在工作区目录下用 cvlface 环境的 python 跑:

    CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/cvlface/bin/python scripts/train/test_lae_unit.py \
        <改动前 models/iresnet/__init__.py 的备份路径> <s3 的 model.pt>

逐项打印 PASS / FAIL, 有 FAIL 则退出码 1. 不写任何正式产物 (临时目录用完即删).
"""
import copy
import os
import sys
import tempfile
import types

import pyrootutils
root = pyrootutils.setup_root(search_from=__file__, indicator=["__root__.txt"], pythonpath=True, dotenv=False)
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.getcwd())          # 工作区目录在 sys.path 上 (models 等包从当前目录导入)
from models import get_model
from models.iresnet import IResNetModel

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print('[%s] %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def load_cfg(path, start_from=''):
    cfg = OmegaConf.load(path)
    cfg.yaml_path = '/' + path
    cfg.start_from = start_from
    return cfg


old_init, s3_ckpt = sys.argv[1], sys.argv[2]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device=%s torch=%s' % (dev, torch.__version__))

# ============ A. 默认配置 (v1_ir101.yaml, 不带 lae 段): 新代码与改动前逐元素相同 ============
old_src = open(old_init).read()
old_mod = types.ModuleType('models.iresnet._old_impl')          # 以 models.iresnet 的包上下文执行旧文件, 相对导入照常可解析
old_mod.__package__ = 'models.iresnet'
exec(compile(old_src, old_init, 'exec'), old_mod.__dict__)

cfg = load_cfg('models/iresnet/configs/v1_ir101.yaml')
torch.manual_seed(2048); old = old_mod.IResNetModel.from_config(cfg)
torch.manual_seed(2048); new = get_model(cfg, 'test')
check('A1 默认配置 state_dict 键与旧代码完全相同',
      list(old.state_dict().keys()) == list(new.state_dict().keys()),
      '%d 个键, 其中含 lae 的 %d 个' % (len(new.state_dict()), sum('lae' in k for k in new.state_dict())))
new.load_state_dict(old.state_dict())
old.to(dev).train(); new.to(dev).train()
x = torch.randn(16, 3, 112, 112, device=dev)
torch.manual_seed(1); y_old = old(x)
torch.manual_seed(1); y_new = new(x)
check('A2 默认配置 train 模式前向逐元素相同 (含 dropout 同随机数)', torch.equal(y_old, y_new),
      'max|diff|=%g' % (y_old - y_new).abs().max().item())
old.eval(); new.eval()
with torch.no_grad():
    check('A3 默认配置 eval 模式前向逐元素相同', torch.equal(old(x), new(x)))
check('A4 默认配置下 lae 为 None (走原路径 return self.net(x))', new.lae is None)
del old, new

# ============ B. 带 lae 段的模型 ============
cfg_lae = load_cfg('models/iresnet/configs/v1_ir101_lae.yaml', s3_ckpt)
sd_s3 = torch.load(s3_ckpt, map_location='cpu')
torch.manual_seed(2048); m = get_model(cfg_lae, 'test')
keys = list(m.state_dict().keys())
extra = [k for k in keys if k not in sd_s3]
check('B1 s3 的键全部进入 LAE 模型, 新增的只有 lae 相关的键',
      all(k in keys for k in sd_s3) and all('lae' in k for k in extra),
      's3 键 %d 个, 新增: %s' % (len(sd_s3), extra))
check('B2 LAE 参数量 = K*C + K', sum(p.numel() for p in m.lae.parameters()) == 12 * 512 + 12)
m.to(dev).eval()
with torch.no_grad():
    m.lae_lambda.fill_(0.3)
    out = m(x)
    check('B3 前向输出形状 [B, 512]', tuple(out.shape) == (16, 512), str(tuple(out.shape)))
    main_ref = m.net(x)
    m.lae_lambda.fill_(0.0); out0 = m(x)
    check('B4 lambda=0 时输出 = 原输出层输出 (逐元素)', torch.equal(out0, main_ref))
    m.lae_lambda.fill_(1.0); out1 = m(x)
    feat = m.net.body(m.net.input_layer(x))
    check('B5 lambda=1 时输出 = LAE 分支输出 (逐元素)', torch.equal(out1, m.lae(feat)))
    m.lae_lambda.fill_(0.3)
    manual = 0.7 * main_ref + 0.3 * m.lae(feat).to(main_ref.dtype)
    check('B6 lambda=0.3 时输出 = 0.7*原输出 + 0.3*LAE', torch.equal(out, manual))

# 日程
lam = []; gam = []
for e in range(15):
    m.lae_set_epoch(e); lam.append(round(m.lae_lambda.item(), 6)); gam.append(round(m.lae_gamma.item(), 6))
want = [round(0.10 + 0.40 * min(e, 11) / 11, 6) for e in range(15)]
check('B7 lambda 日程: 0.10 线性升到第 11 轮 0.50 后固定', lam == want, str(lam))
check('B8 gamma 日程: 0 线性升到第 11 轮 0.01 后固定', gam == [round(0.01 * min(e, 11) / 11, 6) for e in range(15)], str(gam))
check('B9 日程到顶后 lambda=0.5 gamma=0.01', lam[11] == 0.5 and lam[14] == 0.5 and gam[11] == 0.01)

# 存盘 -> 用评估链路的方式重建 -> 输出一致
m.lae_set_epoch(7)
tmp = tempfile.mkdtemp(prefix='_lae_unit_', dir='/tmp')
m.save_pretrained(tmp, name='model.pt')
yaml_text = open(os.path.join(tmp, 'model.yaml')).read()
check('B10 model.yaml 带 lae 段', 'lae:' in yaml_text and 'num_anchors: 12' in yaml_text)
from general_utils.config_utils import load_config
mc = load_config(os.path.join(tmp, 'model.yaml'))
mc.start_from = ''; mc.freeze = False
m2 = get_model(mc, 'work_0605')
m2.load_state_dict_from_path(os.path.join(tmp, 'model.pt'))
m2.to(dev).eval()
with torch.no_grad():
    check('B11 存盘后按评估链路重建 (load_config + get_model), 输出逐元素一致', torch.equal(m2(x), m(x)),
          'max|diff|=%g' % (m2(x) - m(x)).abs().max().item())
    check('B12 重建后的 lambda 取自 checkpoint (第 7 轮 = %.4f)' % m.lae_lambda.item(), abs(m2.lae_lambda.item() - m.lae_lambda.item()) < 1e-6)

# 导出 ONNX (评估链路 eval_all_trt_single.py 的做法: fp16, opset 17, 在显卡上导出)
m.lae_set_epoch(11)
em = copy.deepcopy(m).eval()
em.half()
em = em.to(dev)                                    # 与评估链路相同: .half().cuda()
dummy = torch.randn(2, 3, 112, 112, dtype=torch.float16, device=dev)
onnx_path = os.path.join(tmp, 'model.onnx')
try:
    torch.onnx.export(em, dummy, onnx_path, input_names=['input'], output_names=['output'], opset_version=17, dynamo=False)
    import onnx
    om = onnx.load(onnx_path)
    onnx.checker.check_model(om)
    out_info = [(o.name) for o in om.graph.output]
    check('B13 ONNX 导出成功并通过校验 (fp16, opset 17)', True, '大小 %.1f MB, 输出 %s' % (os.path.getsize(onnx_path) / 1e6, out_info))
    print('[note] 导出图的数值对拍交给评估链路的 TRT 检查 (smoke_lae 后跑 eval_all_trt_single)')
except Exception as error:  # noqa
    check('B13 ONNX 导出成功并通过校验 (fp16, opset 17)', False, repr(error)[:300])

# 梯度: 原损失与熵正则项都能传到锚 / 合成比例 / 骨干
m.to(dev).train()
m.lae_set_epoch(11)
xb = torch.randn(8, 3, 112, 112, device=dev)
out = m(xb)
entropy = m.lae_entropy()
check('B14 训练模式有注意力熵 (0 < 熵 <= ln K)', entropy is not None and 0 < entropy.item() <= 2.4849 + 1e-4, '%.4f' % entropy.item())
(out.float().pow(2).mean() - m.lae_gamma * entropy).backward()
g_anchor = m.lae.anchors.grad.norm().item(); g_mix = m.lae.mix.grad.norm().item()
g_body = m.net.output_layer[3].weight.grad.norm().item()      # 输出层里的 Linear
check('B15 梯度到达锚 / 合成比例 / 骨干最后一层', g_anchor > 0 and g_mix > 0 and g_body > 0,
      'anchor %.3e mix %.3e body %.3e' % (g_anchor, g_mix, g_body))
stats = m.last_lae_stats
check('B16 日志统计量齐全且已 detach', stats is not None and set(stats) == {'entropy', 'max_anchor_share', 'cos_main_lae', 'norm_main', 'norm_lae', 'norm_fused'}
      and all(not v.requires_grad for v in stats.values()),
      ' '.join('%s=%.3f' % (k, v.item()) for k, v in stats.items()) if stats else '')
m.lae_clear()
check('B17 lae_clear 后统计量清空', m.last_lae_stats is None and m.lae.last_stats is None)

import shutil
shutil.rmtree(tmp, ignore_errors=True)
print('==== %d 项, 通过 %d, 失败 %d ====' % (len(RESULTS), sum(RESULTS), len(RESULTS) - sum(RESULTS)))
sys.exit(0 if all(RESULTS) else 1)
