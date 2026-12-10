#!/usr/bin/env python3
"""Static check of scripts/train/s3_s4_body36_funface_fibo.sh against scripts/train/four_stage.sh:
the resume machinery must be byte-identical, the s3 call must equal four_stage.sh's s3 (non-qg branch),
and the s4 call with its default settings must equal four_stage.sh's s2 (non-qg branch) except for the
checkpoint source.  Prints STATIC_CHECK_RC=0 when everything holds.
Usage: python3 check_s3_s4_body36.py four_stage.sh s3_s4_body36_funface_fibo.sh"""
import re
import shlex
import sys

base, new = sys.argv[1], sys.argv[2]
a = open(base, encoding='utf-8').read()
b = open(new, encoding='utf-8').read()
ok = True


def check(name, cond, detail=''):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name + ((' | ' + detail) if detail and not cond else ''))
    ok = ok and bool(cond)


def func(text, name):
    m = re.search(r'^%s\(\) \{\n.*?^\}\n' % re.escape(name), text, re.S | re.M)
    return m.group(0) if m else None


for fn in ('latest_complete', 'run_stage'):
    check(f'function {fn} identical to four_stage.sh', func(a, fn) is not None and func(a, fn) == func(b, fn))

env_re = re.compile(r'^export .*\n|^set -uo pipefail\n', re.M)
check('environment exports identical to four_stage.sh', env_re.findall(a) == env_re.findall(b))


def stage_blocks(text, stage):
    """Every `run_stage <stage> ...` call with its indented continuation lines, in file order."""
    lines = text.splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].startswith(f'run_stage {stage} '):
            blk = [lines[i]]
            i += 1
            while i < len(lines) and lines[i].startswith(' '):
                blk.append(lines[i])
                i += 1
            blocks.append(blk)
        else:
            i += 1
    return blocks


def overrides(block):
    toks = []
    for ln in block[1:]:
        ln = ln.strip()
        if ln.startswith('#'):
            continue
        toks.extend(shlex.split(ln.rstrip('\\').strip()))
    return toks


ba, bb = stage_blocks(a, 's3'), stage_blocks(b, 's3')
check('s3 call: one in the new script, two (qg / non-qg) in four_stage.sh', len(ba) == 2 and len(bb) == 1, f'{len(ba)} / {len(bb)}')
check('s3 call line + overrides identical to the non-qg s3 of four_stage.sh', ba[-1] == bb[0],
      f'\n  four_stage: {ba[-1]}\n  new:        {bb[0]}')

s2 = overrides(stage_blocks(a, 's2')[-1])
s4 = overrides(stage_blocks(b, 's4')[0])
# the s4 call is written with variables; these are the default values the script gives them
DEFAULTS = {'${S4_BS}': ('${BS123}', 'S4_BS="${S4_BS:-512}"'),
            '${S4_AUG_CFG}': ('configs/lm5_blur_gridsample_v2_numpy.yaml', 'blur)   S4_AUG_CFG=configs/lm5_blur_gridsample_v2_numpy.yaml ;;'),
            '${S4_LR}': ('0.008', 'S4_LR="${S4_LR:-0.008}"'),
            '${S4_EPOCH}': ('15', 'S4_EPOCH="${S4_EPOCH:-15}"')}
for var, (val, setting) in DEFAULTS.items():
    check(f'default of {var} is {val}', setting in b and (var != '${S4_BS}' or 'BS123=512' in b))
s4_default = [t.replace('${S4_BS}', '${BS123}').replace('${S4_AUG_CFG}', 'configs/lm5_blur_gridsample_v2_numpy.yaml')
              .replace('${S4_LR}', '0.008').replace('${S4_EPOCH}', '15') for t in s4]
diff = [(x, y) for x, y in zip(s2, s4_default) if x != y]
check('s4 call with default settings = s2 call of four_stage.sh except the checkpoint source (S1_DIR -> S3_DIR)',
      len(s2) == len(s4_default) and len(diff) == 2 and all(x.replace('S1_DIR', 'S3_DIR') == y for x, y in diff), str(diff))
check('s4 selects freeze before body.36 (models.freeze=True + part_freeze body.36)',
      'models.freeze=True' in s4 and 'pefts=configs/part_freeze.yaml' in s4 and 'pefts.target_modules=body.36' in s4)
check('s4 does not use the full-model settings', 'pefts=configs/full.yaml' not in s4 and 'models.freeze=False' not in s4)
code_b = [ln.split('#', 1)[0] for ln in b.splitlines() if not ln.lstrip().startswith('#')]
check('both stages use the same COMMON = stratified classifier config + FunFace loss',
      '${COMMON[@]}' in overrides(bb[0]) and '${COMMON[@]}' in s4 and b.count('"${COMMON[@]}"') == 2
      and b.count('classifiers=configs/partial_fc_subcenter_k3_strat_fibo04.yaml') == 1 and b.count('losses=configs/funface.yaml') == 1)
check('s4 prefix is distinct from the standard s4 prefix',
      'S4_PREFIX="${CAMPAIGN}_s4_body36"' in b and re.search(r'^run_stage s4 "\$\{S4_PREFIX\}" ', b, re.M) is not None
      and not any('_s4_full' in ln for ln in code_b))
check('s1/s2 are not launched by the new script', not stage_blocks(b, 's1') and not stage_blocks(b, 's2'))
check('the script refuses to run when s2 is incomplete', '-lt 14 ]' in b and 'latest_complete "${CAMPAIGN}_s2_body36"' in b)
print('STATIC_CHECK_RC=%d' % (0 if ok else 1))
