"""Build a private Python source overlay. Neither repository is imported or edited."""
from pathlib import Path
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess

BASE = Path(__file__).resolve().parents[2]
WORK = BASE/'work_dirs/pnp_platform_transition_v1'
LOCAL = Path(os.environ.get('MOMAD_HOME','/home/ee615/momad_transition_v1'))
CLONE = LOCAL/'MomAD'
SCRATCH = Path(os.environ.get('MOMAD_SCRATCH','/tmp/momad-research-68694b77'))
RUNTIME = SCRATCH/'runtime'
REV = '7d2247605364e1aba8d7ba4e99f57d01fc452f8c'
SHA = '2ff1cf97d3a421e275b4b44ad567a8a2eb526c0987db2574bd8acbee68873a8c'
CFG = 'projects/configs/MomAD_small_stage2_roboAD.py'
PLUGIN = 'projects/mmdet3d_plugin'


def digest(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
        return h.hexdigest()


def save(p,record):
    p.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    assert subprocess.check_output(['git','-C',CLONE,'rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(['git','-C',CLONE,'status','--porcelain'])
    source=CLONE/'open_loop'
    diff=[]
    changes={}
    for original in sorted((source/'projects').rglob('*.py')):
        rel=original.relative_to(source)
        file=RUNTIME/rel
        file.parent.mkdir(parents=True,exist_ok=True)
        old=original.read_text()
        new=old
        if rel.as_posix()==PLUGIN+'/models/attention.py':
            # Port only the tested attention primitive; keep the author's other helpers.
            port=(BASE/rel).read_text()
            start=old.index('class FlashAttention(')
            end=old.index('class FlashMHA(',start)
            new=old[:start]+port[port.index('class FlashAttention('):port.index('class FlashMHA(')]+old[end:]
            new=re.sub(r'try:\s+from flash_attn\..*?from flash_attn.bert_padding import [^\n]+',
                       'from torch.nn.functional import scaled_dot_product_attention',new,flags=re.S)
            assert 'from flash_attn' not in new
        if 'from fastdtw import fastdtw' in new:
            new=new.replace('from fastdtw import fastdtw','')
            new=re.sub(r'^(    def dtw_distance\(.*?\):)',r'\1\n        from fastdtw import fastdtw',new,flags=re.M)
        if 'from ....configs.' in new:
            new=re.sub(r'^from \.\.\.\.configs\.\w+ import batch_size.*$', 'batch_size = 1',new,flags=re.M)
        if file.name.startswith('nuscenes_3d_dataset'):
            new=new.replace('dtype=np.int)', 'dtype=int)').replace('metrics = nusc_eval.main()', 'metrics = nusc_eval.main(render_curves=False)')
            new=new.replace('mmcv.dump(results, res_path)', '# Caller has already serialized and hashed the predictions.')
        if old!=new:
            diff.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+str(rel),tofile='b/'+str(rel)))
            changes[str(rel)]=dict(source=digest(original),runtime=hashlib.sha256(new.encode()).hexdigest())
        file.write_text(new)
    native=Path(PLUGIN)/'ops'
    checks={}
    for rel in ('src/deformable_aggregation_cuda.cu','src/deformable_aggregation.cpp','deformable_aggregation.py'):
        ref=subprocess.check_output(['git','-C',BASE,'show',f'ffebeb4:{native/rel}'])
        checks[rel]=(source/native/rel).read_bytes().strip()==ref.strip()
    assert all(checks.values()),checks
    ext,=(BASE/native).glob('deformable_aggregation_ext*.so')
    sym=RUNTIME/native/ext.name
    if not sym.exists():
        sym.symlink_to(ext)
    assert sym.resolve()==ext
    (WORK/'compatibility.diff').write_text(''.join(diff))
    save(WORK/'prepare.json',dict(revision=REV,clone=str(CLONE),runtime=str(RUNTIME),changes=changes,
         original_op_equal_to_ffebeb4=checks,extension=str(ext),extension_sha256=digest(ext)))
    print('Prepared',len(changes),'adapted sources',checks)


if __name__=='__main__':
    prepare()
