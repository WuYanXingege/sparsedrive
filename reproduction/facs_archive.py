from reproduction.facs_stats import *
import shutil,psutil,torch,subprocess
def archive():
    lock=read(D/'lock.json')
    parity={};space=[];gaps=[]
    for k in ('train','val'):
        parity[k]=read(D/(k+'_parity.json'))
        space+=csvread(k+'_space')
        gaps+=csvread(k+'_gaps')
    table('action_space',space);table('score_gap',gaps)
    parity['columns']=['TP','H','FP','duplicate','nonduplicate','GT']
    parity['tests']=['empty class','no future','tie','nearest failing endpoint','duplicate','nearby distinct targets']
    parity['formally_scored']=list(read(D/'native.json'))
    metrics={r['model']:r for r in csvread('metrics')}
    for k in parity['formally_scored']:
        assert metrics[k]['native']=='True'
    for r in csvread('intervention'):
        if r['model'] in metrics:
            assert abs(float(metrics[r['model']]['d_macro'])-float(r['macro']))<1e-12
    assert all(float(metrics['mode'+i]['macro'])==float(metrics['J'+i]['macro']) for i in '012')
    parity['J_action_equal_JR']=True
    parity['max_native_epa_difference']=max(abs(float(metrics[k][c+'_EPA'])-v['metrics'][c+'_EPA']) for k,v in read(D/'native.json').items() for c in C)
    save(D/'label_parity.json',parity)
    monitor=[json.loads(line) for line in (W/'resources.jsonl').read_text().splitlines()]
    files=[p for p in W.rglob('*') if p.is_file()]
    sizes=sum(p.stat().st_size for p in files)
    resource=dict(gpu='RTX 5070 Ti 16303 MiB',driver='570.133.07',torch=torch.__version__,cuda=torch.version.cuda,
        gpu_peak_sampled_mib=max(int(v['gpu'].split(',')[0]) for v in monitor),
        rss_max_job_tree_sampled=max(v['rss'] for v in monitor),system_ram_total=psutil.virtual_memory().total,
        system_min_available=min(v['ram'] for v in monitor),work_start=9522429952,work_end=shutil.disk_usage('.').free,
        work_min_sample=min(v['work'] for v in monitor),home_start=90088964096,home_min_sample=min(v['home'] for v in monitor),
        home_end=shutil.disk_usage(W).free,asset_bytes=sizes,monitor_period_s=10,
        wall_sample_s=max(v['time'] for v in monitor)-min(v['time'] for v in monitor),
        dense_linear_flops_per_action=2*(2*(335*128+128*64+64*2)+16*(44*128+128*64+64*2)),
        export_seconds={k:read(D/(k+'_stream.json'))['seconds'] for k in ['train','val']},
        training_seconds=sum(float(r['seconds']) for r in csvread('training')),
        native_seconds=sum(r['seconds'] for r in read(D/'native.json').values()),
        timing_log=(W/'sequence.log').read_text().splitlines(),failed_training_starts_before_update=1)
    assert resource['work_min_sample']>8*2**30 and sizes<35*2**30
    save(D/'resource_summary.json',resource)
    receipts={}
    for p in sorted(files):
        key=str(p.relative_to(W))
        if p.name in ('resources.jsonl','monitor.log'):continue
        receipts[key]=dict(bytes=p.stat().st_size,sha256=sha(p))
    frozen=read(D.parent/'pnp_full_validation_v1/frozen_models.json')
    for k,v in lock['weights'].items():assert receipts[k+'.pt']['sha256']==v
    save(D/'experiment_manifest.json',dict(base=read(D/'config.json')['base'],prereg=lock['prereg'],
        lock='5d7fe5892d3f7f5732d91b757969e90e64af773d',root=str(W),frozen=frozen,backbone_updates=0,
        selectors=len(lock['weights']),updates=420,shared_streams=['train','val'],artifacts=receipts,
        source_hashes={p.name:sha(p) for p in Path('reproduction').glob('facs*.py')},
        authoritative_scores='native.json including wide.json override',momad=read(Path('../SparseDrive/work_dirs/pnp_platform_transition_v1/H1/inference.json'))['prediction']))
if __name__=='__main__':archive()
