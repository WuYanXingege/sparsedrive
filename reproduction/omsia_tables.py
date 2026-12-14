"""Human-readable index to full precision machine tables."""
from reproduction.omsia_stats import D,C,csv,read,np,FIELDS,ARMS


def rows(name):
    with (D/(name+'.csv')).open() as f: return list(csv.DictReader(f))


def generate():
    with (D/'tables.md').open('w') as file:
        def line(t=''): print(t,file=file)
        def header(title,cols):
            line()
            line('## '+title)
            line()
            line('|'+cols+'|')
            line('|'+'---|'*(1+cols.count('|')))
        line('# 全量数值索引')
        line('误差单位为米，MR 为比例。数字保留六位，计算用未舍入值。C、P、V、H 等按三位码，末尾下划线后的数字是 seed。')
        models=rows('metrics_full_val')
        for role,cols in [('原生',['EPA_macro','car_EPA','pedestrian_EPA']+[c+'_'+m+'_err' for c in C for m in ('min_ade','min_fde','miss_rate')]),
                          ('共同完整未来',['full_'+c+'_'+f for c in C for f in FIELDS])]:
            header(role,'模型|'+'|'.join(cols))
            for m in models: line('|'+m['model']+'|'+'|'.join('%.6f'%float(m[k]) for k in cols)+'|')
        p=read(D/'paired_forecast_results.json')
        def ci(z): return '%+.6f [%+.6f, %+.6f]'%tuple(float(z[k]) for k in ['delta','lo','hi'])
        header('正式差值及录制配对 95% 区间','左减右|宏 EPA|共同车 minFDE|共同行人 minFDE|宏正/负录制|宏留一范围')
        for k,z in p.items():
            q=z['EPA_macro']
            line('|'+k+'|'+'|'.join(ci(z[m]) for m in ['EPA_macro','full_car_minFDE','full_pedestrian_minFDE'])
                 +'|%d/%d|[%+.6f, %+.6f]|'%(q['positive'],q['negative'],q['loo_min'],q['loo_max']))
        header('Shapley 和交互，增益为正','seed|指标|因素|估计及 95% 区间')
        for r in rows('shapley_contributions'):
            line('|{seed}|{metric}|{factor}|'.format(**r)+ci(r)+'|')
        header('冻结替换，两个 seed 描述均值','替换|宏 EPA 差|车轨迹变化 mm|人轨迹变化 mm|车 ΔFDE m|人 ΔFDE m')
        data=rows('motion_state_interventions')
        for op in dict.fromkeys(r['op'] for r in data):
            def mean(f,c): return np.mean([float(r[f]) for r in data if r['op']==op and r['cls']==c])
            line('|'+op+'|%+.6f|%.3f|%.3f|%+.6f|%+.6f|'%(mean('dmacro','car'),
                *[1000*mean('trajectory_m',c) for c in C],*[mean('dminFDE',c) for c in C]))


if __name__=='__main__': generate()
