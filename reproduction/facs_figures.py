from reproduction.facs_stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9,'axes.titlelocation':'left','axes.titleweight':'bold'})
def finish(fig,k):
    fig.tight_layout()
    fig.savefig(D/(k+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)
def run():
    rows=csvread('val_space')
    fig,ax=plt.subplots(1,2,figsize=(10,3.2))
    for c,a in zip(C,ax):
        r=next(r for r in rows if r['cls']==c and r['log']=='all')
        k=['outside900','outside300','K0','outside_window','no_recovery','unsafe','safe']
        bars=a.barh(['No raw row','Outside 300','No quota','Outside window','No recovery','Recovery, unsafe','Safe recovery'],[int(r[x]) for x in k],color=['#a4adba']*4+['#ba6044','#cf9868','#00776c'])
        a.bar_label(bars,padding=2)
        a.set_xlim(0,max(int(r[x]) for x in k)*1.22)
        a.invert_yaxis();a.set_title(c+' | missing center, valid future')
    finish(fig,'attrition')
    m={r['model']:r for r in csvread('metrics')}
    tags=['A0','dedup','raw','R','D','Q','U','L','J']
    names=lambda k:[k] if k in m else [k+str(i) for i in range(2 if k=='R' else 3)]
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for a,f in zip(axes,['macro','car_FP','pedestrian_FP']):
        for j,k in enumerate(tags):
            y=[float(m[l][f])-float(m['A0'][f]) for l in names(k)]
            a.bar(j,np.mean(y),color='#00776c' if k=='J' else '#829ab5')
            a.scatter([j]*len(y),y,s=12,c='#162d40')
        a.set_xticks(range(len(tags)),tags,rotation=45)
        a.axhline(0,lw=.7,c='#172d3e');a.set_title(f+' vs A0')
    finish(fig,'budget')
    for key,file in [('macro','mechanism'),('macro_path','coverage')]:
        rows=[r for r in csvread('paired') if r['seed']=='mean' and r['metric']==key and r['comparison'] in
              ['J-A0','J-Q','J-U','J-L','Q-D','U-Q','J-mean','J-permW','J-permAll','J-node','setJ-Q','J-R0+R1']]
        fig,a=plt.subplots(figsize=(7,4))
        for i,r in enumerate(rows):
            a.plot([float(r['lo']),float(r['hi'])],[i,i],color='#466a87',lw=1.7)
            a.scatter(float(r['delta']),i,color='#b04b33',zorder=3)
        a.axvline(0,color='#212934',lw=.8)
        a.set_yticks(range(len(rows)),[r['comparison'].replace('R0+R1','R mean') for r in rows])
        a.invert_yaxis();a.set_title(('Macro EPA' if key=='macro' else 'Full-path unique coverage')+' | paired recording intervals, 95%')
        finish(fig,file)
    ex=get(W/'examples.pkl')
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for c,row in zip(C,axes):
        for case,a in zip(('gain','loss','flat'),row):
            if (c,case) not in ex:
                a.set_title(c+' '+case+' unavailable');continue
            z=ex[c,case]
            a.scatter(*z['gt'].T,marker='x',s=28,c='black',label='GT center')
            for box,trajs,color,label in zip(z['boxes'],z['trajs'],['#00776c','#c14b35'],['in','out']):
                for y in trajs:a.plot(*np.vstack([box,y]).T,c=color,alpha=.45,lw=.8)
                a.scatter(*box,s=36,facecolors='none',edgecolors=color,label=label)
            x,y=z['boxes'].mean(0);lim=max(abs(z['boxes'][0]-z['boxes'][1]))/2+5
            a.set(xlim=(x-lim,x+lim),ylim=(y-lim,y+lim),aspect='equal')
            a.set_title(f"{c} {case} · {z['model']} · {z['scene']}\n{z['token'][:8]}   +{z['add']} / −{z['loss']}",fontsize=8)
    axes[0,0].legend(fontsize=6)
    finish(fig,'examples')
    save(D/'cases.json',[dict(cls=c,outcome=t,**{k:v for k,v in z.items() if k not in ('gt','boxes','trajs')}) for (c,t),z in ex.items()])
if __name__=='__main__':run()
