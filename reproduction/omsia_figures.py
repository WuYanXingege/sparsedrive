"""Regenerate the ten diagnostic panels from measured quantities."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from reproduction.omsia_stats import D,W,ARMS,C,np,read,write

folder=D/'figures'
folder.mkdir(exist_ok=True)
blue,red,green,ink='#2458a6','#cc552f','#087e73','#162d45'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold'})

def save(n,title):
    fig=plt.gcf()
    fig.suptitle(title,fontsize=15,fontweight='bold')
    fig.tight_layout(pad=1.5)
    fig.savefig(folder/(n+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)

def rows(name):
    with (D/(name+'.csv')).open() as f: return list(csv.DictReader(f))

def diagram(n,title,items):
    fig,ax=plt.subplots(figsize=(10,5))
    ax.axis('off')
    ax.set(xlim=(0,1),ylim=(0,1))
    for i,(name,detail) in enumerate(items):
        y=.9-.2*i
        col=[ink,blue,blue,green,ink][i]
        ax.text(.5,y,name+'   |   '+detail,ha='center',va='center',color=col,fontweight='bold',
                bbox=dict(boxstyle='round,pad=.65',edgecolor=col,facecolor='#f6fafc'))
        if i: ax.annotate('',(.5,y+.05),(.5,y+.15),arrowprops={'arrowstyle':'->','color':ink})
    save(n,title)


def overview():
    fig,ax=plt.subplots(figsize=(8,5))
    data=np.array([list(map(int,k[-3:])) for k in ARMS])
    ax.imshow(data,aspect='auto',cmap=ListedColormap(['#e5edf5',green]))
    ax.set_yticks(range(8),ARMS)
    ax.set_xticks(range(3),['Current position','Velocity','Past track'])
    ax.xaxis.tick_top()
    for i,j in np.ndindex(data.shape):
        ax.text(j,i,['GT center','Causal fit','GT shape'][j] if data[i,j] else 'Detector',
                ha='center',va='center',color='white' if data[i,j] else ink)
    save('01_design','Eight information sets  /  two seeds per row')
    z=read(D/'shared_forward_audit.json')
    diagram('02_flow','One frozen stream, no feedback to detection',[
        ('A0',f"{z['frames']:,} frames  ·  {z['scenes']} scenes  ·  reset at each boundary"),
        ('Match',f"{z['counts']['matches']:,} pairs  ·  current class and XY only  ·  fallback to detector"),
        ('P, V, H','Current state + up to 4 earlier frames in current LiDAR coordinates'),
        ('Probe','Instance + state + masked history + mode query + original path'),
        ('Output','6 modes × 12 steps  ·  same centers, IDs and scores  ·  native EPA')])
    effects=read(D/'paired_forecast_results.json')
    order=['P100','V010','H001','PH101','VH011','PV110','PVH111']
    def values(s,metric,arms=order):
        return [effects[k+'_'+s+'-C000_'+s][metric] for k in arms]
    def bars(ax,points,x,i,scale=1):
        v,lo,hi=np.array([[float(p[k]) for p in points] for k in ['delta','lo','hi']])*scale
        ax.bar(x+(i-.5)*.36,v,.35,color=[blue,red][i],label=f'Seed {i}',
               yerr=[v-lo,hi-v],capsize=3,error_kw={'lw':1,'ecolor':ink})
        ax.axhline(0,color=ink,lw=.7)
    fig,ax=plt.subplots(figsize=(10,4))
    for i in range(2): bars(ax,values(str(i),'EPA_macro'),np.arange(7),i,1000)
    ax.set_xticks(range(7),order)
    ax.set_ylabel('Macro EPA difference × 1,000')
    ax.legend()
    save('03_epa','Change from C000  /  paired 95% recording intervals')
    fig,axs=plt.subplots(1,3,figsize=(11,4),sharey=True)
    sh=rows('shapley_contributions')
    for ax,m in zip(axs,['car_EPA','pedestrian_EPA','EPA_macro']):
        for i in range(2):
            bars(ax,[r for r in sh if r['seed']==str(i) and r['metric']==m and r['factor'] in 'PVH'],np.arange(3),i,1000)
        ax.set_xticks(range(3),list('PVH'))
        ax.set_title(m)
    axs[0].legend()
    axs[0].set_ylabel('Contribution × 1,000')
    save('04_shapley','Mean marginal EPA contributions  /  six orders')
    fig,axs=plt.subplots(2,2,figsize=(11,7))
    for row,c in zip(axs,C):
        for ax,f in zip(row,['minADE','minFDE']):
            for i in range(2): bars(ax,values(str(i),'full_'+c+'_'+f),np.arange(7),i,100)
            ax.set_xticks(range(7),order,rotation=25)
            ax.set_title(c+'  /  '+f)
            ax.set_ylabel('Difference (cm)')
    axs[0,0].legend()
    save('05_errors','Complete futures vs C000  /  lower is better')
    fig,axs=plt.subplots(2,1,figsize=(11,6))
    for ax,c in zip(axs,C):
        points=[p for pair in zip(*[values(s,'full_'+c+'_MR') for s in '01']) for p in pair]
        for field,color,sign in [('improved',green,1),('worse',red,-1)]:
            ax.bar(range(14),[sign*100*p[field] for p in points],color=color,label=field)
        ax.axhline(0,color=ink,lw=.6)
        ax.set_xticks(range(14),[k+'\n'+s for k in order for s in '01'],fontsize=8)
        ax.set_ylabel(c+' (%)')
        ax.legend(ncol=2,loc='upper left')
    save('06_mr','Path miss transitions vs C000  /  gains above zero, losses below')
    b=read(D/'bottleneck.json')['A0']
    sc=read(D/'screen.json')
    diagram('10_decision','Research priority  /  development validation only',[
        ('PVH vs C',f"Mean macro gain {sc['PVH111-C000']['mean']:.6f} < 0.005"),
        ('History after PV',f"Mean macro gain {sc['PVH111-PV110']['mean']:.6f} < 0.001"),
        ('Position',f"Mean macro gain {sc['P100-C000']['mean']:.6f} < 0.002"),
        ('No center',f"{b['car']['gt_breakdown']['no_center']:,} car and {b['pedestrian']['gt_breakdown']['no_center']:,} pedestrian GT observations"),
        ('Priority E','Test persistent detection under intermittent visibility')])


def cases():
    a=dict(np.load(W/'cohort.npz'))
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex='row',sharey='row')
    chosen=[]
    for row,c in zip(axs,C):
        ix=np.where((a['cls']==c)&a['full']&(a['angle']>=30)&a['support'])[0]
        i=ix[np.argmin(abs(a['speed'][ix]-np.median(a['speed'][ix])))]
        chosen.append(dict(cls=c,token=str(a['token'][i]),row=int(a['gtrow'][i]),angle=float(a['angle'][i]),
                           speed=float(a['speed'][i]),eligible=len(ix)))
        p=a['center'][i]
        for ax,k in zip(row,['A0','C000_0','PVH111_0']):
            for y in np.load(W/(k+'.npy'),mmap_mode='r')[a['index'][i]]:
                ax.plot(*(y-p).T,color=blue,alpha=.68,lw=1.25)
            ax.plot(*(a['gt'][i]-p).T,'o-',ms=3,color=red,label='GT future')
            ax.plot(*(a['h'][i,1,:4,:2]-p).T,'s--',ms=3,color=green,label='GT history')
            ax.scatter(*(a['pred'][i]-p),marker='x',color=ink,label='Detection')
            ax.set_title(c+'  /  '+k)
            ax.set_aspect('equal',adjustable='box')
            ax.grid(alpha=.2)
            ax.set_xlabel('LiDAR x (m)')
        row[0].set_ylabel('LiDAR y (m)')
    axs[0,0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
    write(D/'cases.json',chosen)
    save('08_cases','Turning targets at median speed  /  all six modes in blue, GT-centered axes')
    fig,axs=plt.subplots(2,2,figsize=(10,6))
    data=rows('complex_scene_results')
    for row,c in zip(axs,C):
        for ax,x,unit in zip(row,['position','velocity'],['m','m/s']):
            for k,col in zip(['A0','C000_0','PVH111_0'],[ink,blue,red]):
                g=[r for r in data if r['group'].startswith(x+'_') and 'NA' not in r['group'] and r['cls']==c and r['model']==k]
                ax.plot(range(4),[float(r['minFDE']) for r in g],'o-',color=col,label=k)
            ax.set_xticks(range(4),[r['group'].split('_')[1]+'\nn='+r['n'] for r in g])
            ax.set_title(c+'  /  '+x+' error, bin start ('+unit+')')
            ax.set_ylabel('minFDE (m)')
    axs[0,1].legend()
    save('09_bins','Perception error vs forecasting error  /  descriptive strata')


def curves():
    fig,axs=plt.subplots(2,2,figsize=(10,6))
    for row,c in zip(axs,C):
        for ax,f in zip(row,['minFDE','EPA']):
            data=[r for r in rows('history_noise_sensitivity') if r['cls']==c]
            clean=np.mean([float(r[f]) for r in data if r['op']=='clean'])
            gap=np.mean([float(r[f+'_minus_R']) for r in data if r['op']=='clean'])
            ax.axhline(clean-gap,color=ink,lw=1,ls='--',label='R')
            for kind,col,marker in zip(['iid','drift','bias'],[red,blue,green],['o','s','x']):
                y=[clean]+[np.mean([float(r[f]) for r in data if r['op']==kind+str(cm)]) for cm in (5,10,20,50,100)]
                ax.plot([0,.05,.1,.2,.5,1],y,marker+'-',label=kind,color=col,lw=1.3)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            ax.set_title(c+'  /  '+f)
            ax.set_xlabel('Per-axis noise SD (m)')
    axs[0,0].legend(ncol=2,fontsize=8)
    save('07_noise','Frozen H001  /  two-seed mean, full-future minFDE and native EPA')


if __name__=='__main__':
    overview()
    cases()
    curves()
