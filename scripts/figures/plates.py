"""Vector plates at final print size. Requires Times New Roman."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.font_manager import findfont
from PIL import Image
R=Path(__file__).resolve().parents[2];D=R/'results/v1_4_0';O=R/'figures';O.mkdir(exist_ok=True)
assert findfont('Times New Roman',fallback_to_default=False)
ink='#142f3b';teal='#009285';red='#af451e';blue='#22569e';gold='#be831d'
C=[ink,red,teal,blue,gold,'#602d5f','#81ae91','#071311']
M='os^DvxP*';L=['-','--','-.',':']
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.6,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.titleweight':'bold','axes.titlesize':10,'axes.titlepad':10,'axes.labelpad':4,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'legend.fontsize':8.3,'pdf.fonttype':42,'lines.linewidth':1.25,'lines.markersize':4.4,'savefig.dpi':600})
W=159.2/25.4
def read(n):return pd.read_csv(D/(n+'.csv'),keep_default_na=False)
def start(h=395):
    global fig,H
    H=h;fig=plt.figure(figsize=(W,h/72))
def txt(x,y,t,s=9,b=False,c=ink,ha='left'):
    fig.text(x/451,1-y/H,t,fontsize=s,va='center',ha=ha,color=c,weight='bold' if b else 'normal')
def axis(x,y,w,h,title='',yl='',xl='',proj=None):
    a=fig.add_axes([x/451,1-(h+y)/H,w/451,h/H],projection=proj)
    if title:a.set_title(title,loc='left')
    a.set(ylabel=yl,xlabel=xl)
    if not proj:a.grid(axis='y',color='#dbe3e6',lw=.5);a.set_axisbelow(True)
    return a
def legend(handles,y,n=None):
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,1-y/H),ncol=n or len(handles),columnspacing=1.3,handlelength=2.3,handletextpad=.5)
def line(a,x,y,i,label='',err=None):
    kw=dict(color=C[i],marker=M[i],ls=L[i%4],label=label,mfc='white' if i%2 else C[i])
    if err is None:return a.plot(x,y,**kw)[0]
    return a.errorbar(x,y,yerr=err,capsize=2,**kw)
def finish(n):
    name='Fig'+str(n) if n<=8 else 'ED_Fig'+str(n-8)
    for ext in ['pdf','png']:fig.savefig(O/(name+'.'+ext),metadata={'Creator':'Forest biomass flux study'} if ext=='pdf' else {'Software':'Forest biomass flux study'})
    plt.close(fig);print(name,flush=True)
protocol=['regional','forward','double','control','buffer','LOCO'];labs=['2°','Time','Both','Size','500 km','LOCO']
def f1():
    start(388)
    a=axis(0,0,451,388);a.set(xlim=(0,451),ylim=(388,0));a.axis('off')
    def box(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,fc='white' if c=='white' else '#eef4fa',ec='#b7c8cf',lw=.6))
    def arrow(x,y,X,Y):a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=9,color=ink,lw=.85))
    def cube(x,y,c,w=15,h=30):
        for poly,alpha in [([(0,0),(7,-5),(w+7,-5),(w,0)],.38),([(w,0),(w+7,-5),(w+7,h-5),(w,h)],.95),([(0,0),(w,0),(w,h),(0,h)],.68)]:
            a.add_patch(Polygon(np.array(poly)+[x,y],fc=c,alpha=alpha,ec=ink,lw=.7))
    def tile(i,x,y):
        q=axis(x,y,42,35);q.imshow(Image.open(D/f'tile{i}.png'),interpolation='nearest');q.set(xticks=[],yticks=[])
        for spine in q.spines.values():spine.set_visible(True)
    box(4,4,134,253,'#eef4fa');box(145,4,302,253,'#f0f7f4')
    txt(12,17,'A   Annual inputs',11,True);txt(155,17,'B   Three estimators of gain and mortality',11,True)
    for i,label in enumerate(['2006 EVI / GPP','2013 Loss / fire','2017 VPD','2021 Cover']):
        tile(i,13,31+i*54);txt(11,73+i*54,label,8)
        arrow(58,49+i*54,85,107+i*12)
    for i in range(3):cube(85+i*7,105-i*4,blue,13,51)
    txt(89,173,'16 years',8.5,True);txt(78,189,'Site covariates',8);txt(14,248,'Coordinates excluded',9,True)
    for i,(model,body,link) in enumerate([('P1   XGBoost','Diagonal Gauss–Newton','exp'),('P2   ResNet','Gated residual blocks','softplus'),('P3   Temporal network','Dilations 1, 2 and 4','softplus')]):
        y=36+56*i;arrow(123,127,154,y+19);box(156,y,151,43,'white')
        cube(163,y+12,C[i+1],9,22)
        txt(186,y+10,model,9,True);txt(186,y+22,body,8);txt(186,y+34,'Link   '+link,8)
        arrow(309,y+20,331,112)
    cube(333,99,teal,20,32);txt(332,146,'P4',10,True);txt(325,159,'Mean',8)
    for i,label in enumerate(['Gain   p','Loss   m','Total   p + m']):
        tile(4+i,393,35+56*i);txt(414,78+56*i,label,8.4,True,ha='center');arrow(362,111,390,52+56*i)
    txt(158,213,'Net   p − m                         Turnover   p + m',11,True)
    txt(158,235,'P4 averages the three positive predictions for each component.',9)
    box(4,266,443,93,'#fdf6e9')
    txt(14,280,'C   Joint objective',11,True)
    txt(14,302,'Tweedie (q = 1.25) for gain    +    Poisson for mortality',11,True)
    txt(14,322,'+  0.25 H₁.₅ (p − m − N)    +    0.10 H₂.₀ (p + m − T)',11,True)
    txt(14,344,'H denotes Huber loss. N and T are observed net change and turnover.',9)
    txt(6,375,'Eastern North America     32–38.5° N, 80–88° W     •     Illustrative 0.5° tiles',9)
    finish(1)
def f2():
    start(405)
    x=read('mrv_pareto_v1_4_0')
    a=axis(45,29,382,126,'a   Cost and certainty across 13 monitoring designs','Certainty (%)','Cost (US$ per hectare per year)')
    a.set_xscale('log');a.set(xlim=(.012,460),ylim=(60,102),xticks=[.02,.1,1,10,100],xticklabels=['0.02','0.10','1','10','100'])
    v=x[x.empirical_front==1];a.plot(v.cost,v.certainty,color=ink)
    hs=[]
    for i,(k,label) in enumerate(zip(x.evidence_class.unique(),['Held out','Sensitivity','External proxy'])):
        v=x[x.evidence_class==k];hs.append(a.plot(v.cost,v.certainty,ls='none',marker=M[i],c=C[i],label=label,mfc='white' if i else ink)[0])
    for v,(dx,dy) in zip(x.itertuples(),[(-6,7),(-18,3),(5,-8),(-20,6),(3,-15),(6,6),(-3,-15),(-20,7),(-1,8),(-4,-14),(-6,7),(-5,-14),(-6,7)]):
        a.annotate(v.id,(v.cost,v.certainty),xytext=(dx,dy),textcoords='offset points')
    legend(hs,200)
    a=axis(45,244,382,119,'b   Simulated retention over 5–10 years','Retained (%)')
    v=read('deductions').query("window=='inclusive' and subset=='sink'")
    for i,k in enumerate(['VM','ART']):
        bars=a.bar(np.arange(2)+(i-.5)*.28,v[k],.26,color=[ink,'#97c8bc'][i],ec=ink,hatch=['','///'][i],lw=.6)
        a.bar_label(bars,fmt='%.1f',padding=3)
    a.set(ylim=(0,100),xticks=[0,1],xticklabels=['2° block floor','10,000 ha covariance'])
    txt(226,394,'Solid   VM0047-shaped                  Hatched   ART TREES-shaped',9,ha='center')
    finish(2)
def f3():
    start(490)
    v=read('areas').query("window=='full'")
    a=axis(42,32,166,145,'a   Conditional area model','Net RMSE','Area (ha)')
    a.set_xscale('log');a.set_yscale('log');a.set_xticks([.1,10,1000,100000],['0.1','10','1,000','100,000'])
    a.set_yticks([.01,.1,1,10],['0.01','0.1','1','10'])
    hs=[a.plot(v.area,v[k],color=C[i],ls=L[i],label=l)[0] for i,(k,l) in enumerate([('sigma','Covariance'),('iid','Independent')])]
    b=axis(262,32,173,145,'b   Spatial dependence','Semivariance','Distance (km)')
    v=read('variograms');z=read('ranges')
    for i,k in enumerate(['P','M','Net']):
        u=v.query("window=='full' and group=='all' and target==@k")
        t=z.query("window=='full' and group=='all' and target==@k").iloc[0]
        h=np.linspace(0,1500,101);q=np.minimum(h/t.km,1)
        b.plot(h,t.nugget+(t.sill-t.nugget)*(1.5*q-.5*q**3),ls=L[i],c=C[i])
        hs.append(b.plot(u.h,u.gamma,M[i],color=C[i],label=k)[0])
    legend(hs,223)
    txt(225,242,'926,853 of 4,054,128 pairs within 1,500 km     •     Net range by direction (km)   '+ '    '.join(k+'  %.0f'%z.query("group==@k and target=='Net'").km.iloc[0] for k in ['NS','EW']),8.6,ha='center')
    a=axis(42,282,166,132,'c   Aggregation ladders','Net MAE','Grid width (degrees)')
    v=read('scales');hs=[]
    for i,k in enumerate(['B1','B2','B3','P1','P4']):
        u=v[v.arm==k].copy()
        u['g']=u.scale.str.replace('deg','').replace('plot','0').astype(float);u=u.sort_values('g')
        hs.append(line(a,range(6-len(u),6),u.mae,i,k,u.mae_se))
    a.set_xticks(range(6),['Plot','0.1','0.25','0.5','1','2'])
    b=axis(262,282,173,132,'d   Net error components','Mean squared error')
    v=read('metrics').query("target=='Net' and arm=='P4'")
    for i,k in enumerate(['S','W']):
        hs.append(b.bar(range(6),v[k],bottom=0 if i==0 else v.S,color=[ink,'#96c7c1'][i],label=['Block','Within'][i]))
    b.set_xticks(range(6),labs,rotation=32,ha='right')
    legend(hs,475)
    finish(3)
def f4():
    start(471)
    a=axis(45,32,162,131,'a   Continental adaptation','Net R²','Calibration blocks')
    v=read('adapt').query("arm=='A3_Finetune_P4_Fusion' and continent in ['NA','EA']")
    hs=[]
    for i,k in enumerate(['NA','EA']):
        u=v[v.continent==k];hs.append(line(a,range(5),u.net_r2_mean,i,k,u.net_r2_sd))
    a.set_xticks(range(5),['3','5','10','25','50'])
    txt(43,209,'NA  0.113     EA  0.560 (92.6% of control)',8.6)
    txt(43,222,'Eight draws per point, bars show SD',8.6)
    b=axis(263,32,172,131,'b   Cross-calibration','90% coverage (%)')
    v=read('coverage').query("scale==0 and level==0.9")
    for i,k in enumerate(['P','M','Net','Turnover']):
        hs.append(b.bar(np.arange(6)+(i-1.5)*.21,v[v.target==k].coverage*100-89,.2,bottom=89,color=[ink,red,'#84aba5','#e7d2a6'][i],label=k))
    b.set_ylim(89,91);b.set_xticks(range(6),labs,rotation=32,ha='right')
    b.axhline(90,c=ink,lw=.7,ls=':')
    legend(hs,246)
    a=axis(45,286,162,126,'c   Mortality tail','Coverage (%)','Reserve scheme')
    b=axis(263,286,172,126,'d   Exposure stress','ART-shaped retention (%)','Triggered share (%)')
    hs=[]
    for i,k in enumerate(['regional','buffer']):
        v=read('reserve').query("target=='M' and protocol==@k")
        hs.append(line(a,range(4),v['tail']*100,i,['Regional','Isolated'][i]))
        v=read('exposure').query("protocol==@k and buffer==1")
        line(b,100*v.share,v.ART,i)
    a.set_xticks(range(4),['S0','S1','S2','S3']);b.set_xticks([0,10,35,100]);legend(hs,460)
    finish(4)

def world(y):
    a=axis(40,y,371,185,proj='mollweide');a.set(xticks=[],yticks=[])
    for q in json.loads((D/'land.json').read_text()):
        x,z=np.radians(q).T
        if np.max(abs(np.diff(x)))<4:a.fill(x,z,fc='#e4e8e8',ec='#98acaf',lw=.32)
    a.set_facecolor('#fafcfd')
    return a
def f5():
    start(516)
    v=read('map')
    txt(15,13,'a   Mean predicted woody net change across 2,848 cells',11,True)
    a=world(27)
    sc=a.scatter(np.radians(v.lon),np.radians(v.lat),c=v.net,s=3,cmap='viridis',vmin=-3,vmax=7,lw=0)
    cb=fig.colorbar(sc,cax=fig.add_axes([.25,.561,.50,.014]),orientation='horizontal',extend='both')
    cb.set_label('Net (Mg AGB ha⁻¹ yr⁻¹)')
    txt(15,282,'b   Hidden turnover at 0.5°',11,True)
    a=world(294);hs=[]
    for i,(x,y,k) in enumerate([(1,0,'Predicted only'),(0,1,'Conditioned only'),(1,1,'Both screens')]):
        u=v[(v.predicted==x)&(v.conditioned==y)]
        hs.append(a.scatter(np.radians(u.lon),np.radians(u.lat),s=9,marker=M[i],lw=.2,c=C[i],label=k+'  '+str(len(u))))
    legend(hs,495)
    txt(225,509,'Predicted screen    394 cells      Precision  0.482      Recall  0.529      F1  0.505',8.6,ha='center')
    finish(5)
def f6():
    start(540)
    for j,(title,k) in enumerate(zip(['a   Net absolute error','b   Net skill','c   Near-zero turnover ≥ 7','d   Near-zero turnover ≥ Q75'],['mae','r2','auc','auc'])):
        a=axis(46+219*(j%2),35+240*(j//2),170,176,title,['MAE','R²','AUROC','AUROC'][j])
        v=read('metrics').query("target=='Net'") if j<2 else read('auroc').query("threshold=='seven'" if j==2 else "threshold=='Q75'")
        hs=[]
        for i,arm in enumerate(['B0','B1','B2','B3','P1','P2','P3','P4']):
            u=v[v.arm==arm]
            if not len(u):continue
            pos=np.arange(6)+(i-3.5)*.098
            a.vlines(pos,u[k+'_lo'],u[k+'_hi'],lw=.78,color=C[i])
            hs.append(a.plot(pos,u[k],marker=M[i],ls=L[i%4],lw=.65,ms=3.4,c=C[i],label=arm,mfc='white' if i%2 else C[i])[0])
        a.set_xticks(range(6),labs,rotation=35,ha='right')
        if j==0:legend(hs,507)
    txt(225,528,'Intervals resample 2° blocks in 1,000 matched draws. B1 and B2 predict net only.',9,ha='center')
    finish(6)
def f7():
    start(461)
    for i,k in enumerate(['Drought','Loss','Fire','GPP']):
        a=axis(50+217*(i%2),29+186*(i//2),163,132,'abcd'[i]+'   '+['Hot drought','Canopy loss','Fire','Productivity'][i],'Prediction change')
        v=read('impulses').query('shock==@k')
        hs=[]
        for j,t in enumerate(['P','M','Net']):
            u=v[v.target==t];hs.append(line(a,u.lag,u['mean'],j,t,u.se))
        a.axhline(0,c=ink,lw=.5);a.set_xticks(range(10))
    legend(hs,383)
    txt(225,404,'Years before closure   •   one block-clustered SE',9,True,ha='center')
    for i,v in enumerate(u.itertuples()):
        txt(28+44*i,425,str(i),9,True,ha='center')
        txt(28+44*i,443,f'{v.n:,}',8.4,ha='center')
    finish(7)
def f8():
    start(358)
    v=read('fluxnet')
    a=axis(51,35,370,96,'a   Within-tower anomalies    •    83 towers, 802 windows','Woody target','Spearman correlation with three-year −NEE')
    for i,x in enumerate(v.itertuples()):a.errorbar(x.rho,2-i,xerr=[[x.rho-x.lo],[x.hi-x.rho]],color=C[i],fmt=M[i],capsize=4)
    a.set(yticks=range(3),yticklabels=['Net','M','P'],ylim=(-.5,2.5),xlim=(-.22,.28));a.axvline(0,ls='--',color=ink,lw=.75)
    txt(225,181,'Tower exchange in Mg C ha⁻¹ yr⁻¹       •       Woody predictions in Mg AGB ha⁻¹ yr⁻¹',9,ha='center')
    a=axis(51,225,370,99,'b   Pantropical censuses    •    431 plots, 1,014 intervals','Mg AGB ha⁻¹ yr⁻¹')
    v=read('hubau').query("era=='Post_2000'")
    for i,row in enumerate(v.itertuples()):
        bars=a.bar(np.arange(4)+.32*(i-.5),[row.mean_P,row.mean_M,row.mean_Net,row.mean_Turnover],.3,fc=[ink,'#97c8bc'][i],ec=ink,hatch=['','///'][i],lw=.6)
        a.bar_label(bars,fmt='%.2f',padding=2)
    a.set(xticks=range(4),xticklabels=['Gain','Mortality','Net','Turnover'],ylim=(0,13))
    txt(225,351,'Solid   Africa (188 plots)                   Hatched   Amazon (243 plots)',8.6,ha='center')
    finish(8)
def f9():
    start(377)
    a=axis(47,30,378,114,'a   NEON    •    same 134 plots at 13 sites','Net RMSE')
    v=read('neon').query("analysis=='neon_net' and n==134")
    p,q=v.rmse.astype(float)
    a.set(xlim=(-.3,1.3),ylim=(22,29),xticks=[0,1],xticklabels=['Satellite hurdle','Repeat airborne laser scanning'])
    a.annotate('',xy=(1,q),xytext=(0,p),arrowprops=dict(arrowstyle='->',lw=1.5,color=teal,shrinkB=4))
    for i,h in enumerate([p,q]):
        a.plot(i,h,M[i],color=C[i]);a.annotate('%.2f'%h,(i,h),xytext=(0,8),ha='center',textcoords='offset points')
    a=axis(47,204,378,118,'b   P4 at fixed 0.5° support    •    remeasurement windows','Net MAE','Mean interval (years)')
    v=read('windows').iloc[:4]
    a.fill_between(range(4),v.mae_lo,v.mae_hi,color='#d6e7eb');line(a,range(4),v.mae,0)
    a.set_xticks(range(4),v.window)
    txt(225,368,'Shading gives the central 95% of 1,000 block draws.',8.6,ha='center')
    finish(9)
def f10():
    start(427)
    txt(15,14,'a   Out-of-sample net intervals    •    395 blocks',11,True)
    a=world(28);v=read('block_map');hs=[]
    for i,k in enumerate([1,0]):
        u=v[v.covered==k]
        hs.append(a.scatter(np.radians(u.lon),np.radians(u.lat),s=10,marker=M[i],color=C[i],label=['Covered','Missed'][i]+'   '+str(len(u))))
    legend(hs,229)
    a=axis(55,272,360,99,'b   Regional coverage and sample size','Covered (%)')
    u=v.assign(region=np.select([v.lon.lt(-30)&v.lat.gt(10),v.lon.gt(-30)&v.lat.gt(25)],['North America','Northern Eurasia'],'Other')).groupby('region').covered.agg(['size','mean'])
    a.bar(range(3),u['mean']*100,color=[teal,ink,red],width=.52)
    a.axhline(90,ls='--',color=ink,lw=.8)
    a.set(ylim=(0,105),xticks=range(3),xticklabels=[f'{k}  ({n})' for k,n in zip(u.index,u['size'])])
    txt(225,407,'Nominal  90%           Observed  90.38%           Mean full width  5.69 Mg AGB ha⁻¹ yr⁻¹',9,ha='center')
    finish(10)
for i in map(int,sys.argv[1:] or range(1,11)):globals()['f'+str(i)]()

