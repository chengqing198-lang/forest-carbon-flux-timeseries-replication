"""Rebuild every analysis from archived predictions, sufficient statistics and ancillary inputs."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,argparse,shutil
from scipy.stats import spearmanr
from scipy.optimize import least_squares
from sklearn.metrics.pairwise import haversine_distances
D=Path(__file__).resolve().parents[2]/'results/v1_4_0'
F=pd.read_parquet(D/'fold_assignments.parquet')
R=json.loads((D/'FULL_RECEIPT.json').read_text())
def save(n,a):
    pd.DataFrame(a).to_csv(D/(n+'.csv'),index=False,float_format='%.12g')
def get(n):return pd.read_csv(D/(n+'.csv'),keep_default_na=False)
def check(f,h):assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
def core(b,y,p):
    e=p-y
    return pd.DataFrame(dict(b=b,n=1,y=y,y2=y*y,a=abs(e),e=e,e2=e*e)).groupby('b').sum()
def weights(n):
    return np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,1000)])
def stats(x):
    n,y,y2,a,e,e2=(weights(len(x))@x.to_numpy(float)).T
    return dict(mae=a/n,rmse=np.sqrt(e2/n),bias=e/n,r2=1-e2/np.maximum(y2-y*y/n,1e-12))
def ci(vals):
    out={}
    for k,v in vals.items():
        out[k]=v[0]
        out[k+'_lo'],out[k+'_hi']=np.nanquantile(v[1:],[.025,.975])
        out[k+'_se']=np.nanstd(v[1:],ddof=1)
    return out
def prepare(data,bundle):
    for k,h in R['config']['data_sha256'].items():check(data/k,h)
    for k,h in R['output_sha256'].items():check(bundle/k,h)
    raw=pd.read_parquet(data/'gfb3_clean_intervals_2001_2024.parquet')
    cube=pd.read_parquet(data/'gfb3_05deg_annual_cube_2001_2024.parquet').sort_values(['cell_id','year'])
    u=raw.merge(F[['cell_id','t2_yr']])
    t=u[u.t2_yr>2016];w=u[u.t2_yr<=2016]
    print('transfer',len(u),len(t),sum(t.t1_yr<=2016),len(set(t.cell_id)&set(w.cell_id)),len(set(t.PlotID_public)&set(w.PlotID_public)))
    residual=raw.AGB2.astype(float)-raw.AGB1-raw.AGB_U-raw.AGB_R+raw.AGB_M
    audit=dict(intervals=len(raw),continents=raw.CONTINENT.value_counts().to_dict(),matched=int(raw.in_cube.sum()),panel=len(u),post=len(t),early_starts=int(sum(t.t1_yr<=2016)),common_cells=len(set(t.cell_id)&set(w.cell_id)),common_plots=len(set(t.PlotID_public)&set(w.PlotID_public)),max_stock=residual.abs().max(),max_rate=(residual/raw.dY).abs().max())
    (D/'inventory.json').write_text(json.dumps(audit,indent=2))
    dy=F.merge(u.groupby(['cell_id','t2_yr']).dY.mean().reset_index()).dY.to_numpy(float)
    yr=np.arange(2001,2025);end=F.t2_yr.to_numpy()[:,None]
    win=(yr<=end)&(yr>=np.rint(end-dy[:,None]))
    ix=pd.Index(cube.cell_id.unique()).get_indexer(F.cell_id)
    def annual(k):return cube[k].to_numpy(float).reshape(-1,24)[ix]
    h=0;valid=win.copy()
    for k,sign in zip(['tmax_C','vpd_max_kpa','sw_min'],[1,1,-1]):
        a=annual(k);valid&=np.isfinite(a)
        base=np.where(yr<=np.minimum(end,2016),a,np.nan)
        base[~np.isfinite(base).any(1)]=0
        sd=np.nanstd(base,axis=1,keepdims=True)
        h+=np.divide(sign*(a-np.nanmean(base,axis=1,keepdims=True)),sd,out=np.zeros_like(a),where=(sd>1e-10)&np.isfinite(a))
    save('signals',dict(dy=dy,met_valid=valid.any(1).astype(int),loss_valid=(~(win&~np.isfinite(annual('loss'))).any(1)).astype(int),fire=((annual('fire')==1)&win).any(1).astype(int),hdi=np.where(valid.any(1),np.where(win,h,-np.inf).max(1),0),loss=np.nan_to_num(np.where(win,annual('loss'),0).sum(1),nan=0)))

    x=pd.read_parquet(bundle/'v1_4_0_474k_ladder_oof.parquet')
    assert x.block_2deg.nunique()==611 and x.groupby('block_2deg').fold_id.nunique().max()==1
    parts=[]
    for row in get('v1_4_0_6tier_ladder').query('target=="Net_yr"').itertuples():
        g=row.grid_deg; arm=row.arm
        p=x[arm if arm[:2] in ('B1','B2') else arm+'__Net_yr'].values
        y=x.truth__Net_yr.values;b=x.block_2deg.values
        if g:
            v=pd.DataFrame(dict(b=b,y=y,p=p)).groupby([np.floor(x.LAT/g),np.floor(x.LON/g)])
            z=v.mean()[v.size()>=row.min_plots]
            assert v.b.nunique().max()==1
            b,y,p=z.values.T
        c=core(b,y,p)
        np.testing.assert_allclose(stats(c)['mae'][0],row.mae,atol=1e-6)
        parts.append(c.reset_index().assign(scale=row.scale,arm=arm))
    save('ladder_blocks',pd.concat(parts))
def auc(b,y,p):
    idx=np.argsort(p);y=y[idx];p=p[idx]
    last=np.r_[np.flatnonzero(np.diff(p)),len(y)-1]
    inv=np.unique(b,return_inverse=True)[1][idx]
    W=weights(inv.max()+1)[:,inv]
    a=(W*y).cumsum(1)[:,last];c=(W*(1-y)).cumsum(1)[:,last]
    with np.errstate(invalid='ignore',divide='ignore'):
        return (np.diff(a,prepend=0)*(.5*(c+np.roll(c,1,axis=1)* (np.arange(len(last))>0)))).sum(1)/(a[:,-1]*c[:,-1])
def grid(f,g):return (f.lat//g)*10000+f.lon//g
def quant(a,level):
    k=int(np.ceil((len(a)+1)*level))
    return np.sort(a,axis=0)[k-1] if k<=len(a) else np.full(a.shape[1],np.inf)
def split(block):
    codes=np.unique(block,return_inverse=True)[1]
    labels=np.random.default_rng(42).permutation(codes.max()+1)[codes]%5
    for i in np.unique(labels):yield labels!=i,labels==i
def cover(name,f,y,p,members):
    for g in [0,.5,1,2,4]:
        if g:
            key=grid(f,g).values
            def agg(a):return pd.DataFrame(a).groupby(key).mean().values
            yy,pp=agg(y),agg(p);mm=np.array([agg(x) for x in members])
            meta=f.groupby(key).mean(numeric_only=True)
        else:yy,pp,mm,meta=y,p,members,f
        blocks=grid(meta,max(g,2)).values
        s=mm.std(0)+.15;score=abs(yy-pp)/s
        for lev in [.8,.9,.95]:
            width=np.zeros_like(s)
            for tr,te in split(blocks):
                assert not set(blocks[tr])&set(blocks[te])
                width[te]=s[te]*quant(score[tr],lev)
            ok=abs(yy-pp)<=width
            for j,k in enumerate(targets):
                calibration.append(dict(protocol=name,scale=g,level=lev,target=k,n=len(yy),coverage=ok[:,j].mean(),width=2*width[:,j].mean()))
            if name=='regional' and g==2 and lev==.9:
                save('block_map',dict(block=meta.block_2deg,lat=meta.lat,lon=meta.lon,net=yy[:,2],pred=pp[:,2],half=width[:,2],covered=ok[:,2].astype(int)))
def deduct(hw,mu,risk=0):
    v=hw/mu
    return dict(relative=v,VM=100*max(0,(1-max(0,v-.1) if v<=1 else 0)-risk),ART=100*max(0,1-.524417*v/1.645006-risk))
def sw(e,b):
    a=pd.Series(e).groupby(np.asarray(b)).transform('mean').values
    return np.mean(a*a),np.mean((e-a)**2)
def reserve(name,f,y,p,sd,splits=None):
    z=np.column_stack([f.fire,f.hdi,f.loss,p[:,1],sd[:,1:3]])
    z[f.met_valid==0,1]=-np.inf
    z[f.loss_valid==0,2]=-np.inf
    s=sd[:,1:3]+.15
    e=p[:,1:3]-y[:,1:3]
    win=f.dy.between(5,10).values
    mu=y[win&(y[:,2]>0),2].mean()
    floor=np.sqrt(sw(e[win,1],f.block_2deg.values[win])[0])
    for i in range(4):
        flag=np.zeros(len(f),bool);w=np.zeros_like(s);base=w.copy()
        for tr,te in (split(f.block_2deg) if splits is None else splits):
            assert not set(f.block_2deg[tr]) & set(f.block_2deg[te])
            cut=[np.quantile(a[np.isfinite(a)],q) for a,q in zip(z[tr,1:].T,[.85,.9,.8,.8,.8])]
            climate=(z[:,0]==1)|(z[:,1:3]>=cut[:2]).any(1)
            risk=(z[:,3:]>=cut[2:]).any(1)
            hot=[np.zeros(len(f),bool),climate,risk,climate|risk][i]
            flag[te]=hot[te]
            score=np.abs(e[tr])/s[tr]
            q=quant(score[~hot[tr]],.9)
            q2=quant(score[hot[tr]],.95) if i else q
            base[te]=q*s[te];w[te]=s[te]*np.where(hot[te,None],q2,q)
        assert np.isfinite(w).all() and (w>0).all()
        tail=y[:,1]>=np.quantile(y[:,1],.9)
        for j,k in enumerate(['M','Net']):
            ok=abs(e[:,j])<=w[:,j]
            miss=np.maximum(e[:,j]*[-1,1][j]-w[:,j],0)
            reserve_rows.append(dict(protocol=name,scheme='S'+str(i),target=k,n=len(f),trigger=flag.mean(),coverage=ok.mean(),tail=ok[tail].mean(),width=2*w[:,j].mean(),miss=miss.mean(),tail_miss=miss[tail].mean()))
        if i==3:
            a=win&flag;c=win&~flag
            extra=np.maximum(w[a,1]-base[a,1],0).mean()
            for share in [0,.1,.35,1]:
                for buffer in [0,1]:
                    risk=buffer*((1-share)*miss[c].mean()+share*miss[a].mean())/mu
                    exposure.append(dict(protocol=name,share=share,buffer=buffer,floor=floor,mu=mu,extra=extra,risk=risk,hot=a.sum(),cold=c.sum(),**deduct(1.645006*floor+share*extra,mu,risk)))

def spherical(h,r):
    t=np.minimum(h/r,1)
    return 1.5*t-.5*t**3
def geo(label,f,y,p):
    frame=f[['lat','lon','cell_id','fire','loss','block_2deg']].copy()
    frame['mort']=y[:,1]
    for j,k in enumerate(targets[:3]):frame[k]=p[:,j]-y[:,j]
    c=frame.groupby('cell_id').mean()
    lat,lon=np.radians(c[['lat','lon']].values).T
    dist=haversine_distances(np.c_[lat,lon])*6371
    i,j=np.where(np.triu(dist<=1500,1));h=dist[i,j]
    if label=='full':
        print('pairs',len(i),flush=True)
        assert len(i)==926853
    xyz=np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
    mid=xyz[i]+xyz[j];ml=np.arctan2(mid[:,1],mid[:,0]);chord=xyz[j]-xyz[i]
    east=abs(-np.sin(ml)*chord[:,0]+np.cos(ml)*chord[:,1])/np.linalg.norm(chord,axis=1)
    dec=frame.mort>=frame.mort.quantile(.9)
    fire=frame.fire>0
    forest=frame.loss>=frame.loss.quantile(.9)
    bins=np.searchsorted([65,110,160,220,300,400,520,650,800,1000,1250],h,'right')
    for group,sel in dict(all=None,NS=None,EW=None,normal=~dec,tail=dec,fire=fire,quiet=~fire,loss=forest).items():
        if group!='all' and label!='full':continue
        sub=c if sel is None else frame[sel].groupby('cell_id').mean().reindex(c.index)
        ok=sub.mort.notna().values
        use=ok[i]&ok[j]
        if group=='NS':use&=east<=.5
        if group=='EW':use&=east>=np.cos(np.pi/6)
        a,b,u=i[use],j[use],bins[use]
        if len(a)<20:continue
        ids=np.unique(np.r_[a,b]);bc=np.unique(c.block_2deg.values[ids],return_inverse=True)[1]
        codes=np.zeros(len(c),int);codes[ids]=bc
        # Compress all pairs in each block pair and lag for resampling.
        key,inv=np.unique((codes[a]*len(c)+codes[b])*12+u,return_inverse=True)
        aa,bb=key//12//len(c),key//12%len(c)
        def pack(x):return np.bincount(inv,x)
        count=pack(None);ds=pack(h[use])
        W=weights(max(bc)+1)[:201]
        for k in (targets[:3] if label=='full' else ['Net']):
            v=sub[k].values;var=v[ok].var()
            diff=pack(.5*(v[a]-v[b])**2)
            fits=[]
            for rep,w in enumerate(W):
                wt=w[aa]*w[bb]
                def total(x):return np.bincount(key%12,x*wt,minlength=12)
                n=total(count);x=total(ds)/n.clip(1);z=total(diff)/n.clip(1)
                def residual(t):return (t[0]+t[1]*spherical(x,t[2])-z)*np.sqrt(n/n.max())
                if (n>0).sum()<4:continue
                q,l,r=least_squares(residual,[.05*var,.8*var,350],bounds=([0,1e-4,30],[2.5*var,4*var,2500])).x
                fits.append(r)
                if rep==0:
                    rec=dict(window=label,group=group,target=k,cells=ok.sum(),paired_cells=len(ids),pairs=len(a),nugget=q,sill=q+l,fraction=q/(q+l),km=r,extrapolated=r>1500)
                    if group=='all' and k=='Net':params=(q/(q+l),r)
                    for xx,zz,nn in zip(x,z,n):lags.append(dict(window=label,group=group,target=k,h=xx,gamma=zz,n=nn))
            if len(fits)>2:
                lo,hi=np.quantile(fits[1:],[.025,.975])
                ranges.append(dict(**rec,lo=lo,hi=hi,reps=len(fits)-1))
    return params
def spatial(f,y,p,A):
    win=f.dy.between(5,10).values
    for label,mask in [('full',np.ones(len(f),bool)),('inclusive',win),('exclusive',win&(f.dy.values>5))]:
        sub=f[mask];obs=y[mask];pr=p[mask]
        frac,r=geo(label,sub,obs,pr)
        S,W=sw(pr[:,2]-obs[:,2],sub.block_2deg)
        anchor=get('v1_4_0_6tier_ladder').query("target=='Net_yr' and scale=='plot' and arm=='P1_Coupled_XGB_True'").rmse.iloc[0]
        rng=np.random.default_rng(42)
        unit=np.linalg.norm(rng.random((4000,2))-rng.random((4000,2)),axis=1)
        for area in np.logspace(-1,6,71):
            n=area/.1;rho=(1-frac)*(1-spherical(unit*np.sqrt(area/100),r)).mean()
            sig=np.sqrt(S+W*(1/n+(1-1/n)*rho)+(anchor**2-S-W)/n)
            iid=anchor/np.sqrt(n)
            areas.append(dict(window=label,area=area,S=S,W=W,anchor=anchor,rho=rho,sigma=sig,iid=iid,ratio=sig/iid))
            if np.isclose(area,1e4):
                for scale,v in [('block',np.sqrt(S)),('area',sig)]:
                    for sel,net in [('sink',obs[obs[:,2]>0,2]),('all',obs[:,2])]:
                        scenarios.append(dict(window=label,scale=scale,subset=sel,n=len(obs),denominator=len(net),mu=net.mean(),sigma=v,**deduct(1.645006*v,net.mean())))
    v=pathways['regional'];t=v['P4']
    neon=get('neon').query("analysis=='neon_net' and n==134").set_index('model').rmse.astype(float)
    ratio=neon['ALS_1m_causal_observed_pairs']/neon.B3_hurdle
    vals=[v['B0'],v['B1'],pathways['LOCO']['P4'],v['B2'],v['B3'],t,t*1.12,t*.84,t*.84*(.5+.5*ratio),t*.84*ratio,.62,.42,.28]
    costs=np.array([.02,.08,.09,.07,.08,.1,1.58,1.3,1.3+4.75/4,1.3+4.75,18,65,240])
    cert=100*np.maximum(0,1-np.array(vals)/y[win,3].mean())
    rows=[]
    for i,(s,c,v) in enumerate(zip(vals,costs,cert)):
        dominates=(costs<=c)&(cert>=v)&((costs<c)|(cert>v))
        rows.append(dict(id='T'+str(i),cost=c,sigma=s,certainty=v,frontier=int(not dominates.any()),empirical_front=int(i<6 and not dominates[:6].any()),evidence_class='empirical_oof' if i<6 else 'parametric_sensitivity' if i<10 else 'external_proxy'))
    save('mrv_pareto_v1_4_0',rows)
def external():
    df=get('tower');ids=[np.flatnonzero(df.uid==u) for u in df.uid.unique()]
    rows=[]
    for k in targets[:3]:
        col='P4_Fusion_Equal_'+k
        a=(df[col]-df.groupby('uid')[col].transform('mean')).values
        b=df.obs_anom.values
        rng=np.random.default_rng(701);draws=[]
        for _ in range(1500):
            ix=np.concatenate([ids[i] for i in rng.integers(len(ids),size=len(ids))])
            draws.append(spearmanr(a[ix],b[ix])[0])
        lo,hi=np.quantile(draws,[.025,.975])
        rows.append(dict(target=k,n=len(a),sites=len(ids),rho=spearmanr(a,b)[0],lo=lo,hi=hi,r=np.corrcoef(a,b)[0,1]))
    save('fluxnet',rows)
    rows=[]
    for (shock,lag),v in pd.read_parquet(D/'pulse.parquet').groupby(['shock','lag']):
        n=v.n.sum();g=len(v)
        for k,a in zip(targets,[v.P,v.M,v.P-v.M,v.P+v.M]):
            mean=a.sum()/n
            se=np.sqrt(g/(g-1)*sum((a-v.n*mean)**2))/n
            rows.append(dict(shock=shock,lag=lag,n=n,blocks=g,target=k,mean=mean,se=se))
    save('impulses',rows)
def analyze(name,path):
    v=np.load(path);f=pd.concat([F,get('signals')],axis=1).iloc[v['panel_index']].reset_index(drop=True)
    assert np.array_equal(v['cell_id'],f.cell_id) and np.array_equal(v['t2_yr'],f.t2_yr)
    y=v['truth'];A={k[:2]:v[k] for k in v.files[-8:]};p=A['P4']
    m=np.stack([A[k] for k in ('P1','P2','P3')])
    np.testing.assert_allclose(p,m.mean(0),atol=1e-6)
    blocks=f.block_2deg.values;near=abs(y[:,2])<=1;q=np.quantile(y[near,3],.75)
    def net(x):return x if x.ndim==1 else x[:,2]
    store={}
    win=f.dy.between(5,10).values
    pathways[name]={}
    for arm,x in A.items():
        for j,k in enumerate(targets):
            if x.ndim==1 and j!=2:continue
            pv=net(x) if j==2 else x[:,j]
            vals=stats(core(blocks,y[:,j],pv))
            store[arm,k]=vals
            S,W=sw(pv-y[:,j],blocks)
            rows.append(dict(protocol=name,arm=arm,target=k,n=len(y),blocks=len(set(blocks)),S=S,W=W,**ci(vals)))
        pathways[name][arm]=np.sqrt(sw(net(x)[win]-y[win,2],blocks[win])[0])
        if x.ndim==2:
            for label,t in [('seven',7),('Q75',q)]:
                flag=y[near,3]>=t
                vals=auc(blocks[near],flag,x[near,3])
                au.append(dict(protocol=name,arm=arm,threshold=label,cut=t,n=len(flag),positives=flag.sum(),**ci(dict(auc=vals))))
    for a in ['B1','B3']:
        e=abs(p[:,2]-y[:,2])-abs(net(A[a])-y[:,2])
        C=pd.DataFrame(dict(e=e,b=blocks,id=f.cell_id)).groupby('id').mean()
        wins=(C.e<0).groupby(C.b).agg(['sum','size'])
        w,n=(weights(len(wins))@wins.values).T
        delta={k:val-store[a,'Net'][k] for k,val in store['P4','Net'].items()}
        paired.append(dict(protocol=name,against=a,cells=len(C),**ci(dict(**delta,win=w/n))))
    cover(name,f,y,p,m)
    reserve(name,f,y,p,m.std(0))
    if name=='buffer':
        # Additional test imposing the exclusion distance on calibration labels too.
        splits=[]
        for fold in range(5):
            role=f['role_spatial_5deg_buffer500km_'+str(fold)]
            splits.append((role.isin([1,2]).values,(role==3).values))
        reserve('buffer_remote_cal',f,y,p,m.std(0),splits)
    if name=='forward':
        mask=f.strict_post2016_start.values
        strict=core(blocks[mask],y[mask,2],p[mask,2])
        save('strict_post2016_start',[dict(n=mask.sum(),**ci(stats(strict)))])
    if name!='regional':return
    for g in [.5,1,2]:
        frame=pd.DataFrame(dict(y=y[:,2],p=p[:,2],b=blocks)).groupby(grid(f,g)).mean()
        scales.append(dict(scale=str(g),arm='P4',n=len(frame),**ci(stats(core(frame.b,frame.y,frame.p)))))
    dy=f.dy.values
    for k,mask in zip(['<3','[3,5]','(5,10]','>10','[5,10]','=5'],[dy<3,(dy>=3)&(dy<=5),win&(dy>5),dy>10,win,dy==5]):
        times.append(dict(window=k,n=mask.sum(),**ci(stats(core(blocks[mask],y[mask,2],p[mask,2])))))
    hot=[]
    for unit,frame in [('row',pd.DataFrame(dict(lat=f.lat,lon=f.lon,obs=y[:,2],turn=y[:,3],net=p[:,2],predturn=p[:,3],P=p[:,0],M=p[:,1]))),('cell',None)]:
        if frame is None:frame=mapdata.groupby(['lat','lon'],as_index=False).mean()
        else:mapdata=frame.copy()
        truth=(abs(frame.obs)<=1)&(frame.turn>=7)
        for mode,flag in dict(predicted=(abs(frame.net)<=1)&(frame.predturn>=7),conditioned=(abs(frame.obs)<=1)&(frame.predturn>=7)).items():
            frame[mode]=flag.astype(int)
            tp=(flag&truth).sum()
            hot.append(dict(unit=unit,mode=mode,n=len(frame),observed=truth.sum(),selected=flag.sum(),tp=tp,precision=tp/flag.sum(),recall=tp/truth.sum(),f1=2*tp/(flag.sum()+truth.sum())))
        if unit=='cell':save('map',frame)
    save('hotspots',hot)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path);ap.add_argument('--bundle',type=Path)
    ap.add_argument('--section',default='all')
    args=ap.parse_args()
    if args.data:prepare(args.data,args.bundle)
    for k,h in R['output_sha256'].items():
        if '474k' not in k:check(D/k,h)
    if args.section in ('all','panel'):
        for name,key in zip(['regional','forward','double','control','buffer','LOCO'],['spatial_2','forward','double','spatial_5deg_size','spatial_5deg_buf','LOCO']):
            print(name,flush=True)
            analyze(name,next(D.glob('v1_4_0_oof_'+key+'*.npz')))
        for (arm,g),v in get('ladder_blocks').groupby(['arm','scale']):
            scales.append(dict(scale=g,arm=arm[:2],n=v.n.sum(),**ci(stats(v[['n','y','y2','a','e','e2']]))))
        for k,v in dict(metrics=rows,paired=paired,auroc=au,coverage=calibration,reserve=reserve_rows,exposure=exposure,scales=scales,windows=times).items():save(k,v)
        (D/'floors.json').write_text(json.dumps(pathways,indent=2))
    if args.section in ('all','geo'):
        pathways.update(json.loads((D/'floors.json').read_text()))
        v=np.load(next(D.glob('*oof_spatial_2*.npz')))
        spatial(pd.concat([F,get('signals')],axis=1),v['truth'],v['P4_FluxFusion_Equal'],None)
        for k,v in dict(variograms=lags,ranges=ranges,areas=areas,deductions=scenarios).items():save(k,v)
    if args.section in ('all','external'):external()
targets=['P','M','Net','Turnover']
rows,paired,au,calibration,reserve_rows,exposure,scales,times,lags,ranges,areas,scenarios=[[] for _ in range(12)]
pathways={}
if __name__=='__main__':run()

