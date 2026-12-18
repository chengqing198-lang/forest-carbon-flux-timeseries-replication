"""Independent CPU perturbation experiment. Supply the two original Parquets."""
from run_paper11_v1_4_0_unified_retrain import *
torch.set_num_threads(3)
torch.manual_seed(42)
root=Path(__file__).resolve().parents[2]/'results/v1_4_0'
d=build_features_and_sequences(Path(sys.argv[1]))
fold=pd.read_parquet(root/'fold_assignments.parquet')
assert np.array_equal(d['panel'].cell_id,fold.cell_id)
Y=torch.tensor(d['truth'],dtype=torch.float32)
out=[]
for k in sorted(fold.spatial_fold.unique()):
    print(k,flush=True)
    tr,te=[np.where(z)[0] for z in (fold.spatial_fold!=k,fold.spatial_fold==k)]
    (x,_,test),_=neural_data(d,tr,tr[:1],te,'cpu')
    model=FluxSeqNetCoupled(*(a.shape[-1] for a in x),*Y[tr,:2].mean(0).tolist(),dim=32)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    loss=CoupledFluxLoss(**LOSS)
    for epoch in range(15):
        for j in torch.randperm(len(tr)).split(256):
            opt.zero_grad()
            L=loss(*model(*(a[j] for a in x)),Y[tr[j.numpy()]])
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    model.eval()
    with torch.no_grad():
        def predict(s):
            return torch.stack(model(s,*test[1:]),1).numpy()
        base=predict(test[0])
        for shock,spec in dict(Drought={12:1,18:1,10:-1},Loss={14:1},Fire={15:1},GPP={0:1,19:1}).items():
            for lag in range(10):
                s=test[0].clone()
                ok=s[:,-1-lag,20]>.5
                for c,a in spec.items():s[ok,-1-lag,c]=(s[ok,-1-lag,c]+a).clip(-8,8)
                v=(predict(s)-base)[ok.numpy()]
                frame=pd.DataFrame(dict(block=fold.block_2deg.values[te][ok.numpy()],P=v[:,0].astype(float),M=v[:,1].astype(float),n=1))
                out.append(frame.groupby('block').sum().reset_index().assign(shock=shock,lag=lag))
pd.concat(out).to_parquet(root/'pulse.parquet',index=False)
