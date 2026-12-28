"""Verify archived inputs, predictions, supplied files and derived identities."""
from pathlib import Path
import hashlib,json,runpy
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
ROOT=Path(__file__).resolve().parent
D=ROOT/'results/v1_4_0'
def verify():
    assert __debug__
    manifest=json.loads((ROOT/'SHA256SUMS.json').read_text())
    distributed = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*')
                   if p.is_file() and p != ROOT/'SHA256SUMS.json'}
    assert distributed == set(manifest), sorted(distributed.symmetric_difference(manifest))
    for name,h in manifest.items():
        p=ROOT/name
        assert ROOT in p.resolve().parents and p.is_file(),name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
    receipt=json.loads((D/'FULL_RECEIPT.json').read_text())
    assert receipt['n_straddling']==receipt['max_mass_residual']==receipt['n_nan_inf']==0
    assert receipt['model_archives']==342 and receipt['n_ladder_blocks']==611
    for k,h in receipt['output_sha256'].items():
        if '474k' not in k:assert manifest['results/v1_4_0/'+k]==h
    f=pd.read_parquet(D/'fold_assignments.parquet')
    assert len(f)==17264 and f.block_2deg.nunique()==395
    assert (f.block_2deg==(f.cell_id//720//4)*180+f.cell_id%720//4).all()
    assert f.groupby('block_2deg').spatial_fold.nunique().max()==1
    coords=np.radians(f[['lat','lon']].values)
    for k in range(5):
        def role(p):return f['role_spatial_5deg_'+p+'_'+str(k)].values
        b,c=role('buffer500km'),role('size_control')
        np.testing.assert_array_equal(b==3,c==3)
        assert [sum(b==i) for i in [1,2]]==[sum(c==i) for i in [1,2]]
        tr=np.isin(b,[1,2])
        distance=BallTree(coords[tr],metric='haversine').query(coords[b==3],k=1)[0].min()*6371.0088
        assert distance>=500
    met=pd.read_csv(D/'metrics.csv')
    for name,key in zip(['regional','forward','double','control','buffer','LOCO'],['spatial_2','forward','double','spatial_5deg_size','spatial_5deg_buf','LOCO']):
        with np.load(next(D.glob('*oof_'+key+'*.npz'))) as v:
            idx=v['panel_index'];y=v['truth']
            assert np.array_equal(f.cell_id.values[idx],v['cell_id'])
            assert np.array_equal(f.t2_yr.values[idx],v['t2_yr'])
            assert np.isfinite(y).all()
            np.testing.assert_allclose(np.mean([v[k] for k in v.files[-4:-1]],axis=0),v['P4_FluxFusion_Equal'],atol=1e-8)
            for k in v.files[-8:]:
                x=v[k];assert np.isfinite(x).all()
                if x.ndim==2:
                    if k.startswith('P'):
                        np.testing.assert_allclose(x[:,0]-x[:,1],x[:,2],atol=1e-8)
                        np.testing.assert_allclose(x[:,0]+x[:,1],x[:,3],atol=1e-8)
                    x=x[:,2]
                e=x-y[:,2]
                z=met[(met.protocol==name)&(met.arm==k[:2])&(met.target=='Net')].iloc[0]
                np.testing.assert_allclose([z.mae,z.rmse,z.r2],[abs(e).mean(),np.mean(e**2)**.5,1-np.mean(e**2)/y[:,2].var()],atol=1e-9)
    checks = runpy.run_path(str(ROOT/'tests/test_v1_6_0_stratification_and_carb.py'))
    checks['test_p4_out_of_fold_metrics']()
    checks['test_label_flip_and_carb_receipts']()
    checks['test_release_hygiene']()
    print('PASS: P4 OOF predictions, matched support, CARB and release hygiene')
    print('PASS',len(manifest),'SHA-256 digests, 6 protocols, 48 net estimates, 5 distance and size controls')
if __name__=='__main__':verify()
