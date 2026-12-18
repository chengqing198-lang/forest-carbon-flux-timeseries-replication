from pathlib import Path
import sys,json
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/pipeline'))
import run_v1_4_0_downstream_recompute as dr
get=dr.get
def test_objective():
    assert dr.R['config']['loss']==dict(delta_net=1.5,delta_turn=2.,lambda_net=.25,lambda_turn=.1,tweedie_p=1.25,w_m=1.,w_p=1.)
def test_estimator():
    v=get('metrics').query("target=='Net' and arm=='P4'")
    np.testing.assert_allclose(v.mae,[1.5346,1.9517,2.0303,1.9026,2.3186,2.5635],atol=.00005)
    np.testing.assert_allclose(v.r2,[.5364,.3208,.2645,.3314,-.0652,-.0951],atol=.00005)
    assert len(get('paired'))==12 and len(get('auroc'))==72
def test_ladder():
    for row in get('v1_4_0_6tier_ladder').query("target=='Net_yr'").itertuples():
        v=get('scales')
        x=v[(v.arm==row.arm[:2])&(v.scale==row.scale)].iloc[0]
        assert x.n==row.n
        np.testing.assert_allclose([x.mae,x.r2],[row.mae,row.r2],atol=1e-7)
def test_windows():
    assert get('windows').n.tolist()==[215,8899,7763,387,13138,5375]
    assert get('strict_post2016_start').n.iloc[0]==13
def test_area():
    v=get('areas')
    np.testing.assert_allclose(v.sigma/v.iid,v.ratio)
    assert np.isclose(v[(v.window=='full')&(v.area==1e5)].ratio.iloc[0],260.576129)
    assert np.allclose(v[v.area==.1].ratio,1)
def test_pairs():
    v=get('ranges').query("window=='full' and group=='all'")
    assert (v.pairs==926853).all() and (v.cells==2848).all() and (v.reps==200).all()
def test_mrv():
    v=get('mrv_pareto_v1_4_0')
    assert set(v[v.empirical_front==1].id)=={'T0','T3','T5'}
    for x in v.itertuples():
        dominated=any(q.cost<=x.cost and q.certainty>=x.certainty and (q.cost<x.cost or q.certainty>x.certainty) for q in v.itertuples())
        assert x.frontier==int(not dominated)
    assert len(v)==13
def test_retention():
    v=get('deductions').query("window=='inclusive' and subset=='sink'")
    assert (v.denominator==11165).all()
    np.testing.assert_allclose(v.VM,[52.8077,17.7022],atol=.0001)
def test_order_statistic():
    assert dr.quant(np.arange(1,101)[:,None],.9)[0]==91
    assert np.isinf(dr.quant(np.ones((5,1)),.95)).all()
def test_disjoint():
    b=dr.F.block_2deg.values;seen=np.zeros(len(b))
    for tr,te in dr.split(b):
        assert not set(b[tr])&set(b[te])
        seen+=te
    assert (seen==1).all()
    assert len(get('coverage'))==360 and len(get('block_map'))==395
def test_reserve():
    v=get('reserve').query("target=='M'")
    assert len(v)==28
    assert (v[v.scheme=='S3']['tail'].values>v[v.scheme=='S0']['tail'].values).all()
    u=get('exposure')
    assert len(u)==56 and (u[u.buffer==0].risk==0).all()
    assert (u[u.buffer==1].risk>0).all()
def test_external():
    assert get('fluxnet').sites.tolist()==[83]*3
    assert get('hubau').query("era=='Post_2000'").n_plots.sum()==431
    assert get('impulses').n.min()==14502
def test_hotspots():
    x=get('hotspots').query("unit=='cell' and mode=='predicted'").iloc[0]
    assert np.isclose(x.f1,2*x.tp/(x.selected+x.observed))
def test_assets():
    for k in ['Fig'+str(i) for i in range(1,9)]+['ED_Fig1','ED_Fig2']:
        for s in ['png','pdf']:assert (ROOT/'figures'/(k+'.'+s)).is_file()
