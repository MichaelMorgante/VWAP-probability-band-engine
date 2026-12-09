import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from src.market_state_weighting import RankLaw, SortedLaw, prepare_paths, weighted_boundaries, rank_memberships, QUANTILES


def sample():
    rng=np.random.default_rng(42)
    h=rng.normal(size=(120,2)); ids=np.repeat(np.arange(40),3)
    q=np.array([[-2.,.3],[0.,0.],[2.,-1.]])
    return h,ids,q


def test_rank_kernel_identity_and_causality():
    h,ids,q=sample()
    for kind,d in [('Level',1),('Level + dynamics',2)]:
        law=RankLaw(h,ids,kind); a,fb,_=law.coefficients(q)
        assert not fb.any()
        w=a@law.components.T
        raw=np.ones_like(w)
        for j in range(d):
            b,c=rank_memberships(h[:,j],q[:,j]); raw*=c@b.T
        assert_allclose(w,raw/raw.sum(axis=1,keepdims=True),atol=1e-14)
        assert_allclose(w.sum(axis=1),1); assert (w>0).all()
        a1,*_=law.coefficients(q[:1]); assert_allclose(a1,a[:1])
        d0=law.diagnostics(a)
        assert_allclose(d0['path_ess'],1/(w*w).sum(axis=1))
        for i,row in enumerate(w):
            mx,top=law.exact_concentration(a[i]); assert_allclose(mx,row.max())
            assert mx<=d0['max_path_weight_bound'][i]+1e-14
            assert top<=d0['top_1pct_path_mass_bound'][i]+1e-14
    b,c=rank_memberships(np.array([0.,0.,1.,np.nan]),np.array([-3.,0.,.5,1.,4.]))
    assert_allclose(b[:,1],[1/3,1/3,5/6,.5]); assert_allclose(c[:,1],[1/3,1/3,7/12,5/6,5/6])


def test_missing_and_support_fallback():
    h,ids,q=sample(); q[1,1]=np.nan
    l=RankLaw(h,ids,'Level + dynamics'); a,fb,reason=l.coefficients(q)
    assert fb[1] and reason[1]=='current missingness'; assert_allclose(a[1]@l.components.T,1/len(h))
    h[:10,0]=np.nan; l=RankLaw(h,ids,'Level'); a,fb,_=l.coefficients(q)
    assert fb.all(); assert_allclose(a@l.components.T,1/len(h))
    h,ids,q=sample(); l=RankLaw(h[:30],ids[:30],'Level'); a,fb,_=l.coefficients(q)
    assert fb.all(); assert_allclose(a@l.components.T,1/30)
    h,ids,q=sample(); ids=np.r_[np.zeros(81,int),np.arange(1,40)]
    l=RankLaw(h,ids,'Level'); a,fb,reason=l.coefficients(q)
    assert fb.all() and (reason=='effective support').all()


def test_weighted_scores_atoms_exact_enumeration():
    h,ids,q=sample(); law=RankLaw(h,ids,'Level + dynamics'); a,fb,_=law.coefficients(q)
    x=np.resize(np.array([-3.,-1.,0.,0.,2.,4.]),len(h)); p=SortedLaw(x,law.components,terminal=True)
    y=np.array([0.,4.,-1.]); scale=np.array([1.,2.,.5]); s=p.terminal(y,scale,a)
    for i,w in enumerate(a@law.components.T):
        v=x*scale[i]; target=y[i]; z=target/scale[i]
        expected=w@abs(v-target)-.5*w@abs(v[:,None]-v[None,:])@w
        assert_allclose(s['crps'][i],expected,atol=1e-12)
        pl=w[x<z].sum(); pr=w[x<=z].sum(); assert_allclose(s['pit'][i],(pl+pr)/2)
        assert_allclose(s['pit_width'][i],pr-pl)
        order=np.argsort(v); quant=v[order][np.searchsorted(np.cumsum(w[order]),QUANTILES)]
        e=target-quant; assert_allclose(s['pinball'][i],np.maximum(QUANTILES*e,(QUANTILES-1)*e))
        assert_array_equal(s['below'][i],e<=0); assert_array_equal(s['below_strict'][i],e<0)
    assert_allclose(p.prob(np.full(3,0.),a,upper=True),(a@law.components.T)[:,x>=0].sum(axis=1))
    assert_array_equal(p.prob(np.full(3,5.),a,upper=True),0)
    assert_array_equal(p.prob(np.full(3,5.),a),1)


def test_common_path_coherence_and_uniform_enumeration():
    h,ids,q=sample(); rng=np.random.default_rng(7)
    # 15 successive price displacements; highs/lows include terminal closes.
    path=rng.normal(size=(len(h),15)).cumsum(axis=1)
    stats={k:np.column_stack((path[:,k-1],path[:,:k].max(axis=1),-path[:,:k].min(axis=1))) for k in (1,15)}
    for kind in ('Uniform','Level','Level + dynamics'):
        law=RankLaw(h,ids,kind); a,_,_=law.coefficients(q); prep=prepare_paths(stats,law)
        c=np.zeros(3); b=np.tile([-4.,-2.,-1.,1.,2.,4.],(3,1)); scale=np.ones(3)
        obs=dict(terminal=np.zeros(3),upper=np.ones(3),lower=-np.ones(3)); previous=None
        for k in (1,15):
            out=weighted_boundaries(c,obs,b,scale,prep[k],a)
            w=a@law.components.T; term,up,down=stats[k].T
            for i in range(3):
                for j,z in enumerate(b[i]):
                    assert_allclose(out['p_term'][i,j],w[i,term>=z if z>0 else term<=z].sum())
                    assert_allclose(out['p_reach'][i,j],w[i,up>=z if z>0 else down>=-z].sum())
            assert (out['p_term']<=out['p_reach']+1e-12).all()
            assert (np.diff(out['p_reach'][:,:3],axis=1)>=-1e-12).all()
            assert (np.diff(out['p_reach'][:,3:],axis=1)<=1e-12).all()
            if previous is not None: assert (previous<=out['p_reach']+1e-12).all()
            previous=out['p_reach']


def test_inherited_uniform_parity():
    from src.market_state_scale import prepare_empirical_terminal, empirical_terminal_scores, joint_boundary_scores
    # Binary-exact uniform weights, including an atom at the observed value.
    x=np.array([-4.,-2.,-1.,0.,0.,1.,2.,4.])
    stats=np.column_stack((x,np.maximum(x,1),np.maximum(-x,1)))
    law=RankLaw(np.zeros((8,2)),np.arange(8),'Uniform')
    a,_,_=law.coefficients(np.zeros((3,2)))
    p=prepare_paths({1:stats},law)[1]
    y=np.array([0.,1.,-2.]); s=np.array([1.,2.,.5]); c=np.zeros(3)
    out=p[0].terminal(y,s,a)
    ref=empirical_terminal_scores(y,s,prepare_empirical_terminal(np.sort(x)))
    for k in ref: assert_allclose(out[k],ref[k],atol=1e-12)
    bands=np.tile([-2.,-1.,0.,.5,1.,2.],(3,1))
    obs=dict(terminal=y,upper=np.maximum(y,1),lower=np.minimum(y,-1))
    out=weighted_boundaries(c,obs,bands,s,p,a)
    ref=joint_boundary_scores(c,obs,bands,s,np.sort(stats,axis=0))
    for k in ref: assert_allclose(out[k],ref[k],atol=1e-12)