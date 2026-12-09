"""Research-only continuous rank-kernel weights on common historical paths."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

FEATURES = ('volatility_log_level', 'volatility_log_ratio')
WEIGHTS = ('Uniform', 'Level', 'Level + dynamics')
SCALES = ('Inherited scale', 'Local H15')
QUANTILES = np.array([.005, .05, .15, .5, .85, .95, .995])


def rank_memberships(history, current):
    """Prior empirical midranks; interpolate linearly between unique values.

    Missing historical values are neutral (rank 1/2); missing current values
    are flagged separately by RankLaw. Tails use the extreme prior midranks.
    """
    h, q = np.asarray(history, float), np.asarray(current, float)
    ok = np.isfinite(h)
    r = np.full(len(h), .5); u = np.full(len(q), .5)
    if ok.any():
        v = h[ok]
        r[ok] = (rankdata(v, method='average')-.5)/len(v)
        unique, first = np.unique(v, return_index=True)
        mask = np.isfinite(q)
        u[mask] = np.interp(q[mask], unique, r[ok][first])
    return np.column_stack((1-r,r)), np.column_stack((1-u,u))


class RankLaw:
    """Finite-rank positive kernel: K=dot(hats(u), hats(v)), tensor for dynamics.

    One ordered historical support, one vector per origin. The normalized
    component laws are an exact computational factorization, not separate paths.
    """
    def __init__(self, history, session_ids, kind):
        h = np.asarray(history,float); ids = np.asarray(session_ids)
        assert h.ndim==2 and h.shape[1]==2 and len(h)==len(ids)>0
        assert kind in WEIGHTS
        self.history=h; self.kind=kind; self.n=len(h)
        self.sessions, inv=np.unique(ids,return_inverse=True); self.inv=inv
        self.d=WEIGHTS.index(kind)
        self.missing=(~np.isfinite(h[:,:self.d])).mean(axis=0) if self.d else np.empty(0)
        if self.d:
            a=[rank_memberships(h[:,j],np.empty(0))[0] for j in range(self.d)]
            raw=a[0] if self.d==1 else (a[0][:,:,None]*a[1][:,None,:]).reshape(self.n,4)
        else:
            raw=np.ones((self.n,1))
        # Component 0 is always the full uniform law, used for whole-law fallback.
        raw=np.column_stack((np.ones(self.n),raw)) if self.d else raw
        self.mass=raw.sum(axis=0)
        self.components=raw/self.mass
        self.gram=self.components.T@self.components
        self.session_components=np.zeros((len(self.sessions),raw.shape[1]))
        np.add.at(self.session_components,inv,self.components)
        self.session_gram=self.session_components.T@self.session_components
        k=int(np.ceil(.01*self.n))
        self.top_bound=np.partition(self.components,self.n-k,axis=0)[-k:].sum(axis=0)
        self.max_bound=self.components.max(axis=0)
        assert np.all(self.components>0)
        np.testing.assert_allclose(self.components.sum(axis=0),1,atol=2e-12,rtol=0)

    def coefficients(self, current):
        q=np.asarray(current,float); assert q.ndim==2 and q.shape[1]==2
        m=len(q)
        if not self.d:
            alpha=np.ones((m,1)); fallback=np.zeros(m,bool); reason=np.full(m,'none',object)
        else:
            b=[rank_memberships(self.history[:,j],q[:,j])[1] for j in range(self.d)]
            raw=b[0] if self.d==1 else (b[0][:,:,None]*b[1][:,None,:]).reshape(m,4)
            alpha=np.column_stack((np.zeros(m),raw*self.mass[1:]))
            alpha/=alpha.sum(axis=1,keepdims=True)
            reason=np.full(m,'none',object)
            if len(self.sessions)<40: reason[:]='prior sessions'
            elif (self.missing>.05).any(): reason[:]='historical missingness'
            reason[~np.isfinite(q[:,:self.d]).all(axis=1)]='current missingness'
            ess=1/np.einsum('ij,jk,ik->i',alpha,self.gram,alpha)
            sess=1/np.einsum('ij,jk,ik->i',alpha,self.session_gram,alpha)
            bad=(ess<.25*self.n)|(sess<max(20.,.25*len(self.sessions)))
            reason[(reason=='none')&bad]='effective support'
            fallback=reason!='none'; alpha[fallback]=0; alpha[fallback,0]=1
        np.testing.assert_allclose(alpha.sum(axis=1),1,atol=1e-12,rtol=0)
        assert (alpha>=0).all()
        return alpha,fallback,reason

    def diagnostics(self, alpha):
        a=np.asarray(alpha,float)
        sess=a@self.session_components.T
        return dict(path_ess=1/np.einsum('ij,jk,ik->i',a,self.gram,a),
                    session_ess=1/np.einsum('ij,jk,ik->i',a,self.session_gram,a),
                    max_session_weight=sess.max(axis=1),
                    max_path_weight_bound=a@self.max_bound,
                    top_1pct_path_mass_bound=a@self.top_bound)

    def exact_concentration(self, alpha):
        w=self.components@np.asarray(alpha,float)
        k=int(np.ceil(.01*self.n))
        return float(w.max()),float(np.partition(w,self.n-k)[-k:].sum())


class SortedLaw:
    """Sorted scalar statistic with its *same path* component probabilities."""
    def __init__(self, values, components, terminal=False):
        v=np.asarray(values,float); w=np.asarray(components,float)
        assert len(v)==len(w)>0 and np.isfinite(v).all()
        order=np.argsort(v,kind='stable'); self.x=v[order]; self.w=w[order]
        self.n=len(v)
        self.p=np.vstack((np.zeros(w.shape[1]),np.cumsum(self.w,axis=0)))
        self.t=np.vstack((np.cumsum(self.w[::-1],axis=0)[::-1],np.zeros(w.shape[1])))
        self.p[-1]=1.; self.t[0]=1.
        if terminal:
            # Weighted first moments; terminal statistics may be signed.
            self.wx=np.vstack((np.zeros(w.shape[1]),np.cumsum(self.w*self.x[:,None],axis=0)))
            absolute=(2*self.p[:-1]-1)*self.x[:,None]+self.wx[-1]-2*self.wx[:-1]
            pair=self.w.T@absolute
            self.pair_half=(pair+pair.T)/4

    @staticmethod
    def mix(a, values):
        return np.einsum('ij,i...j->i...',a,values)

    def prob(self, z, a, *, upper=False, strict=False):
        z=np.asarray(z,float)
        side=('right' if strict else 'left') if upper else ('left' if strict else 'right')
        ix=np.searchsorted(self.x,z,side=side)
        p=self.mix(a,(self.t if upper else self.p)[ix])
        # Only remove floating summation error; exact empty/full support is explicit.
        assert np.isfinite(p).all() and (p>=-1e-10).all() and (p<=1+1e-10).all()
        p=np.clip(p,0,1)
        return np.where(ix==0,float(upper),np.where(ix==self.n,float(not upper),p))

    def terminal(self,y,scale,a):
        y=np.asarray(y,float); s=np.asarray(scale,float); z=y/s
        assert np.isfinite(z).all() and (s>0).all()
        r=np.searchsorted(self.x,z,side='right')
        absmean=self.mix(a,z[:,None]*(2*self.p[r]-1)+self.wx[-1]-2*self.wx[r])
        crps=s*(absmean-np.einsum('ij,jk,ik->i',a,self.pair_half,a))
        assert np.isfinite(crps).all() and (crps>=-1e-8).all()
        # Invert the mixed CDF without materializing origin x path matrices.
        lo=np.zeros((len(z),len(QUANTILES)),int); hi=np.full_like(lo,self.n-1)
        while (lo<hi).any():
            mid=(lo+hi)//2
            c=self.mix(a,self.p[mid+1]); left=c>=QUANTILES
            active=lo<hi
            hi=np.where(active&left,mid,hi); lo=np.where(active&~left,mid+1,lo)
        q=self.x[lo]*s[:,None]; e=y[:,None]-q
        pl=self.prob(z,a,strict=True); pr=self.prob(z,a)
        return dict(crps=crps,pinball=np.maximum(QUANTILES*e,(QUANTILES-1)*e),
                    below=e<=0,below_strict=e<0,pit=(pl+pr)/2,pit_width=pr-pl)


def prepare_paths(stats, law):
    return {h:tuple(SortedLaw(v,law.components,terminal=j==0) for j,v in enumerate(a.T)) for h,a in stats.items()}


def weighted_boundaries(close, observed, bands, scale, prepared, alpha):
    c=np.asarray(close,float); b=np.asarray(bands,float); s=np.asarray(scale,float)
    term,high,low=(np.asarray(observed[k],float) for k in ('terminal','upper','lower'))
    assert (np.diff(b,axis=1)>=0).all() and (s>0).all()
    t,u,l=prepared; signed=(b-c[:,None])/s[:,None]; up=signed>0; active=signed!=0; d=abs(signed)
    pt=np.where(up,t.prob(d,alpha,upper=True),t.prob(-d,alpha))
    pr=np.where(up,u.prob(d,alpha,upper=True),l.prob(d,alpha,upper=True))
    cdf=t.prob(signed,alpha); masses=np.diff(np.column_stack((np.zeros(len(b)),cdf,np.ones(len(b)))),axis=1)
    assert (masses>=-1e-12).all(); np.testing.assert_allclose(masses.sum(axis=1),1,atol=1e-12,rtol=0)
    yt=np.where(up,term[:,None]>=b,term[:,None]<=b); yr=np.where(up,high[:,None]>=b,low[:,None]<=b)
    assert not (yt[active]&~yr[active]).any()
    zones=(term[:,None]>b).sum(axis=1)
    return dict(active=active,up=up,p_term=pt,y_term=yt,p_reach=pr,y_reach=yr,
                rps=np.square(cdf-(zones[:,None]<=np.arange(6))).mean(axis=1),
                zone_brier=.5*np.square(masses-(zones[:,None]==np.arange(7))).sum(axis=1))