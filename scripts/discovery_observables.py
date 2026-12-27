"""Observable geometry on the original structural and local publication clocks."""
import numpy as np
import pandas as pd


def area(x,y):
    a=(np.diff(x,axis=-1)*(y[...,1:]+y[...,:-1])/2).sum(-1)-x[...,-1]*y[...,-1]/2
    b=(y[...,:-1]*x[...,1:]-x[...,:-1]*y[...,1:]).sum(-1)/2
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
    return a


def local_path(T,L):
    k=np.arange(120,385)[:,None]*12+np.arange(-60,1)
    assert np.array_equal(L.time.to_numpy()[k[:,-1]],T.origin)
    m,g,w,s=[L[col].to_numpy()[k] for col in ("mid","centre","width","seg")]
    valid=(np.isfinite(m+g+w)&(w>0)&(s==s[:,[-1]])).all(1)
    q=np.sum(np.diff(m,axis=1)**2,axis=1)
    use=valid&(q>0)
    r=pd.DataFrame(dict(history=valid,use=use,fresh=T.lag_ms.between(0,5000)))
    if not use.any():
        return r
    m,g,w,q=m[use],g[use],w[use],q[use,None]
    x=(m-m[:,[0]])/np.sqrt(q)
    y=np.log(w/w[:,[0]])
    z=(m-g)/w
    phi=lambda v:v/np.hypot(1.,v)
    u=np.diff(x,axis=1)
    weight=u*u
    def location(v):
        h=phi(v[:,:-1])
        return (weight*h).sum(1)-h.mean(1)
    features=dict(area=area(x,y),clock_area=area(x,np.broadcast_to(np.linspace(0,1,61),x.shape)),
        net=phi(x[:,-1]),variation=np.log(np.sqrt(q[:,0])),imbalance=(weight*np.sign(u)).sum(1),
        raw_location=location(x),local_location=location(z),local_mean=phi(z[:,:-1]).mean(1),
        current=phi(z[:,-1]),scale_change=y[:,-1],mean_scale=y.mean(1),
        scale=np.log(w[:,-1]),spread=T.spread.to_numpy()[use],clock=np.flatnonzero(use)/264)
    for name,v in features.items():
        assert np.isfinite(v).all()
        r.loc[use,name]=v
    return r


def interior(T,ms,bid):
    t=T.origin.to_numpy()
    p,c,w=T[["close","centre","width"]].to_numpy().T
    j=np.searchsorted(ms,t,side="left")
    inside=np.zeros(len(T),bool)
    for i in range(1,len(T)):
        a,b=j[i-1:i+1]
        if a==b or np.diff(np.r_[t[i-1],ms[a:b],t[i]]).max()>5000:
            continue
        levels=c[i-1]+np.arange(-3,4)*w[i-1]
        k=np.searchsorted(levels,p[i-1])
        if 0<k<len(levels):
            inside[i]=(levels[k-1]<min(p[i-1],bid[a:b].min())
                       and max(p[i-1],bid[a:b].max())<levels[k])
    return inside