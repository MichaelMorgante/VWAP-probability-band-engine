"""Review only. The renderer has no route into the decision engine."""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as md
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def local(t):
    return pd.to_datetime(t, unit="ms", utc=True).tz_convert(NY)


def account(frame, policy, cost):
    return frame.loc[(frame.policy == policy) & (frame.scenario == cost)]


def inspect_at(meta, tables, policy, cost, cut):
    r = meta["rules"]
    if not r["start"] <= cut <= r["close"]+r["cap"]:
        raise ValueError("Outside replay")
    log = account(tables["decisions"], policy, cost)
    if log.empty:
        raise ValueError("Unknown account")
    events = []
    for row in log.to_dict("records"):
        t = row["origin"]
        if t > cut:
            continue
        events.append((t, "intent", row["side"], None))
        for key, label, price in (("entry","fill","price"), ("trigger","trigger",None),
                                  ("exit","exit","liquidation"), ("known","known",None)):
            u = row.get(key)
            if pd.notna(u) and u <= cut:
                kind = row["status"] if key == "known" else label
                events.append((int(u), kind, row["side"], row.get(price)))
    ev = pd.DataFrame(events, columns=["t","event","side","price"]).sort_values("t",kind="stable")
    eq = account(tables["equity"], policy, cost)
    frames = [tables["geometry"], tables["candles"], tables["forecasts"], eq]
    return (ev, *(f.loc[f.t <= cut].copy() for f in frames))


def chart(meta, tables, policy, cost, cut):
    ev, geo, bars, laws, eq = inspect_at(meta, tables, policy, cost, cut)
    r = meta["rules"]
    start = r["start"]
    fig, axes = plt.subplots(3, 1, figsize=(13,8), sharex=True,
                             gridspec_kw={"height_ratios":[3,2,1]}, layout="constrained")
    ax, ghost, cash = axes
    fig.suptitle(f"{policy}   /   {cost}   •   {local(cut):%d %b %Y   %H:%M:%S} NY")
    for pane, name, dt in [(ax,"RMS15",60000),(ghost,"m60_H60_5s",5000)]:
        g = geo.loc[geo.model == name]
        x = local(g.t.to_numpy())
        right = local((g.t+dt).clip(upper=min(cut,r["close"])).to_numpy())
        for key, col in [("centre","#4267ab"),("l1","#008462"),("u1","#008462"),
                         ("l2","#d88212"),("u2","#d88212"),("l3","#c14155"),("u3","#c14155")]:
            ok = g[key].notna().to_numpy()
            if ok.any():
                pane.hlines(g.loc[ok,key].astype(float), x[ok], right[ok],
                            color=col, lw=1.35)
        pane.grid(alpha=.12)
    for b in bars.itertuples():
        x = local(b.t)
        col = "#047a62" if b.close >= b.open else "#ab334e"
        ax.vlines(x,b.low,b.high,color=col,lw=1)
        ax.vlines(x,b.open,b.close,color=col,lw=5)
        ax.scatter(x,b.close,color=col,s=8)
    for k, marker, col in [("fill","o","#2156cf"),("exit","X","#111827")]:
        z = ev.loc[ev.event == k]
        if len(z):
            ax.scatter(local(z.t.to_numpy()),z.price.astype(float),s=62,marker=marker,
                       label=k,color=col,edgecolors="white",zorder=5)
    intents = ev.loc[(ev.event == "intent") & (ev.side != 0)]
    for side, marker in [(1,"^"),(-1,"v")]:
        z = intents.loc[intents.side == side]
        if len(z):
            ax.scatter(local(z.t.to_numpy()),[.94]*len(z),transform=ax.get_xaxis_transform(),
                       marker=marker,color="#7633a0",s=35,label="long intent" if side==1 else "short intent")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left",ncol=4,fontsize=8)
    g = geo.loc[geo.model == "m60_H60_5s"]
    ghost.scatter(local(g.t.to_numpy()),g.price.astype(float),s=6,color="#273750")
    cash.step(local(eq.t.to_numpy()),eq.points.astype(float),where="post",color="#2c5485")
    cash.axhline(0,color="#909090",lw=.6)
    cash.xaxis.set_major_formatter(md.DateFormatter("%H:%M:%S",tz=NY))
    cash.set_xlim(local(start-3000),local(cut+3000))
    ax.set_ylabel("M1 bid at completion")
    ghost.set_ylabel("5 s midpoint")
    cash.set_ylabel("Marked points")
    cash.set_xlabel("New York time   •   blue centre / green inner / orange middle / red outer")
    return fig, ev, laws