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


def chart(meta, tables, policy, cost, cut, *, dark=False):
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
        for key, col in [("centre",("#58a6ff" if dark else "#4267ab")),("l1",("#00e5a0" if dark else "#008462")),("u1",("#00e5a0" if dark else "#008462")),
                         ("l2",("#ffab40" if dark else "#d88212")),("u2",("#ffab40" if dark else "#d88212")),("l3",("#ff5364" if dark else "#c14155")),("u3",("#ff5364" if dark else "#c14155"))]:
            ok = g[key].notna().to_numpy()
            if ok.any():
                pane.hlines(g.loc[ok,key].astype(float), x[ok], right[ok],
                            color=col, lw=1.35)
        pane.grid(alpha=.12)
    for b in bars.itertuples():
        x = local(b.t)
        col = ("#26d9a0" if dark else "#047a62") if b.close >= b.open else ("#f85165" if dark else "#ab334e")
        ax.vlines(x,b.low,b.high,color=col,lw=1)
        ax.vlines(x,b.open,b.close,color=col,lw=5)
        ax.scatter(x,b.close,color=col,s=8)
    for k, marker, col in [("fill","o",("#58a6ff" if dark else "#2156cf")),("exit","X",("#ffffff" if dark else "#111827"))]:
        z = ev.loc[ev.event == k]
        if len(z):
            ax.scatter(local(z.t.to_numpy()),z.price.astype(float),s=62,marker=marker,
                       label=k,color=col,edgecolors="white",zorder=5)
    intents = ev.loc[(ev.event == "intent") & (ev.side != 0)]
    for side, marker in [(1,"^"),(-1,"v")]:
        z = intents.loc[intents.side == side]
        if len(z):
            ax.scatter(local(z.t.to_numpy()),[.94]*len(z),transform=ax.get_xaxis_transform(),
                       marker=marker,color=("#c084fc" if dark else "#7633a0"),s=35,label="long intent" if side==1 else "short intent")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left",ncol=4,fontsize=8)
    g = geo.loc[geo.model == "m60_H60_5s"]
    ghost.scatter(local(g.t.to_numpy()),g.price.astype(float),s=6,color=("#d1d9e0" if dark else "#273750"))
    cash.step(local(eq.t.to_numpy()),eq.points.astype(float),where="post",color=("#58a6ff" if dark else "#2c5485"))
    cash.axhline(0,color=("#586574" if dark else "#909090"),lw=.6)
    cash.xaxis.set_major_formatter(md.DateFormatter("%H:%M:%S",tz=NY))
    cash.set_xlim(local(start-3000),local(cut+3000))
    ax.set_ylabel("M1 bid at completion")
    ghost.set_ylabel("5 s midpoint")
    cash.set_ylabel("Marked points")
    cash.set_xlabel("New York time   •   blue centre / green inner / orange middle / red outer")
    if dark:
        fig.patch.set_facecolor("#0d1117")
        if fig._suptitle is not None:
            fig._suptitle.set_color("#f0f6fc")

        for pane in axes:
            pane.set_facecolor("#111820")
            pane.tick_params(colors="#c9d1d9")
            pane.xaxis.label.set_color("#c9d1d9")
            pane.yaxis.label.set_color("#c9d1d9")
            pane.title.set_color("#f0f6fc")

            for spine in pane.spines.values():
                spine.set_color("#30363d")

            pane.grid(True, color="#30363d", alpha=.55, linewidth=.55)

            legend = pane.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor("#161b22")
                legend.get_frame().set_edgecolor("#30363d")
                for text in legend.get_texts():
                    text.set_color("#e6edf3")

    return fig, ev, laws