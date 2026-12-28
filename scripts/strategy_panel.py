"""Notebook controls for bounded historical strategy review."""
import json
import traceback
import ipywidgets as w
import matplotlib.pyplot as plt
from IPython.display import display
from scripts.strategy_lab import Plan, POLICIES, COSTS
from scripts.strategy_review import chart, account, local


def panel(folder=None):
    p = Plan()
    def pick(key, options):
        return w.Dropdown(description=key, options=options, value=getattr(p,key),
                          layout=w.Layout(width="285px"))
    fields = dict(session=pick("session",["2025-06-03","2025-06-04"]),
        start=pick("start",[(f"{t//60:02}:{t%60:02}",t) for t in range(570,824)]),
        minutes=pick("minutes",range(1,16)), age=pick("age",[5,2]),
        hold=pick("hold",range(1,16)), strategy=pick("strategy",list(POLICIES)),
        comparator=pick("comparator",list(POLICIES)))
    for key in ("stop","target","breakeven","trail"):
        fields[key] = w.IntText(description=key,value=0,layout=w.Layout(width="215px"))
    run = w.Button(description="Run comparison",button_style="primary")
    restore = w.Button(description="Load JSON")
    config = w.Textarea(value=p.configuration(),layout=w.Layout(width="98%",height="75px"))
    status = w.Label("Choose a plan and run. The viewer keeps the last executed settings.")
    out = w.Output()

    def load(_):
        try:
            plan = Plan(**json.loads(config.value))
            for key, widget in fields.items():
                widget.value = getattr(plan,key)
            status.value = "Loaded. Run to apply."
        except Exception as exc:
            status.value = str(exc)

    def execute(_):
        run.disabled = True
        out.clear_output()
        try:
            plan = Plan(**{k:v.value for k,v in fields.items()})
            config.value = plan.configuration()
            status.value = "Replaying native groups…"
            with out:
                meta, tables, path = plan.run(folder)
                print("Executed",plan.configuration())
                print("Local record",path.name)
                r = meta["rules"]
                end = r["close"]+r["cap"]
                policy = w.Dropdown(options=plan.names(),value=plan.strategy,description="Account")
                cost = w.Dropdown(options=list(COSTS),description="Cost")
                full = w.Checkbox(value=False,description="Show full results")
                cursor = w.SelectionSlider(options=[(local(t).strftime("%H:%M:%S"),t)
                    for t in range(r["start"],r["close"]+1,5000)]+[("End + buffer",end)],
                    continuous_update=False,layout=w.Layout(width="95%"))
                plot = w.Output()

                def draw(change=None):
                    with plot:
                        plot.clear_output(wait=True)
                        cursor.disabled = full.value
                        cut = end if full.value else cursor.value
                        fig, events, laws = chart(meta,tables,policy.value,cost.value,cut,dark=True)
                        display(fig)
                        plt.close(fig)
                        def show(f):
                            display(f.assign(ny=local(f.t.to_numpy())).drop(columns="t"))
                        show(events.tail(12))
                        show(laws.tail(4))
                        if full.value:
                            display(tables["summary"])
                            display(account(tables["decisions"],policy.value,cost.value))
                for widget in (policy,cost,full,cursor):
                    widget.observe(draw,names="value")
                display(w.HBox([policy,cost,full]),cursor,plot)
                draw()
            status.value = "Replay complete. Review is read-only."
        except Exception:
            status.value = "Run failed. See traceback."
            with out:
                traceback.print_exc()
        finally:
            run.disabled = False

    run.on_click(execute)
    restore.on_click(load)
    box = w.VBox([w.HTML("<b>Historical strategy lab</b> · NY start · duration and hold in minutes · age in seconds"),
                   w.Box(list(fields.values()),layout=w.Layout(display="flex",flex_flow="row wrap")),
                   w.Label("Risk distances in points. Zero disables. JSON records the last run or a plan to load."),
                   config,w.HBox([restore,run]),status,out])

    box.add_class("vwap-strategy-dark")
    box.layout.padding = "16px"
    box.layout.border = "1px solid #30363d"

    from IPython.display import HTML

    display(HTML("""
    <style>
    .vwap-strategy-dark {
        background: #0d1117 !important;
        color: #e6edf3 !important;
        border-radius: 10px;
        --jp-layout-color0: #0d1117;
        --jp-layout-color1: #161b22;
        --jp-ui-font-color1: #e6edf3;
        --jp-widgets-input-background-color: #161b22;
        --jp-widgets-input-color: #e6edf3;
        --jp-widgets-input-border-color: #30363d;
        --jp-widgets-label-color: #c9d1d9;
    }

    .vwap-strategy-dark label,
    .vwap-strategy-dark .widget-label,
    .vwap-strategy-dark .widget-html-content {
        color: #e6edf3 !important;
    }

    .vwap-strategy-dark select,
    .vwap-strategy-dark input,
    .vwap-strategy-dark textarea {
        background: #161b22 !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 5px !important;
        color-scheme: dark;
    }

    .vwap-strategy-dark table {
        background: #111820 !important;
        color: #e6edf3 !important;
    }

    .vwap-strategy-dark th {
        background: #212b36 !important;
        color: #f0f6fc !important;
    }

    .vwap-strategy-dark td {
        border-color: #30363d !important;
        color: #c9d1d9 !important;
    }

    .vwap-strategy-dark tr:nth-child(even) {
        background: #161b22 !important;
    }
    </style>
    """))

    return box
