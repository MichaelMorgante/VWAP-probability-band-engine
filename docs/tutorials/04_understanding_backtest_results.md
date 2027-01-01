# 04 · Read a Strategy Lab report

[All tutorials](README.md) · [Run a backtest](03_running_a_backtest.md) · [Strategy Lab](../../notebooks/backtesting/strategy_lab.ipynb)

**Start with the date banner.** In a completed ordinary simulation, check the selected period, entry, bracket, direction and New York window. Read the counts of complete, unavailable and flat dates before looking at total points. An unavailable day can change what the total represents.

## Two questions on one screen

**What happened to the account?** The cards and the two curves follow an account with one position at a time. A pending order can reserve that position.

**What happened to each eligible signal?** The **Every eligible signal** table evaluates the execution of each proposal in isolation, even when the account was busy. A proposal can fail to fill or have an unknown outcome.

| Isolated paths | How to read the row |
|---|---|
| All eligible | Every qualifying proposal after the direction and time filters |
| Submitted | The account was free to try the order. Submission does not guarantee a fill. |
| Blocked · occupied | A reservation or open position prevented submission. The hypothetical outcome is still examined. |
| Blocked · unknown | An earlier unresolved fill made subsequent account availability uncertain. |

For **Signals**, the last three rows add to **All eligible**. Within any row, **Resolved + No fill + Unknown = Signals**. Do not add the Dates column across rows. One date can appear in several groups. Isolated Win %, Pts / fill and PF use resolved fills, including individually resolved paths on incomplete account dates.

## Follow a second qualifying entry

Suppose one S order fills at 09:45 NY and stays open until 10:03. At 09:52 a genuinely new qualifying S signal appears. At 10:15 the account is free again. Assume all three isolated paths resolve. This is a timing illustration, not an observed backtest.

| Decision | Every eligible signal | One-position account |
|---|---|---|
| 09:45 | Evaluated | Submitted and filled |
| 09:52 | Evaluated | Blocked · occupied |
| 10:15 | Evaluated | Submitted and filled |

You would count three eligible proposals and two account fills. To investigate 09:52, locate the proposal in the individual rows and compare **account** with **isolated** and **isolated_pts**. That hypothetical outcome does not enter equity. Several candle touches can belong to a single contact episode, so a second touch need not produce another proposal.

**There is no concurrent-position account switch in this version.** Adding all isolated points would ignore shared exposure, the order of exits and simultaneous drawdown. Related opportunities may depend on the same underlying price move.

## Read the account cards

| Card | Meaning |
|---|---|
| Known points | Sum of net points on complete account dates. These are price points, not a cash return. |
| Trades | Settled account fills on complete dates. Unfilled attempts do not count. |
| Win % | Percentage of those trades with positive net points. A flat result is not a win. |
| Points / trade | Known points divided by Trades, when defined. |
| Profit factor | Sum of positive net results divided by the magnitude of negative results. With no losses the ratio is undefined here. |
| Daily Sharpe | Mean daily points divided by their sample standard deviation, including complete flat dates. It is unannualised. One day cannot supply a sample deviation. |
| Segment DD | Largest peak-to-trough fall in cumulative daily points within a continuous known segment, measured from at least a zero starting peak. |

A dash means unavailable or undefined. A flat complete date has known account performance and no settled trade. An unknown outcome is never treated as a zero.

## Read the charts and rows

**Segment equity** adds daily account points. **Drawdown** plots the shortfall below the running peak as a negative value. Amber breaks mark unknown account dates. The next known segment starts afresh. You cannot infer a continuous balance across a break, or the worst intraday floating loss from daily endpoints.

In the individual rows, **origin** identifies the decision. **entry** and **price** record the simulated fill. **trigger** and **cause** describe the exit condition. **exit** and **liquidation** describe the closing fill. Decision, trigger and fill times can differ. A bid chart alone cannot show the full ask-side cost. For each day compare proposals, attempts, busy, after, settled, unknown and points against the banner.

The separately gated registered research view may include **declined** opportunities, chart replay and preset-specific controls. Those require the registered inputs. The basic S simulator does not reproduce those screens.

**Try this** · Rerun exactly the same verified dates with the other bracket. Check whether the eligible count stayed fixed while account occupancy changed. A result on a selected day is descriptive. It does not establish an independent edge.

[Back to the run controls](03_running_a_backtest.md) · [Troubleshooting](08_troubleshooting.md)
