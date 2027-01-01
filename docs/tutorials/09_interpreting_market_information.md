# 09 · Interpret market information

[All tutorials](README.md) · [Heatmap](06_reading_the_probability_heatmap.md) · [Overlay](07_understanding_the_overlay.md)

**Start with what changed.** A wider structural band, a local midpoint above its centre and a concentrated forecast are three different observations. Each uses a different clock or reference. The examples below are invented arithmetic exercises. They are not measured market results.

## 1. Did price move, or did the band move?

The upper green level is the reference plus one width. The lower green level is the reference minus one width. Follow both sides before calling a change expansion or contraction.

| Illustration | Reference | Width | Lower green | Upper green |
|---|---:|---:|---:|---:|
| Starting state | 25,000 | 20 | 24,980 | 25,020 |
| Reference rises by 5 | 25,005 | 20 | 24,985 | 25,025 |
| Width increases by 5 instead | 25,000 | 25 | 24,975 | 25,025 |
| Width falls by 5 instead | 25,000 | 15 | 24,985 | 25,015 |

Both the second and third rows put the upper level at 25,025. Only the third represents expansion. If price stayed at 25,023, it would move from outside to inside the upper boundary in both cases without a price reversal.

**Expansion** means the running structural scale increased. **Contraction** means it decreased. The width responds to completed-close distances from the reference and retains earlier observations. It does not specify which way the next price will move.

## 2. Can the structural and local readings disagree?

Suppose the completed bid close is 25,010, structural VWAP is 25,000 and structural width is 20. The close is **+0.5 structural widths** above its reference. A few seconds later the midpoint could be 25,009 with a local centre of 25,012 and a local width of 3. That midpoint is **−1 local width** below its own centre.

Both readings can be correct. The first uses a completed bid candle and a session reference. The second uses a more recent midpoint and a local reference. Before interpreting disagreement, compare publication times, quote freshness, the bid/ask spread and the units. Do not average the two numbers as though they were votes on the same event.

## 3. Is the forecast more concentrated?

In [the demo](05_running_the_live_model.md#first-run-offline), choose one horizon and route. Fix the price range and bin width. Pick two ready issues in Details. For both, add the probabilities over the same price interval and inspect the two tails.

- More mass in a fixed absolute interval can mean the distribution moved towards it. The distribution need not have narrowed.
- To study concentration around the issue price, compare equally wide intervals centred on each issue's own bid. Use exact bin boundaries or acknowledge the approximation.
- To study dispersion, consider how wide a price interval is needed to contain the same central probability. Include tail mass. A brighter screen on its own is insufficient because the colour scale can change.

Concentration describes what the model assigns to possible endpoints. Reliability requires separate evidence about how often comparable forecasts were borne out. Consecutive M15 rows overlap, so neighbouring rows are not independent confirmations.

## 4. How can activity rise while the endpoint barely moves?

Consider two simplified paths from 100 to 101. One moves directly by one point. The other moves from 100 to 104 and back to 101. Their final change is identical. Summing squared increments gives 1 for the first path and 25 for the second.

The activity display uses the square root of forecast realised variation. It describes movement along a path in points. It can be large even when the terminal bid remains near its starting value. A **+20% vs recent** reading would refer to a movement scale 1.2 times its comparison scale. It would say nothing about a 20% price increase.

## 5. Which probability answers the question?

| Question | Relevant quantity |
|---|---|
| Where is the latest completed close relative to VWAP? | Structural displacement in structural widths |
| Where does the local midpoint sit in its reference distribution? | Descriptive occupancy and local geometry |
| Where could the bid finish in 15 minutes? | An M15 terminal distribution issued at a specified time |
| Could price visit a barrier at any point before expiry? | A touch probability over the path |
| Which of two barriers would be reached first? | A competing first-passage probability with explicit barrier and clock definitions |
| What would an actual simulated account retain? | Ordered executable fills, costs, account availability and exits |

A path can hit an upper barrier, then a lower one, then finish near the starting bid. A terminal heatmap alone cannot tell you the order. Neither a ghost percentile nor a band colour is a calibrated probability of a profitable trade.

**A useful reading exercise** · Pick a synthetic issue. Write down its time, horizon, origin bid, price interval, mass and both tails. Then describe one path that could finish inside the interval after leaving it first. If both statements make sense together, you have separated endpoint uncertainty from path risk.

[Return to the guide index](README.md) · [Explore the research notebooks](../../notebooks/README.md)
