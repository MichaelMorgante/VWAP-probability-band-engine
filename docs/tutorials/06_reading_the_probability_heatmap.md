# 06 · Read a probability heatmap

[All tutorials](README.md) · [Start the synthetic demo](05_running_the_live_model.md#first-run-offline) · [Live Trading](../../notebooks/live/live_trading.ipynb)

**Read one row from left to right.** It answers a specific question. Given the information available when this forecast was issued, in which price interval might the bid finish at expiry?

In section 5 select **M15** and expand **Details / Activity, history, routes and tails**. No broker connection is needed for this exercise.

## Identify the forecast

| On screen | How to read it |
|---|---|
| ISSUE NY | New York time at which the forecast originates. Each row belongs to its own issue. |
| ORIGIN BID | Bid at that issue. A white ring marks it when it lies inside the visible range. |
| EXPIRY NY | The time at which the terminal bid is being forecast. |
| AT DISPLAY TIME | Remaining time or Expired. A selected older forecast can have less time left than its original horizon. |
| DISTRIBUTION | The route that supplied this row. N/A indicates an unavailable distribution. |
| SOURCE | How the row entered this session. Check for reconstruction, synthetic replay or provisional operation. |

The horizontal axis contains **absolute bid prices**. The vertical axis identifies issue minutes. Colour represents the probability assigned to a price interval in that row. Use the colour bar for the current view. Its scale can change when you change the view. Grey rows are unavailable and carry no assigned probabilities.

## Follow one issue across horizons

For a 10:00 NY issue the expiries are 10:01 for M1, 10:05 for M5 and 10:15 for M15. At 10:06 only that M15 forecast is still active. A newer 10:06 M15 issue would expire at 10:21. It answers a different question.

1. Choose **Issued history** in Details. Select a time under **Issue NY** and read the card.
2. Change the horizon. Re-select the same issue if available. Compare the origin and the expiry before comparing colours.
3. Choose **Latest issue** to inspect the newest available row. Use **Active (unexpired)** to return to forecasts that have time remaining.

The display keeps the original issue and expiry. Changing a setting does not retrain the distribution or rewrite an old forecast. Adjacent rows can refer to overlapping slices of market time.

## Read a probability precisely

With **Bin (pts)** set to 5, a table row labelled `(25,000, 25,005]` means strictly above 25,000 and at or below 25,005. The table reports probability for that whole interval. It is not the probability of finishing at the exact number 25,005.

For a worked arithmetic example, suppose two adjacent five-point bins carry 8% and 6%. The probability for their combined ten-point interval is **14%**. These invented numbers demonstrate addition only. For your actual row use the printed values in Details.

For any available row, the left tail, all visible bins and the right tail add to 100% up to rounding. The left tail includes prices at or below the first boundary. The right tail contains prices strictly above the last boundary. The chart shows the interior bins. If the visible bins total 92%, the remaining 8% is shared between the two tails.

### Adjust the view

- **Auto absolute range** follows visible forecasts. Turn it off to set **Lower price** and **Upper price**. Cropping changes what you see. It does not remove the probability beyond the edges.
- **Bin (pts)** groups prices. A wider bin can look brighter simply because it includes more prices. Hold the bin width, route, horizon and range fixed for a fair comparison.
- **Route** appears for M15. **Standalone router** uses the dedicated M15 terminal route with its existing fallback rules. **Common-path M15** uses the 15-minute endpoint of the shared path model. M1 and M5 use common-path endpoints. Check the actual distribution label for the selected row.
- **Activity** reports a movement scale in points. M1 and M5 use one-second midpoint observations for this quantity. M15 uses minute bid closes. The heatmap itself forecasts the terminal bid at all three horizons.

## Three different events

A bid can rise through a level, fall below it, and finish below that level. In that case a touch occurred and a finish above did not. Whether a trade made money also depends on entry, which boundary was reached first, the bid/ask spread and execution costs. A bright region alone answers none of those path questions.

**Next** · [Compare the overlay with the heatmap](07_understanding_the_overlay.md) · [Interpret changing market information](09_interpreting_market_information.md)
