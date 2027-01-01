# 07 · Understand the MT5 overlay

[All tutorials](README.md) · [Live Trading](05_running_the_live_model.md) · [Indicator source](../../mql5/VWAP_Adaptive.mq5)

The indicator draws a published model snapshot on **US100.cash M1**. You can read this guide without opening a terminal. The ordinary offline heatmap demo runs inside the notebook and needs no indicator.

## Before using a connected display

Connected monitoring and indicator testing require separate authorisation. For an approved installation follow [the one-time indicator procedure](../offline_setup.md#mt5-indicator). Use one copy of `VWAP_Adaptive.mq5`, compiled in the intended terminal's data folder. Old overlays can leave an ambiguous chart. Keep disconnected previews separate from connected operation.

Start with the notebook status, quote age and the acknowledgement for the current batch. An unconfirmed display can belong to an earlier update. A hidden, stale or unconfirmed chart is unavailable. Default display settings alone do not authorise live operation.

## Read the solid steps

The structural layer uses completed one-minute bid candles. At publication, the blue reference and six levels move to their new values. The horizontal step lasts until another publication supersedes it. A vertical join marks the update. It is not a price path between the levels.

| Default colour | Meaning |
|---|---|
| Blue | The current anchored, tick-volume-weighted reference |
| Green | One adaptive width above and below the reference |
| Orange | Two widths above and below |
| Red | Three widths above and below |

The width is a running root-mean-square measure of bid closes relative to the evolving reference. A green line does not carry a fixed probability of a bounce. For a simple arithmetic example, a reference of 25,000 and width of 20 give upper steps at 25,020, 25,040 and 25,060. The corresponding lower steps are 24,980, 24,960 and 24,940.

## Read the shorter ghost lines

The local layer uses the **midpoint**, halfway between bid and ask. It can publish a new snapshot every five seconds when the inputs are ready. The finite dotted segments help you see the current levels. Their drawn length does not specify a future forecast horizon or a history of previous publications.

The ghost legend describes **occupancy**, the position of observations in a local distribution. The colour pairs below correspond to the current indicator labels.

| Ghost pair | Lower quantile | Upper quantile |
|---|---:|---:|
| Green | 15% | 85% |
| Orange | 5% | 95% |
| Red | 0.5% | 99.5% |

**EMP** uses the available empirical descriptive shape. **GAUSS** identifies the Gaussian fallback. An 85th percentile describes a location in the relevant distribution. It does not mean an 85% chance that the next candle closes below that line. For future terminal bids, use the [probability heatmap](06_reading_the_probability_heatmap.md).

## Read the three information areas

**Top right · Bands.** Read the published price and change for each level. UP and DN refer to movement of that level. S5 VWAP measures the reference shift over five minutes when sufficient post-anchor history is available. It is separate from the five-second ghost clock. LDN open and NY open compare the available bid with the respective opening references.

**Upper left · Ghost.** The legend identifies the method and quantiles. A missing label can reflect unavailable input or limited chart space. Check ghost readiness in the notebook before interpreting what you see.

**Lower left · Market context.** Where available, M1 and M5 activity refer to midpoint movement and M15 activity to bid closes. Read the M15 issue time beside the value. The comparisons show percentage changes in movement scale against recent or seasonal baselines. The market regime, regime probability and setup eligibility rows can display **N/A**. The current indicator supplies no numerical probabilities or actionable decisions in those rows. A blank or unavailable field means neither a zero probability nor a rejected trade.

**Try this** · Compare the upper and lower green shifts. If both move up equally, the centre has moved and the width has stayed constant. If they move apart, the width has increased. [Guide 09](09_interpreting_market_information.md) works through the difference.
