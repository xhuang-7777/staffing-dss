# Sorting Staffing DSS

A decision support system that recommends how many inductors to staff for one sorting shift.
Each crew size is an alternative. The tool simulates the uncertain shift (parcel volume and
inductor speed) and ranks the alternatives by expected multi-attribute utility. The utility uses
**your** risk attitude and **your** priorities over labor cost, overtime and labor utilization.

## Run it

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens in your browser at http://localhost:8501. On Windows you can use `py -3` in place
of `python`.

## Use it (about 1 minute)

Everything is on one page. Answer the three steps on the left. The recommendation on the right
updates as soon as you click.

1. **Today's shift.** Pick Morning, Mid or Night. Adjust the expected number of parcels if
   today is different.
2. **How careful are you about a bad day?** Make one choice each for cost, overtime and
   utilization: *Take a chance*, *Average is fine*, *Be careful* or *Be very careful*.
   (*Fine-tune* lets you answer the exact certainty-equivalent question instead, and
   optionally two more questions for the 25 % and 75 % points.)
3. **What matters more to you?** For each pair, click toward the outcome that matters more.
   ◀◀ / ▶▶ means much more, ◀ / ▶ means more, = means the same.

The right side shows:

- the recommended number of inductors;
- how often that crew finishes on time, its average cost and overtime;
- whether it meets your on-time target (80 % by default), and a *close call* note when another
  option scores within 1 point (highlighted if that option meets the target and the best does not);
- a short note when your risk answers change the recommendation, and why;
- what changes with one more or one fewer person;
- the score of every option (20–30 people, step 1).

**🔍 See the trade-offs, risk and what-if analysis** (collapsed, at the bottom of the page)
has three tabs:

- **Trade-offs:** the cost vs on-time chart and a table of all options;
- **Risk:** cumulative risk profiles;
- **What-if:** how the recommendation changes when weights, volume or speed change.

Rarely changed inputs, such as wage, overtime rules, inductor speed and the options range, are
under **⚙️ Advanced settings** in the side panel.

## How the model works

**Decision.** Choose the number of inductors *n* for one sorting shift. There is one person per
induction station and 30 stations. Each crew size is one alternative.

**Uncertainty (Monte Carlo).** Each simulated shift draws the parcel volume *V* and the crew's
average speed *e* from triangular distributions. The app simulates 10,000 shifts per option
with a fixed seed. All options are evaluated on the same random draws (common random numbers),
so the only difference between them is *n*.

| Quantity | Formula |
|---|---|
| Sorting hours needed | T = V / min(n·e, sorter capacity) |
| Overtime per person | OT = max(0, T − (shift length − break)) |
| Labor cost | n·wage·shift length + n·OT·wage·OT multiplier |
| Utilization | min(1, T / (shift length − break)) |
| On time | OT ≤ allowed overtime before the cutoff |

**Risk attitude (step 2).** Each button is a preset answer to the certainty-equivalent
question: "A coin flip gives either the best or the worst outcome. What sure outcome is just as
good?" *Average is fine* is the midpoint, which means risk-neutral. The *careful* answers accept
a worse sure outcome to avoid the gamble. An exponential utility
u(z) = (1 − e^(−a·z)) / (1 − e^(−a)) is fitted through that answer. Users can answer the exact
question in *Fine-tune*. There they can also answer two chained questions (the certainty
equivalents of best-vs-answer and answer-vs-worst, i.e. the 0.75 and 0.25 utility points); the
curve is then fitted by least squares through all three points and the largest miss is shown as
a consistency check.

Note that a *careful* curve is flat near the best outcome: it mostly penalizes really bad days.
So being careful does not always mean more people. When two crew sizes both rarely have bad
days, the careful user cares less about their small difference in average overtime, and the
cheaper option can win. The app explains this when it happens.

**Priorities (step 3).** AHP pairwise comparisons on the Saaty scale (= is 1, ◀/▶ is 3,
◀◀/▶▶ is 7). Weights come from the principal eigenvector. The consistency ratio is checked
(≤ 0.10 counts as consistent). When it is too high, the app names the comparison that conflicts
with the other two and offers a one-click fix.

**Recommendation.** Overall utility is additive, U = Σ wₖ·uₖ(xₖ), and is averaged over all
simulated shifts. The option with the highest expected utility wins. The score shown is
E[U] × 100. The utility range of each attribute runs from the worst to the best simulated
outcome over all options. The on-time target is a warning by default; in Advanced settings it
can be made a hard constraint, which rules out options below the target before ranking.

**Data.** Defaults were estimated with `clean_data.py` from 3.18 M cleaned parcel scans of
sorter EWR-Sorter-04, Nov 13–19 2026. The volume figures are sorter throughput, not true
demand; replace them with WMS volume when it is available.

**Assumptions.**

- 30-min paid break.
- The whole crew stays for overtime, and nobody is released early.
- Volume and speed are independent.
- Exception parcels (about 2.6 %) are handled by separate staff.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `dss/model.py` | Monte Carlo simulation, CE utility fitting, AHP, MAUT, sensitivity |
| `clean_data.py` | Cleans the raw sorter logs into `data/cleaned/` (re-run when new data arrives) |
| `data/cleaned/params.json` | Default distribution parameters read by the app |

The raw logs (`data/AllSortResult-*.csv`, about 1.7 GB) are only needed to re-run
`clean_data.py`. The app itself only needs `data/cleaned/params.json`, and it has built-in
fallback values if that file is missing.
