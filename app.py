"""
Warehouse Sorting Staffing DSS  -  run with:  py -3 -m streamlit run app.py

Layout: one page. Left = three short steps (shift, risk attitude, priorities).
Right = live recommendation. Below = optional deeper exploration.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dss.model import (ATTRS, LABELS, SHIFT_PRESETS, Scenario, ahp_weights, attribute_ranges,
                       exp_utility, exp_utility_inv, expected_attr_utilities, fit_risk_parameter,
                       fit_risk_parameter_points, from_z, load_params, pairwise_matrix,
                       risk_attitude, simulate, stable_interval, to_z, utilities, weight_sweep)

st.set_page_config(page_title="Staffing Advisor", page_icon="📦", layout="wide")

# layout fixes for narrow columns: let segmented buttons wrap instead of being clipped,
# let metric labels wrap instead of "Finishes on ti…", keep AHP labels on one line
st.markdown("""<style>
[data-testid="stButtonGroup"] > div { overflow: visible; }
[data-testid="stButtonGroup"] button { flex: 1 1 auto; min-width: 0; padding-left: 6px; padding-right: 6px; }
[data-testid="stButtonGroup"] button p { white-space: normal; line-height: 1.15; }
[data-testid="stMetricValue"] { font-size: clamp(1.5rem, 2.3vw, 2.25rem); }
[data-testid="stMetricValue"] > div { overflow: visible; }
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"] p { white-space: normal; overflow: visible; }
[class*="st-key-ahp_"] button { padding-left: 2px; padding-right: 2px; }
.ahp-lbl { font-weight: 600; white-space: nowrap; font-size: 0.95rem; }
</style>""", unsafe_allow_html=True)

PARAMS, PARAMS_FROM_FILE = load_params(Path(__file__).parent / "data" / "cleaned" / "params.json")
STATIONS = int(PARAMS.get("induction_stations", 30))

# ---- chart style (reference palette: slots 1-3 + emphasis gray) ----
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SLOTS = [BLUE, ORANGE, AQUA]
MUTED, INK, INK2, GRID, AXIS = "#cfcfcf", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
PLOT_CFG = {"displayModeBar": False}


def style(fig, x_title, y_title, height=340, y_fmt=None, x_fmt=None, legend=False):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=40 if legend else 10, b=10),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(family=FONT, color=INK, size=13), hoverlabel=dict(font=dict(family=FONT)),
        showlegend=legend, barcornerradius=4,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)))
    fig.update_xaxes(title=dict(text=x_title, font=dict(color=INK2)), gridcolor=GRID,
                     linecolor=AXIS, tickfont=dict(color=INK2), zeroline=False, tickformat=x_fmt)
    fig.update_yaxes(title=dict(text=y_title, font=dict(color=INK2)), gridcolor=GRID,
                     linecolor=AXIS, tickfont=dict(color=INK2), zeroline=False, tickformat=y_fmt)
    return fig


UNIT = {
    "cost": dict(scale=1.0, step=10.0, fmt=lambda v: f"${v:,.0f}", slider="$%d"),
    "overtime": dict(scale=1.0, step=0.1, fmt=lambda v: f"{v:.1f} h", slider="%.1f h"),
    "utilization": dict(scale=100.0, step=1.0, fmt=lambda v: f"{v:.0f}%", slider="%d%%"),
}
SHORT = {"cost": "Cost", "overtime": "Overtime", "utilization": "Utilization"}

# preset answers to the certainty-equivalent question (position of the CE between worst=0
# and best=1). 0.5 = risk-neutral; lower = accepts a worse sure outcome to avoid the gamble.
RISK_LEVELS = {"Take a chance": 0.62, "Average is fine": 0.50, "Be careful": 0.38,
               "Be very careful": 0.26}
RISK_DEFAULT = "Average is fine"
TIE_POINTS = 1.0          # options scoring within this of the best are flagged as a close call
PAIRS = [("cost", "overtime"), ("cost", "utilization"), ("overtime", "utilization")]


def fmt(attr, v_natural):
    return UNIT[attr]["fmt"](v_natural * UNIT[attr]["scale"])


# ================================================================ state
def apply_preset():
    p = SHIFT_PRESETS[st.session_state.shift_preset]
    v = PARAMS["shift_volume"][p["key"]]
    st.session_state.update(shift_hours=p["shift_hours"], wage=p["wage"],   # volume in thousands
                            vol_min=round(v["min"] / 1000, 1), vol_mode=round(v["mode"] / 1000, 1),
                            vol_max=round(v["max"] / 1000, 1))


if "initialized" not in st.session_state:
    e = PARAMS["efficiency_crew_avg"]
    st.session_state.update(
        initialized=True, shift_preset=list(SHIFT_PRESETS)[0], break_hours=0.5, ot_mult=1.5,
        ot_allow=1.0, eff_min=int(e["min"]), eff_mode=int(e["mode"]), eff_max=int(e["max"]),
        capacity=int(PARAMS["sorter_capacity_parcels_per_hour"]["max_observed"]),
        staff_min=20, staff_max=min(30, STATIONS), staff_step=1, threshold=80,
        hard_target=False, ce_three=False, n_sims=10_000, seed=42)
    apply_preset()
ss = st.session_state

# ================================================================ sidebar: advanced
sb = st.sidebar
sb.header("⚙️ Advanced settings")
sb.caption("Optional. Defaults come from 3.18 M parcel scans (EWR sorter, Nov 13–19 2026) "
           "and site rules. Change them if today is unusual.")
with sb.expander("Shift & pay"):
    st.number_input("Shift length (h)", 4.0, 12.0, step=0.5, key="shift_hours",
                    help="Paid hours. Morning/Mid 7.5 h, Night 7 h (set by the shift choice).")
    st.number_input("Break without induction (h)", 0.0, 2.0, step=0.25, key="break_hours",
                    help="Paid break; sortable time = shift length − break.")
    st.number_input("Hourly wage ($/h)", 7.25, 60.0, step=0.5, key="wage",
                    help="Day shifts $16/h, night shift $18/h (set by the shift choice).")
    st.number_input("Overtime pay multiplier", 1.0, 3.0, step=0.25, key="ot_mult",
                    help="Time needed beyond the scheduled shift is paid at this multiple.")
    st.number_input("Allowed overtime before the cutoff (h)", 0.0, 4.0, step=0.25,
                    key="ot_allow", help="'On time' = everything sorted within shift end + this.")
with sb.expander("Inductor speed & sorter"):
    st.markdown("Parcels per person per hour (min / likely / max)")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Min", 100, 3_000, step=10, key="eff_min")
    c2.number_input("Likely", 100, 3_000, step=10, key="eff_mode")
    c3.number_input("Max", 100, 3_000, step=10, key="eff_max")
    st.number_input("Sorter capacity (parcels/h)", 5_000, 100_000, step=500, key="capacity",
                    help="Machine ceiling: more people cannot sort faster than this.")
with sb.expander("Options & on-time target"):
    c1, c2, c3 = st.columns(3)
    c1.number_input("From", 1, 60, step=1, key="staff_min")
    c2.number_input("To", 2, 60, step=1, key="staff_max",
                    help=f"One inductor per station; the site has {STATIONS} stations.")
    c3.selectbox("Step", [1, 2, 3, 5], key="staff_step")
    st.slider("On-time target (%)", 50, 99, key="threshold",
              help="Options finishing on time less often than this are flagged.")
    st.checkbox("Only recommend options that meet the on-time target", key="hard_target",
                help="Off: the target is a warning only, and the best score wins. "
                     "On: options below the target are ruled out first (if any option meets it).")

# ================================================================ header
st.title("📦 Staffing Advisor")
st.markdown("**How many inductors should we schedule for this shift?** "
            "Answer the three steps on the left – the recommendation on the right updates "
            "instantly.")
if not PARAMS_FROM_FILE:
    st.info("data/cleaned/params.json not found – using built-in defaults.")

left, right = st.columns([5, 6], gap="large")

# ================================================================ step 1
with left:
    st.subheader("1 · Today's shift", divider="gray")
    st.radio("Which shift?", list(SHIFT_PRESETS), key="shift_preset", horizontal=True,
             on_change=apply_preset)
    st.markdown("**How many parcels do you expect?** (thousands)")
    c1, c2, c3 = st.columns(3)
    c1.number_input("At least", 0.0, 2_000.0, step=5.0, format="%.1f", key="vol_min")
    c2.number_input("Most likely", 0.0, 2_000.0, step=5.0, format="%.1f", key="vol_mode")
    c3.number_input("At most", 0.0, 2_000.0, step=5.0, format="%.1f", key="vol_max")
    st.caption("Pre-filled from last week's data for this shift. Wage, overtime rules and "
               "inductor speed are under ⚙️ Advanced settings in the side panel.")

    errors = []
    if not ss.vol_min <= ss.vol_mode <= ss.vol_max or ss.vol_max <= 0:
        errors.append("Parcels: need At least ≤ Most likely ≤ At most.")
    if not ss.eff_min <= ss.eff_mode <= ss.eff_max:
        errors.append("Inductor speed (advanced settings): need Min ≤ Likely ≤ Max.")
    if ss.staff_min >= ss.staff_max:
        errors.append("Options (advanced settings): 'From' must be below 'To'.")
    if ss.break_hours >= ss.shift_hours:
        errors.append("Break must be shorter than the shift (advanced settings).")
    if errors:
        for msg in errors:
            st.error(msg)
        st.stop()

staff = list(range(int(ss.staff_min), int(ss.staff_max) + 1, int(ss.staff_step)))
if staff[-1] != ss.staff_max:
    staff.append(int(ss.staff_max))
sc = Scenario(float(ss.shift_hours), float(ss.break_hours), float(ss.wage), float(ss.ot_mult),
              float(ss.ot_allow), (ss.vol_min * 1000, ss.vol_mode * 1000, ss.vol_max * 1000),
              (ss.eff_min, ss.eff_mode, ss.eff_max), float(ss.capacity))


@st.cache_data(show_spinner=False, max_entries=64)
def run(sc_: Scenario, staff_: tuple, n_sims: int, seed: int):
    return simulate(sc_, staff_, n_sims, seed)


out = run(sc, tuple(staff), int(ss.n_sims), int(ss.seed))
ranges = attribute_ranges(out)

# ================================================================ step 2 (risk attitude)
QUESTIONS = {
    "cost": ("Coin flip: labor cost is **{best}** or **{worst}**. What is the *highest sure "
             "cost* you would accept instead?"),
    "overtime": ("Coin flip: overtime is **{best}** or **{worst}** per person. What is the "
                 "*most sure overtime* you would accept instead?"),
    "utilization": ("Coin flip: utilization is **{best}** or **{worst}**. What is the "
                    "*lowest sure utilization* you would accept instead?"),
}

risk, choice_of = {}, {}
with left:
    st.subheader("2 · How careful are you about a bad day?", divider="gray")
    st.caption("Each outcome is uncertain. *Careful* means you would rather give up a little "
               "on average to avoid a really bad day.")
    for attr in ATTRS:
        worst, best = ranges[attr]
        lo_v, hi_v = sorted((worst, best))
        st.markdown(f"**{LABELS[attr]}** – could be anywhere from {fmt(attr, lo_v)} "
                    f"to {fmt(attr, hi_v)} today")
        ch = st.segmented_control(LABELS[attr], list(RISK_LEVELS), default=RISK_DEFAULT,
                                  key=f"risk_{attr}", label_visibility="collapsed")
        choice_of[attr] = ch or RISK_DEFAULT

    with st.expander("Fine-tune: the exact coin-flip questions & your utility curves"):
        st.caption("Certainty-equivalent method. Your button choice sets the starting answer; "
                   "the curve is fitted so that u(your answer) = 0.5. Best outcome on the right.")
        st.checkbox("Also ask the two in-between questions (the 25% and 75% points), "
                    "and fit the curve through all three answers", key="ce_three")

        def snap(v_disp, u, a_, b_):
            lo_, hi_ = sorted((a_, b_))
            return float(min(max(round(v_disp / u["step"]) * u["step"], lo_), hi_))

        for attr in ATTRS:
            worst, best = ranges[attr]
            u = UNIT[attr]
            lo, hi = sorted((worst * u["scale"], best * u["scale"]))
            z0 = RISK_LEVELS[choice_of[attr]]
            default = snap(from_z(z0, worst, best) * u["scale"], u, lo, hi)
            st.markdown(QUESTIONS[attr].format(best=fmt(attr, best), worst=fmt(attr, worst)))
            val = st.slider(f"Sure {LABELS[attr].lower()}", float(lo), float(hi), value=default,
                            step=u["step"], format=u["slider"],
                            key=f"ce_{attr}_{choice_of[attr]}_{lo:.2f}_{hi:.2f}")
            z50 = float(to_z(val / u["scale"], worst, best))
            a = fit_risk_parameter(z50)
            pts_x, pts_y = [val], [0.5]
            best_d, worst_d = best * u["scale"], worst * u["scale"]
            if ss.ce_three and min(abs(val - best_d), abs(val - worst_d)) >= u["step"]:
                extra = {}
                for p_u, other, txt in ((0.75, best_d, "best"), (0.25, worst_d, "worst")):
                    d0 = snap(from_z(exp_utility_inv(p_u, a), worst, best) * u["scale"], u,
                              val, other)
                    a_lo, a_hi = sorted((val, other))
                    st.markdown(f"Coin flip: {LABELS[attr].lower()} is **{u['fmt'](other)}** "
                                f"or **{u['fmt'](val)}** (your sure answer above). Which sure "
                                f"{LABELS[attr].lower()} is just as good?")
                    extra[p_u] = st.slider(f"Sure {LABELS[attr].lower()} ({int(p_u * 100)}% point)",
                                           float(a_lo), float(a_hi), value=d0, step=u["step"],
                                           format=u["slider"],
                                           key=f"ce{int(p_u * 100)}_{attr}_{val}_{lo:.2f}_{hi:.2f}")
                zs = [float(to_z(extra[0.25] / u["scale"], worst, best)), z50,
                      float(to_z(extra[0.75] / u["scale"], worst, best))]
                a, miss = fit_risk_parameter_points(zs, [0.25, 0.5, 0.75])
                pts_x, pts_y = [extra[0.25], val, extra[0.75]], [0.25, 0.5, 0.75]
                note = (f"Fitted through 3 answers: a = {a:.2f} ({risk_attitude(a)}), "
                        f"largest miss {miss:.2f} in utility.")
                if miss > 0.10:
                    note += (" ⚠️ Your three answers do not lie on one smooth curve; the app uses "
                             "the closest fit. You may want to revisit one of them.")
                st.caption(note)
            risk[attr] = a
            zz = np.linspace(0, 1, 101)
            xs = from_z(zz, worst, best) * u["scale"]
            fig = go.Figure()
            fig.add_scatter(x=xs, y=zz, mode="lines", line=dict(color=AXIS, width=1.5),
                            name="average-only (risk-neutral)", hoverinfo="skip")
            fig.add_scatter(x=xs, y=exp_utility(zz, a), mode="lines",
                            line=dict(color=BLUE, width=2), name="you",
                            hovertemplate="%{x:,.1f} → utility %{y:.2f}<extra></extra>")
            fig.add_scatter(x=pts_x, y=pts_y, mode="markers", showlegend=False,
                            marker=dict(size=10, color=BLUE, line=dict(color="#fff", width=2)),
                            hoverinfo="skip")
            style(fig, LABELS[attr], "Utility", height=210, legend=True)
            if attr != "utilization":
                fig.update_xaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"uchart_{attr}")

# ================================================================ step 3 (AHP)
with left:
    st.subheader("3 · What matters more to you?", divider="gray")
    st.markdown("Compare two outcomes at a time and **click toward the one that matters "
                "more**. Example: if avoiding overtime matters much more to you than saving "
                "cost, click **▶▶** in the first row.  \n"
                "<span style='color:#666;font-size:0.85rem'>◀◀ / ▶▶ much more · ◀ / ▶ more · "
                "= equally important</span>", unsafe_allow_html=True)
    AHP_OPTS = ["◀◀", "◀", "=", "▶", "▶▶"]
    AHP_VALS = [7, 3, 1, 1 / 3, 1 / 7]
    judgments = {}
    for i, j in PAIRS:
        key = f"ahp_{i}_{j}"
        if key not in ss:                # set via state (no default=) so "Adjust" can change it
            ss[key] = "="
        a, b, c = st.columns([1.25, 2.5, 1.25], vertical_alignment="center", gap="small")
        a.markdown(f"<div class='ahp-lbl' style='text-align:right'>{SHORT[i]}</div>",
                   unsafe_allow_html=True)
        ch = b.segmented_control(f"{LABELS[i]} vs {LABELS[j]}", AHP_OPTS, key=key,
                                 label_visibility="collapsed")
        c.markdown(f"<div class='ahp-lbl'>{SHORT[j]}</div>", unsafe_allow_html=True)
        judgments[(i, j)] = AHP_VALS[AHP_OPTS.index(ch)] if ch else 1
    st.caption(f"Think of the full ranges: cost {fmt('cost', ranges['cost'][0])} → "
               f"{fmt('cost', ranges['cost'][1])}, overtime {ranges['overtime'][0]:.1f} h → "
               f"0 h, utilization {ranges['utilization'][0]:.0%} → 100%.")
    M = pairwise_matrix(judgments)
    weights, cr = ahp_weights(M)
    st.markdown("Your weights → " + " · ".join(f"{SHORT[a]} **{w:.0%}**"
                                              for a, w in zip(ATTRS, weights)))

    def relation(i, j, v):
        """Plain-language statement of one judgment, e.g. 'Cost > Overtime'."""
        if abs(np.log(v)) < 1e-9:
            return f"{SHORT[i]} = {SHORT[j]}"
        sym = "≫" if abs(np.log(v)) > np.log(4) else ">"
        return f"{SHORT[i]} {sym} {SHORT[j]}" if v > 1 else f"{SHORT[j]} {sym} {SHORT[i]}"

    def set_choice(key, value):
        ss[key] = value

    if cr > 0.10:
        # the comparison that disagrees most with what the other two imply; on ties prefer
        # one the user has not touched yet (still "=")
        pos = {a: k for k, a in enumerate(ATTRS)}
        cands = []
        for i, j in PAIRS:
            k = ({*ATTRS} - {i, j}).pop()
            implied = M[pos[i], pos[k]] * M[pos[k], pos[j]]
            gap = abs(np.log(M[pos[i], pos[j]]) - np.log(implied))
            cands.append((round(gap, 6), judgments[(i, j)] == 1, abs(np.log(implied)),
                          i, j, k, implied))
        _, _, _, i, j, k, implied = max(cands)
        v = min([1, 3, 7], key=lambda s: abs(np.log(s) - abs(np.log(implied))))
        fix = {1: "=", 3: "◀" if implied >= 1 else "▶", 7: "◀◀" if implied >= 1 else "▶▶"}[v]
        fix_val = AHP_VALS[AHP_OPTS.index(fix)]
        pair_ik = (i, k) if (i, k) in judgments else (k, i)
        pair_kj = (k, j) if (k, j) in judgments else (j, k)
        said = " and ".join(relation(*p, judgments[p]) for p in (pair_ik, pair_kj))
        with st.container(border=True):
            st.markdown(f"ℹ️ **Your answers don't quite add up.** You said {said}, so it "
                        f"follows that **{relation(i, j, fix_val)}** – but you picked "
                        f"{relation(i, j, judgments[(i, j)])}.")
            st.button(f"Adjust it for me  ({SHORT[i]} vs {SHORT[j]} → {fix})",
                      on_click=set_choice, args=(f"ahp_{i}_{j}", fix))
            st.caption(f"Or change any row yourself. Recommendations still work either way. "
                       f"(AHP consistency ratio {cr:.2f}; ≤ 0.10 counts as consistent.)")
    else:
        st.caption(f"✅ Your answers are consistent (AHP consistency ratio {cr:.2f}).")

# ================================================================ evaluate
util = utilities(out, ranges, risk)
eu_k = expected_attr_utilities(util)
EU = eu_k @ weights
U_sims = sum(w * util[k] for w, k in zip(weights, ATTRS))
thr = ss.threshold / 100
p_on_time = out["on_time"].mean(axis=1)
meets = p_on_time >= thr
constrained = bool(ss.hard_target and meets.any())


def pick(scores):
    """Best option; with the hard on-time target, only among options that meet it."""
    return int(np.argmax(np.where(meets, scores, -np.inf))) if constrained else int(np.argmax(scores))


best_i = pick(EU)
# the same choice with risk-neutral curves, to explain what the risk answers changed
EU_neutral = expected_attr_utilities(utilities(out, ranges, {k: 0.0 for k in ATTRS})) @ weights
neutral_i = pick(EU_neutral)
summary = pd.DataFrame({
    "Inductors": staff,
    "Score": EU * 100,
    "P(on time)": p_on_time,
    "Expected cost ($)": out["cost"].mean(axis=1),
    "Cost P90 ($)": np.percentile(out["cost"], 90, axis=1),
    "Expected overtime (h)": out["overtime"].mean(axis=1),
    "Overtime P90 (h)": np.percentile(out["overtime"], 90, axis=1),
    "Expected utilization": out["utilization"].mean(axis=1),
})
summary["Rank"] = summary["Score"].rank(ascending=False, method="min").astype(int)
rec = summary.iloc[best_i]


def neighbor_line(j):
    o = summary.iloc[j]
    d = int(o.Inductors - rec.Inductors)
    dc = o["Expected cost ($)"] - rec["Expected cost ($)"]
    money = f"${dc:,.0f} more" if dc > 0.5 else (f"saves ${-dc:,.0f}" if dc < -0.5 else "same cost")
    who = "person" if abs(d) == 1 else "people"
    return (f"**{d:+d} {who} ({int(o.Inductors)}):** {money} · on time "
            f"{rec['P(on time)']:.0%} → {o['P(on time)']:.0%} · overtime "
            f"{rec['Expected overtime (h)']:.1f} → {o['Expected overtime (h)']:.1f} h")


def why_text():
    top = ATTRS[int(np.argmax(weights))]
    if np.ptp(weights) < 0.02:
        prio = "you weigh cost, overtime and utilization equally"
    else:
        prio = f"you care most about **{LABELS[top].lower()}** ({weights.max():.0%})"
    att = []
    for a in ATTRS:
        r = risk_attitude(risk[a])
        if r == "risk-averse":
            att.append(f"careful about {LABELS[a].lower()}")
        elif r == "risk-seeking":
            att.append(f"willing to gamble on {LABELS[a].lower()}")
    att_txt = ("you are " + ", ".join(att)) if att else "you judge by the average outcome"
    return f"Best balance for your answers: {prio}, and {att_txt}."


# ================================================================ recommendation card
with right:
    with st.container(border=True):
        st.caption("RECOMMENDATION")
        st.markdown(f"<div style='font-size:3.4rem;font-weight:700;line-height:1.05;"
                    f"color:{INK}'>{int(rec.Inductors)} inductors</div>",
                    unsafe_allow_html=True)
        st.markdown(f"for the **{ss.shift_preset}** shift · score **{rec.Score:.0f}**/100 "
                    f"(best of {len(staff)} options, {staff[0]}–{staff[-1]} people)")
        m = st.columns(3)
        m[0].metric("Finishes on time", f"{rec['P(on time)']:.0%}",
                    help="Share of simulated shifts finished before the cutoff.")
        m[1].metric("Labor cost (avg)", f"${rec['Expected cost ($)']:,.0f}")
        m[2].metric("Overtime / person", f"{rec['Expected overtime (h)']:.1f} h",
                    help="Average overtime per inductor.")

        ok = summary[summary["P(on time)"] >= thr]
        if rec["P(on time)"] >= thr:
            st.success(f"✅ Meets your on-time target ({thr:.0%})."
                       + (" Options below the target were ruled out." if constrained
                          and not meets[int(np.argmax(EU))] else ""))
        elif len(ok):
            alt = ok.iloc[0]
            st.warning(f"⚠️ Below your on-time target ({thr:.0%}). "
                       f"**{int(alt.Inductors)} people** would meet it "
                       f"(on time {alt['P(on time)']:.0%}, cost ${alt['Expected cost ($)']:,.0f}).")
        else:
            # the largest crew is the most reliable (more people never lower the on-time share);
            # idxmax() would return the smallest crew when every option is at 0%
            top = summary.iloc[-1]
            st.error(f"⛔ Even {int(top.Inductors)} people finish on time only "
                     f"{top['P(on time)']:.0%} of days. Adding people alone can't fix this "
                     "shift – allow more overtime, move volume to another shift, or open more "
                     "stations.")

        # near-tie: options within 1 point of the best are practically as good
        close = [j for j in range(len(staff)) if j != best_i
                 and (meets[j] or not constrained)
                 and abs(summary.Score[j] - rec.Score) <= TIE_POINTS]
        close_ok = [j for j in close if meets[j]]
        if not meets[best_i] and close_ok:
            j = min(close_ok, key=lambda k: summary["Expected cost ($)"][k])
            o = summary.iloc[j]
            dc = o["Expected cost ($)"] - rec["Expected cost ($)"]
            money = f"for ${dc:,.0f} more" if dc > 0.5 else (
                f"and save ${-dc:,.0f}" if dc < -0.5 else "at the same cost")
            st.info(f"≈ **Close call: {int(o.Inductors)} people** score almost the same "
                    f"({o.Score:.1f} vs {rec.Score:.1f}) and meet your on-time target "
                    f"({o['P(on time)']:.0%}) {money}. Either is a reasonable choice. "
                    "To always prefer options that meet the target, tick the box under "
                    "⚙️ Advanced settings → Options & on-time target.")
        elif close:
            ns = [str(staff[j]) for j in sorted(close)]
            names = ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]
            st.caption(f"≈ Close call: {names} people score within {TIE_POINTS:.0f} point of "
                       f"{int(rec.Inductors)} – practically as good. The trade-offs below help "
                       "you choose.")

        st.markdown(why_text())
        if neutral_i != best_i and any(abs(a) > 0.3 for a in risk.values()):
            n0, n1 = staff[neutral_i], int(rec.Inductors)
            if any(a > 0.3 for a in risk.values()):
                msg = ("A *careful* answer mostly guards against really bad days (hours of "
                       "overtime, a very high bill). ")
                msg += (f"Options around {n1} people rarely have such days, so small "
                        "differences in the average count for less. If you simply want a "
                        "bigger safety margin, give overtime more weight in step 3 or set an "
                        "on-time target." if n1 < n0 else "More people protect you against them.")
            else:
                msg = "A *take a chance* answer accepts more risk of a bad day for a better average."
            st.caption(f"ℹ️ Your risk answers move the recommendation from {n0} to {n1} people. "
                       + msg)
        lines = [neighbor_line(j) for j in (best_i + 1, best_i - 1) if 0 <= j < len(summary)]
        st.markdown("\n".join(f"- {s}" for s in lines))

    st.markdown("**Score of every option** (higher = better fit for you)")
    colors = [BLUE if i == best_i else MUTED for i in range(len(staff))]
    fig = go.Figure(go.Bar(
        x=[str(n) for n in staff], y=summary.Score, marker_color=colors,
        text=[f"{v:.0f}" if i == best_i else "" for i, v in enumerate(summary.Score)],
        textposition="outside", textfont=dict(color=INK),
        customdata=np.column_stack([summary["P(on time)"], summary["Expected cost ($)"],
                                    summary["Expected overtime (h)"]]),
        hovertemplate=("%{x} people · score %{y:.1f}<br>on time %{customdata[0]:.0%}"
                       "<br>cost $%{customdata[1]:,.0f}<br>overtime %{customdata[2]:.1f} h"
                       "<extra></extra>")))
    style(fig, "Inductors", "Score (0–100)", height=260)
    fig.update_layout(bargap=0.45, yaxis_range=[0, 105])
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption("Hover a bar for its numbers. Score = expected utility × 100, averaged over "
               f"{ss.n_sims:,} simulated shifts.")

# ================================================================ explore
st.write("")
with st.expander("🔍 See the trade-offs, risk and what-if analysis"):
    t_trade, t_risk, t_what = st.tabs(["Trade-offs", "Risk", "What-if"])

with t_trade:
    fig = go.Figure()
    fig.add_scatter(x=summary["Expected cost ($)"], y=summary["P(on time)"], mode="lines",
                    line=dict(color=AXIS, width=1.5), hoverinfo="skip")
    fig.add_scatter(
        x=summary["Expected cost ($)"], y=summary["P(on time)"], mode="markers+text",
        text=[f"{n} people" if i == best_i else str(n) for i, n in enumerate(staff)],
        textposition="middle right",
        textfont=dict(color=INK2),
        marker=dict(size=[14 if i == best_i else 10 for i in range(len(staff))],
                    color=colors, line=dict(color="#fff", width=2)),
        customdata=np.column_stack([staff, summary["Expected overtime (h)"], summary.Score]),
        hovertemplate=("%{customdata[0]} people<br>cost $%{x:,.0f}<br>on time %{y:.0%}"
                       "<br>overtime %{customdata[1]:.1f} h<br>score %{customdata[2]:.1f}"
                       "<extra></extra>"))
    fig.add_hline(y=thr, line=dict(color=INK2, width=1), annotation_text=f"target {thr:.0%}",
                  annotation_font_color=INK2, annotation_position="bottom right")
    style(fig, "Expected labor cost ($)", "Chance of finishing on time", y_fmt=".0%",
          x_fmt="$,.0f", height=380)
    cx = summary["Expected cost ($)"]
    pad = (cx.max() - cx.min()) * 0.18 + 1
    fig.update_xaxes(range=[cx.min() - pad * 0.3, cx.max() + pad])
    fig.update_yaxes(range=[-0.05, 1.1])
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption("Each dot is one option; blue = recommended. Up and to the left is better "
               "(more reliable, cheaper).")

with t_trade:
    show = summary.copy()
    show.insert(0, "", np.where(show.index == best_i, "★", ""))
    show["Target"] = np.where(show["P(on time)"] >= thr, "✅ met", "⚠️ missed")
    for col_ in ["P(on time)", "Expected utilization"]:
        show[col_] = show[col_] * 100
    for col_ in ["Expected cost ($)", "Cost P90 ($)"]:
        show[col_] = show[col_].round().astype(int)
    st.dataframe(
        show, hide_index=True, width="stretch",
        column_config={
            "Score": st.column_config.NumberColumn(format="%.1f"),
            "P(on time)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                          max_value=100),
            "Expected cost ($)": st.column_config.NumberColumn(format="localized"),
            "Cost P90 ($)": st.column_config.NumberColumn(format="localized"),
            "Expected overtime (h)": st.column_config.NumberColumn(format="%.2f"),
            "Overtime P90 (h)": st.column_config.NumberColumn(format="%.2f"),
            "Expected utilization": st.column_config.NumberColumn(format="%.0f%%"),
        })
    st.caption("P90 = a bad day: 90% of simulated shifts are better than this.")
    st.download_button("Download table (CSV)", summary.to_csv(index=False).encode(),
                       "staffing_options.csv", "text/csv")

with t_risk:
    c1, c2 = st.columns([1, 3])
    with c1:
        metric = st.radio("Outcome", ["Overtime (h)", "Labor cost ($)", "Score"], key="cdf_m")
        default_sel = [staff[j] for j in (best_i, best_i - 1, best_i + 1) if 0 <= j < len(staff)]
        sel = st.multiselect("Options to compare (max 3)", staff, default=default_sel,
                             max_selections=3,
                             key=f"cdf_sel_{staff[0]}_{staff[-1]}_{ss.staff_step}")
        st.caption("Each curve shows the chance that the outcome is at most x. A curve that "
                   "is always further toward 'better' is the safer option.")
    with c2:
        fig = go.Figure()
        data_by = {"Overtime (h)": out["overtime"], "Labor cost ($)": out["cost"],
                   "Score": U_sims * 100}[metric]
        for k, n in enumerate(sorted(sel, key=lambda n: (n != staff[best_i], n))):
            i = staff.index(n)
            x = np.sort(data_by[i])
            p = np.arange(1, len(x) + 1) / len(x)
            step_ = max(1, len(x) // 400)
            fig.add_scatter(x=x[::step_], y=p[::step_], mode="lines",
                            line=dict(color=SLOTS[k], width=2, shape="hv"),
                            name=f"{n} people" + (" (recommended)" if i == best_i else ""),
                            hovertemplate=f"{n} people<br>%{{x:,.2f}} or less: %{{y:.0%}}"
                                          "<extra></extra>")
        style(fig, metric, "Cumulative probability", y_fmt=".0%", height=340, legend=True)
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

with t_what:
    st.markdown("Does the recommendation hold if your priorities or today's numbers change? "
                "(Your risk answers stay the same.)")
    grid = np.linspace(0, 1, 101)
    cols = st.columns(3)
    for k, (col, attr) in enumerate(zip(cols, ATTRS)):
        idx = weight_sweep(eu_k, weights, k, grid)
        lo, hi = stable_interval(grid, idx, weights[k])
        fig = go.Figure()
        fig.add_scatter(x=grid, y=[staff[i] for i in idx], mode="lines",
                        line=dict(color=BLUE, width=2, shape="hv"),
                        hovertemplate="weight %{x:.0%} → %{y} people<extra></extra>")
        fig.add_vline(x=weights[k], line=dict(color=INK2, width=1),
                      annotation_text="you", annotation_font_color=INK2)
        style(fig, f"Weight on {LABELS[attr].lower()}", "Recommended", height=250, x_fmt=".0%")
        fig.update_yaxes(range=[staff[0] - 1, staff[-1] + 1], dtick=max(1, ss.staff_step))
        with col:
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"ws_{attr}")
            st.caption(f"Stays at **{int(rec.Inductors)}** while this weight is "
                       f"{lo:.0%}–{hi:.0%}.")

    @st.cache_data(show_spinner=False, max_entries=32)
    def sweep(sc_, staff_, n_sims, seed, ranges_items, risk_items, w, which, factors):
        ranges_, risk_ = dict(ranges_items), dict(risk_items)
        rows = []
        for f in factors:
            s2 = sc_.scaled(vol_factor=f) if which == "vol" else sc_.scaled(eff_factor=f)
            o = simulate(s2, staff_, n_sims, seed)
            e_k = expected_attr_utilities(utilities(o, ranges_, risk_))
            b = int(np.argmax(e_k @ np.asarray(w)))
            rows.append({"change": f - 1, "crew": staff_[b],
                         "p_on_time": o["on_time"][b].mean(), "cost": o["cost"][b].mean()})
        return pd.DataFrame(rows)

    args = (sc, tuple(staff), int(ss.n_sims), int(ss.seed), tuple(ranges.items()),
            tuple(risk.items()), tuple(weights))
    vol_df = sweep(*args, "vol", tuple(np.round(np.arange(0.70, 1.301, 0.05), 2)))
    eff_df = sweep(*args, "eff", tuple(np.round(np.arange(0.80, 1.201, 0.05), 2)))
    cols = st.columns(2)
    for col, df, name in [(cols[0], vol_df, "parcel volume"), (cols[1], eff_df, "inductor speed")]:
        fig = go.Figure()
        fig.add_scatter(x=df.change, y=df.crew, mode="lines+markers",
                        line=dict(color=BLUE, width=2, shape="hv"), marker=dict(size=8),
                        customdata=np.column_stack([df.p_on_time, df.cost]),
                        hovertemplate=("%{x:+.0%} " + name + "<br>recommend %{y} people"
                                       "<br>on time %{customdata[0]:.0%}"
                                       "<br>cost $%{customdata[1]:,.0f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=INK2, width=1), annotation_text="today",
                      annotation_font_color=INK2)
        style(fig, f"Change in {name}", "Recommended", height=270, x_fmt="+.0%")
        fig.update_yaxes(range=[staff[0] - 1, staff[-1] + 1], dtick=max(1, ss.staff_step))
        with col:
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"ps_{name}")
    st.caption("Volume/speed changes scale min, likely and max together. Utility ranges stay "
               "at today's values.")
