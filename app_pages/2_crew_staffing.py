import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.config import shift_problem
from core.staffing import coverage_gaps, roster_hours, short_staffed, suggest_roster
from core.timeutil import fmt_hhmm
from ui.state import (
    config,
    crew_coverage,
    replace_roster,
    roster_base,
    roster_editor_key,
    set_roster,
    set_roster_draft,
    turns,
)
from ui.style import diverging_scale, sequential_scale, series, tidy

cfg = config()
df = turns()

st.title("Crew staffing")
st.caption("Ramp agents needed (peak in each time slot) vs. agents on shift, by concourse. "
           "Crew size per turn comes from `config/aircraft.csv`; shifts from `config/crew_roster.csv`.")

charts = st.container()

# ---- Roster editor (rendered below the charts, read first) ---------------
st.subheader("Roster")
left, right = st.columns([3, 2])
with left:
    st.caption("Edit headcounts or shift times; charts update as you type. Times are HH:MM, use 24:30 "
               "for half past midnight.")
    edited = st.data_editor(
        roster_base(), key=roster_editor_key(),
        num_rows="dynamic", hide_index=True, width="stretch", height=360,
        column_config={
            "concourse": st.column_config.SelectboxColumn("Concourse", options=cfg.concourse_ids, required=True),
            "shift": st.column_config.TextColumn("Shift"),
            "start": st.column_config.TextColumn("Start", required=True),
            "end": st.column_config.TextColumn("End", required=True),
            "headcount": st.column_config.NumberColumn("Headcount", min_value=0, max_value=200, step=1,
                                                       required=True),
        },
    )
set_roster_draft(edited)
problems, keep = [], []
clean = edited.dropna(subset=["concourse", "start", "end", "headcount"]).copy()
for r in clean.itertuples():
    # The same check as crew_roster.csv: readable times, and no shift of 0 or 16+ hours
    # (an end at or before the start means the next day, so 04:30-04:30 would be 24 hours).
    problem = shift_problem(r.start, r.end)
    if problem:
        name = r.shift if isinstance(r.shift, str) and r.shift.strip() else f"on concourse {r.concourse}"
        problems.append(f"{name}: {problem}")
    keep.append(problem is None)
clean = clean[keep]
if problems:
    left.error("Ignored these rows: " + "; ".join(problems))
clean["headcount"] = clean["headcount"].astype(int)
set_roster(clean)

with right:
    st.metric("Crew hours scheduled", f"{roster_hours(clean):,.0f} h")
    st.markdown("**Suggest a roster**")
    st.caption("Finds the fewest agents per concourse whose shifts cover peak demand in every 15-minute "
               "slot they can reach. Shifts start between 04:00 and 16:30 (integer program, OR-Tools "
               "CP-SAT).")
    c1, c2 = st.columns(2)
    shift_h = c1.number_input("Shift length (h)", 6.0, 12.0, 8.5, 0.5)
    step = c2.selectbox("Start times every", [15, 30, 60], index=1, format_func=lambda m: f"{m} min")
    b1, b2 = st.columns(2)
    if b1.button("Suggest roster", type="primary", width="stretch"):
        with st.spinner("Solving shift coverage…"):
            sug = suggest_roster(df, cfg, shift_len_min=int(shift_h * 60), step_min=int(step))
        st.session_state["roster_suggestion_hours"] = (roster_hours(clean), roster_hours(sug))
        replace_roster(sug)
        st.rerun()
    if b2.button("Reset to config file", width="stretch"):
        replace_roster(cfg.roster.copy())
        st.session_state.pop("roster_suggestion_hours", None)
        st.rerun()
    if "roster_suggestion_hours" in st.session_state:
        before, after = st.session_state["roster_suggestion_hours"]
        st.info(f"Loaded suggestion: {after:,.0f} crew hours (was {before:,.0f}).")
        # Check the roster as it is now: it may have been edited, or the flights changed.
        gaps = coverage_gaps(df, clean, cfg)
        if gaps.empty:
            st.success("This roster covers all scheduled demand. Try it in the what-if simulator to see how "
                       "it handles delays.")
        else:
            lines = []
            for conc, g in gaps.groupby("concourse", sort=False):
                times = ", ".join(f"{fmt_hhmm(a)}–{fmt_hhmm(b)}" for a, b in zip(g["start"], g["end"], strict=True))
                lines.append(f"- **{conc}**: {times} (up to {g['short_by'].max()} short)")
            st.warning("This roster doesn't cover all scheduled demand. Longer shifts or extra late shifts "
                       "may help.\n\n" + "\n".join(lines))
    st.download_button("Download roster (CSV)", clean.to_csv(index=False), "crew_roster.csv", "text/csv",
                       help="Save as config/crew_roster.csv to make it the default.")

# ---- Charts ---------------------------------------------------------------
with charts:
    c1, c2, _ = st.columns([2, 2, 3])
    by = c1.segmented_control("View", ["Concourse", "Gate"], default="Concourse") or "Concourse"
    bin_min = c2.segmented_control("Time slot", [30, 60], default=30, format_func=lambda m: f"{m} min") or 30
    cov = crew_coverage(cfg.fingerprint, df, clean, int(bin_min), by.lower())

    if by == "Concourse":
        short = short_staffed(cov)
        m = st.columns(4)
        m[0].metric("Peak crew needed", int(cov.groupby("bin_start")["demand"].sum().max()),
                    help="All concourses together, busiest slot")
        m[1].metric("Short-staffed slots", len(short),
                    help=f"Concourse × {bin_min}-minute slots where crew on shift < crew needed")
        m[2].metric("Biggest shortfall", f"{int(short['short_by'].max()) if len(short) else 0} agents")
        m[3].metric("Concourses affected", short["group"].nunique() if len(short) else 0)

        piv_gap = (cov.pivot(index="group", columns="bin_start", values="gap")
                   .reindex(cfg.concourse_ids).dropna(how="all"))
        piv_d = cov.pivot(index="group", columns="bin_start", values="demand").reindex(piv_gap.index)
        piv_s = cov.pivot(index="group", columns="bin_start", values="scheduled").reindex(piv_gap.index)
        xlab = [fmt_hhmm(b) for b in piv_gap.columns]
        # Scale to the worst shortfall so red cells stand out; big surpluses just saturate blue.
        lim = max(4.0, float(-np.nanmin(piv_gap.values)))
        text = np.where(piv_gap.values < 0, piv_gap.values.astype(int).astype(str), "")
        heat = go.Figure(go.Heatmap(
            z=np.clip(piv_gap.values, -lim, lim), x=xlab, y=piv_gap.index, zmin=-lim, zmax=lim, zmid=0,
            colorscale=diverging_scale(lim), xgap=2, ygap=2,
            text=text, texttemplate="%{text}", textfont=dict(size=10),
            customdata=np.dstack([piv_d.values, piv_s.values, piv_gap.values]),
            hovertemplate="Concourse %{y} · %{x}<br>Needed %{customdata[0]}<br>On shift %{customdata[1]}"
                          "<br>Gap %{customdata[2]}<extra></extra>",
            colorbar=dict(title=dict(text="On shift −<br>needed"), thickness=10),
        ))
        heat.update_yaxes(autorange="reversed", title="Concourse")
        st.plotly_chart(tidy(heat, 360, legend=False,
                             title="Staffing gap (red = short-staffed; numbers show the shortfall)"),
                        width="stretch")

        conc = st.selectbox("Concourse detail", piv_gap.index.tolist())
        sub = cov[cov["group"] == conc]
        x = [fmt_hhmm(b) for b in sub["bin_start"]]
        line = go.Figure()
        line.add_scatter(x=x, y=sub["demand"], name="Crew needed", line=dict(color=series(0), width=2, shape="hv"),
                         hovertemplate="%{x} · needed %{y}<extra></extra>")
        line.add_scatter(x=x, y=sub["scheduled"], name="On shift", line=dict(color=series(1), width=2, shape="hv"),
                         hovertemplate="%{x} · on shift %{y}<extra></extra>")
        line.update_layout(yaxis_title="Agents", hovermode="x unified")
        st.plotly_chart(tidy(line, 300, title=f"Concourse {conc}: needed vs. on shift"), width="stretch")

        if len(short):
            with st.expander(f"All {len(short)} short-staffed slots"):
                st.dataframe(short[["group", "time", "demand", "scheduled", "short_by"]]
                             .rename(columns={"group": "Concourse", "time": "Slot", "demand": "Needed",
                                              "scheduled": "On shift", "short_by": "Short by"}),
                             hide_index=True, width="stretch")
    else:
        conc_filter = st.multiselect("Concourse", cfg.concourse_ids, default=[cfg.concourse_ids[0]])
        gates = cfg.gates[cfg.gates["concourse"].isin(conc_filter or cfg.concourse_ids)]["gate"].tolist()
        piv = cov.pivot(index="group", columns="bin_start", values="demand").reindex(
            [g for g in gates if g in set(cov["group"])])
        heat = go.Figure(go.Heatmap(
            z=piv.values, x=[fmt_hhmm(b) for b in piv.columns], y=piv.index,
            colorscale=sequential_scale(), xgap=2, ygap=2, zmin=0,
            hovertemplate="Gate %{y} · %{x}<br>Crew needed %{z}<extra></extra>",
            colorbar=dict(title=dict(text="Crew<br>needed"), thickness=10),
        ))
        heat.update_yaxes(autorange="reversed", title="Gate")
        st.plotly_chart(tidy(heat, max(300, 18 * len(piv) + 80), legend=False,
                             title="Crew needed by gate (crew is rostered per concourse, "
                                   "so gaps show in Concourse view)"),
                        width="stretch")
    st.divider()

