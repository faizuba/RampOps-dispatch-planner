import plotly.graph_objects as go
import streamlit as st

from core.kpis import by_concourse, delay_causes, export_tables, kpi_labels, pushback_labels, summarize, zip_tables
from core.timeutil import fmt_hhmm
from ui.state import baseline_scenario, config, crew_coverage, roster, run_sim, schedule_label, turns, what_if_scenario
from ui.style import series, tidy

cfg = config()

st.title("KPIs & export")
scenario = what_if_scenario()
has_scenario = scenario is not None
choice = st.segmented_control("Show", ["What-if scenario", "Baseline"],
                              default="What-if scenario" if has_scenario else "Baseline") or "Baseline"
sc = scenario if (choice == "What-if scenario" and has_scenario) else baseline_scenario()
if choice == "What-if scenario" and not has_scenario:
    st.info("No what-if scenario yet, so this is the baseline. Set one up on the What-if simulator page.")
sim = run_sim(sc)
k = summarize(sim)

lightning = f", lightning {fmt_hhmm(sc.lightning_start)} for {sc.lightning_duration} min" if sc.lightning else ""
st.caption(f"{schedule_label()} · {k['fuel_trucks']} fuel / {k['catering_trucks']} catering trucks · "
           f"crew {sc.crew_pct:.0f}% · {cfg.services['simulation']['delay_levels'][sc.delay_level]['label']} delays"
           f"{lightning}{f' · +{sc.extra_flights} flights' if sc.extra_flights else ''}")

st.subheader("Pushbacks")
m = st.columns(4)
pb = pushback_labels(cfg.services)  # names follow the thresholds in services.yaml
m[0].metric(pb["on_time"], f"{k['on_time_pct']:.1f}%", help=pb["on_time_help"])
m[1].metric(pb["within"], f"{k['within_15_pct']:.1f}%", help=pb["within_help"])
m[2].metric("Late pushbacks", f"{k['late_flights']} of {k['flights']}")
m[3].metric("Avg delay when late", f"{k['avg_delay_min']:.0f} min")

st.subheader("Trucks")
m = st.columns(4)
m[0].metric("Fuel truck drive time", f"{k['fuel_drive_h']:.1f} h")
m[1].metric("Fuel truck utilization", f"{k['fuel_util_pct']:.0f}%")
m[2].metric("Catering truck drive time", f"{k['catering_drive_h']:.1f} h")
m[3].metric("Catering truck utilization", f"{k['catering_util_pct']:.0f}%")

st.subheader("Ramp crew")
m = st.columns(4)
m[0].metric("Crew hours on shift", f"{k['crew_scheduled_h']:,.0f} h")
m[1].metric("Crew idle time", f"{k['crew_idle_h']:,.0f} h")
m[2].metric("Crew utilization", f"{k['crew_util_pct']:.0f}%")
m[3].metric("Overtime (no crew free)", f"{k['crew_overtime_h']:,.1f} h",
            help="Work done by called-in crews because no rostered crew was free within "
                 f"{cfg.services['ramp_crew']['overtime_callin_min']:.0f} minutes")

c1, c2 = st.columns(2)
bc = by_concourse(sim)
fig = go.Figure(go.Bar(x=bc["concourse"], y=bc["on_time_pct"], marker_color=series(0),
                       text=bc["on_time_pct"].round(0).astype(int).astype(str) + "%", textposition="outside",
                       customdata=bc[["flights"]],
                       hovertemplate="Concourse %{x}: %{y:.1f}% on time of %{customdata[0]} flights<extra></extra>"))
fig.update_yaxes(title="On time (%)", range=[0, 110])
fig.update_xaxes(title="Concourse")
c1.plotly_chart(tidy(fig, 320, legend=False, title="On-time pushback by concourse"), width="stretch")

dc = delay_causes(sim)
fig = go.Figure(go.Bar(y=dc["cause"], x=dc["flights"], orientation="h", marker_color=series(0),
                       customdata=(dc["delay_min"] / 60).round(1),
                       hovertemplate="%{y}: %{x} flights · %{customdata} h delay<extra></extra>"))
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(title="Late flights")
c2.plotly_chart(tidy(fig, 320, legend=False, title="Late flights by main cause"), width="stretch")

conc = st.selectbox("Crew over the day", ["All concourses"] + cfg.concourse_ids)
tl = sim.crew_timeline
tl = tl if conc == "All concourses" else tl[tl["concourse"] == conc]
agg = tl.groupby("bin_start")[["on_duty", "working"]].sum().reset_index()
x = [fmt_hhmm(b) for b in agg["bin_start"]]
fig = go.Figure()
fig.add_scatter(x=x, y=agg["on_duty"], name="On shift", line=dict(color=series(0), width=2, shape="hv"),
                hovertemplate="%{x} · %{y:.0f} on shift<extra></extra>")
fig.add_scatter(x=x, y=agg["working"], name="Working", line=dict(color=series(1), width=2, shape="hv"),
                hovertemplate="%{x} · %{y:.0f} working<extra></extra>")
fig.update_layout(hovermode="x unified")
fig.update_yaxes(title="Agents (30-min average)")
st.plotly_chart(tidy(fig, 320, title="Crew on shift vs. working (the gap is idle time)"), width="stretch")

# ---- Export -------------------------------------------------------------------
st.subheader("Export")
st.caption("Flat CSV tables with times in minutes after midnight plus an `_hhmm` text column. Load them into "
           "Power BI (Get data → Folder) or Excel; `turn_id`, `job_id` and `truck` join the tables.")
cov = crew_coverage(cfg.fingerprint, turns(), roster(), 30, "concourse")
tables = export_tables(sim, cov, labels=kpi_labels(cfg.services))
st.download_button("Download all tables (.zip)", zip_tables(tables), "rampops_export.zip", "application/zip",
                   type="primary")
cols = st.columns(3)
for i, (name, df) in enumerate(tables.items()):
    cols[i % 3].download_button(f"{name}.csv · {len(df):,} rows", df.to_csv(index=False), f"{name}.csv",
                                "text/csv", key=f"dl_{name}", width="stretch")
