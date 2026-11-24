import plotly.graph_objects as go
import streamlit as st

from core.kpis import compare, delay_causes, hourly_otp, summarize
from core.simulation import CAUSES, Scenario
from core.timeutil import fmt_hhmm, parse_hhmm
from ui.state import baseline_scenario, config, fleet_size, run_sim
from ui.style import pal, series, tidy

cfg = config()
sim_cfg = cfg.services["simulation"]
levels = sim_cfg["delay_levels"]

st.title("What-if simulator")
st.caption("Change resources and conditions, then compare against the baseline day (sidebar fleet, rostered "
           "crew, typical inbound delays). The simulator dispatches trucks first come, first served, as "
           "a dispatcher would on the radio, and lets late pushbacks hold the gate for the next arrival.")

with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    fuel = c1.slider("Fuel trucks", 1, 30, fleet_size("fueling"), key="wi_fuel")
    cat = c1.slider("Catering trucks", 1, 30, fleet_size("catering"), key="wi_cat")
    crew = c2.slider("Crew turnout (% of roster)", 40, 150, 100, step=5, key="wi_crew",
                     help="Below 100% simulates call-outs; above 100% adds staff to every shift.")
    extra = c2.slider("Extra flights", 0, 150, 0, step=5, key="wi_extra",
                      help="Adds turns into free gate time, timed like the rest of the day.")
    level = c3.selectbox("Inbound delays", list(levels), index=list(levels).index(sim_cfg["default_delay_level"]),
                         format_func=lambda k: levels[k]["label"], key="wi_level")
    seed = c3.number_input("Delay random seed", 1, 9999, int(st.session_state.get("seed", 7)), key="wi_seed",
                           help="Same seed = same inbound delays, so differences come only from your changes.")
    l1, l2, l3 = st.columns([1.2, 1.5, 1.5])
    lightning = l1.toggle("Lightning ramp closure", key="wi_lightning",
                          help="Ramp is cleared: no fueling, catering, bag work, block-in or pushback.")
    default_start = parse_hhmm(sim_cfg["lightning"]["default_start"])
    l_start = l2.select_slider("Closure starts", options=list(range(6 * 60, 23 * 60, 15)), value=default_start,
                               format_func=fmt_hhmm, disabled=not lightning, key="wi_lstart")
    l_dur = l3.slider("Closure length (min)", 15, 180, int(sim_cfg["lightning"]["default_duration_min"]), step=15,
                      disabled=not lightning, key="wi_ldur")

base_sc = baseline_scenario()
base_sc.seed = int(seed)
scen = Scenario(fuel_trucks=fuel, catering_trucks=cat, crew_pct=float(crew), extra_flights=extra,
                delay_level=level, lightning=lightning, lightning_start=int(l_start),
                lightning_duration=int(l_dur), seed=int(seed))
st.session_state["scenario"] = scen

base = run_sim(base_sc)
res = run_sim(scen)
kb, ks = summarize(base), summarize(res)

m = st.columns(5)
m[0].metric("On-time pushback (D0)", f"{ks['on_time_pct']:.1f}%", f"{ks['on_time_pct'] - kb['on_time_pct']:+.1f} pts")
m[1].metric("Within 15 min", f"{ks['within_15_pct']:.1f}%", f"{ks['within_15_pct'] - kb['within_15_pct']:+.1f} pts")
m[2].metric("Late pushbacks", ks["late_flights"], f"{ks['late_flights'] - kb['late_flights']:+d}",
            delta_color="inverse")
m[3].metric("Total delay", f"{ks['total_delay_min'] / 60:,.1f} h",
            f"{(ks['total_delay_min'] - kb['total_delay_min']) / 60:+,.1f} h", delta_color="inverse")
m[4].metric("Crew idle", f"{ks['crew_idle_h']:,.0f} h", f"{ks['crew_idle_h'] - kb['crew_idle_h']:+,.0f} h",
            delta_color="inverse")
if extra:
    st.caption(f"Scenario has {ks['flights']} turns ({ks['flights'] - kb['flights']} extra).")

# ---- On-time by hour -------------------------------------------------------
hb, hs = hourly_otp(base), hourly_otp(res)
fig = go.Figure()
if lightning:
    fig.add_vrect(x0=l_start / 60, x1=(l_start + l_dur) / 60, fillcolor=pal()["muted"], opacity=0.18,
                  line_width=0, layer="below", annotation_text="Lightning", annotation_position="top left")
fig.add_scatter(x=hb["hour"] + 0.5, y=hb["on_time_pct"], name="Baseline",
                line=dict(color=series(0), width=2), mode="lines+markers", marker=dict(size=8),
                customdata=[fmt_hhmm(h * 60) for h in hb["hour"]],
                hovertemplate="%{customdata} · baseline %{y:.0f}%<extra></extra>")
fig.add_scatter(x=hs["hour"] + 0.5, y=hs["on_time_pct"], name="Scenario",
                line=dict(color=series(1), width=2), mode="lines+markers", marker=dict(size=8),
                customdata=[fmt_hhmm(h * 60) for h in hs["hour"]],
                hovertemplate="%{customdata} · scenario %{y:.0f}%<extra></extra>")
ticks = list(range(int(min(hb["hour"].min(), hs["hour"].min())), int(max(hb["hour"].max(), hs["hour"].max())) + 2, 2))
fig.update_xaxes(tickvals=ticks, ticktext=[fmt_hhmm(h * 60) for h in ticks])
fig.update_yaxes(title="On-time pushbacks (%)", range=[0, 105])
fig.update_xaxes(title="Scheduled departure hour")
fig.update_layout(hovermode="x unified")
st.plotly_chart(tidy(fig, 340, title="On-time pushback by hour"), width="stretch")

# ---- Causes ---------------------------------------------------------------
c1, c2 = st.columns(2)
cb = delay_causes(base).set_index("cause")
cs = delay_causes(res).set_index("cause")
causes = [c for c in CAUSES if c in cb.index or c in cs.index]
bars = go.Figure()
bars.add_bar(y=causes, x=[cb["delay_min"].get(c, 0) / 60 for c in causes], orientation="h", name="Baseline",
             marker_color=series(0), hovertemplate="%{y} · baseline %{x:.1f} h<extra></extra>")
bars.add_bar(y=causes, x=[cs["delay_min"].get(c, 0) / 60 for c in causes], orientation="h", name="Scenario",
             marker_color=series(1), hovertemplate="%{y} · scenario %{x:.1f} h<extra></extra>")
bars.update_layout(barmode="group", bargroupgap=0.1)
bars.update_yaxes(autorange="reversed")
bars.update_xaxes(title="Departure delay (hours)")
c1.plotly_chart(tidy(bars, 340, title="Where the delay comes from"), width="stretch")

cmp = compare(kb, ks)
cmp = cmp[~cmp["kpi"].isin(["Fuel trucks", "Catering trucks"])]
c2.markdown("**Baseline vs. scenario**")
c2.dataframe(cmp, hide_index=True, width="stretch", height=310, column_config={
    "kpi": "KPI",
    "baseline": st.column_config.NumberColumn("Baseline", format="%.1f"),
    "scenario": st.column_config.NumberColumn("Scenario", format="%.1f"),
    "change": st.column_config.NumberColumn("Change", format="%+.1f"),
})

with st.expander("Most delayed flights in the scenario"):
    worst = res.flights.sort_values("dep_delay", ascending=False).head(25)
    worst = worst.assign(STD=worst["std"].map(fmt_hhmm), Pushback=worst["pushback"].map(fmt_hhmm),
                         **{"Delay (min)": worst["dep_delay"].round(0), "Inbound delay": worst["arr_delay"]})
    st.dataframe(worst[["dep_flight", "aircraft_type", "gate", "STD", "Pushback", "Delay (min)", "Inbound delay",
                        "cause"]].rename(columns={"dep_flight": "Flight", "aircraft_type": "Aircraft",
                                                  "gate": "Gate", "cause": "Main cause"}),
                 hide_index=True, width="stretch")
st.caption("The KPIs & export page shows this scenario in full and lets you download it.")
