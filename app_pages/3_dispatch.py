import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.timeutil import fmt_hhmm, to_timestamps
from ui.state import config, fleet_size, ops_date, plan
from ui.style import STATUS, pal, series, tidy

cfg = config()
day = ops_date()

st.title("Fuel & catering dispatch")
st.caption("Assigns trucks to flights and orders each truck's stops. Trucks start at the fuel farm or flight "
           "kitchen and go back to reload when they run low. Widebodies fuel from the hydrant system.")

c1, c2, c3 = st.columns([2, 2, 3])
svc_label = c1.segmented_control("Service", ["Fueling", "Catering"], default="Fueling") or "Fueling"
service = svc_label.lower()
n_trucks = fleet_size(service)
c2.metric(f"{cfg.services[service]['vehicle_name']}s", n_trucks, help="Change fleet size in the sidebar")
time_limit = c3.slider("OR-Tools search time (s)", 2, 30, int(cfg.services["optimizer"]["time_limit_s"]),
                       help="Longer searches usually find shorter routes. Results are cached.")

opt = plan(service, n_trucks, "ortools", time_limit)
base = plan(service, n_trucks, "greedy")
s, b = opt.summary, base.summary

if s["jobs"] == 0:
    st.info("No jobs for this service in the current schedule.")
    st.stop()

saved = b["drive_min"] - s["drive_min"]
m = st.columns(5)
m[0].metric("Jobs", s["jobs"])
m[1].metric("On time", f"{s['on_time_pct']:.1f}%", f"{s['on_time_pct'] - b['on_time_pct']:+.1f} pts vs greedy")
m[2].metric("Late jobs", s["late"], f"{s['late'] - b['late']:+d} vs greedy", delta_color="inverse")
m[3].metric("Drive time", f"{s['drive_min'] / 60:.1f} h",
            f"{-saved / 60:+.1f} h ({-saved / b['drive_min'] * 100:+.0f}%) vs greedy" if b["drive_min"] else None,
            delta_color="inverse")
m[4].metric("Reload trips", s["reloads"])
if opt.status != "ok" or s.get("greedy_fallback_jobs"):
    st.warning(f"{s.get('greedy_fallback_jobs', 0)} jobs didn't fit the optimized blocks and were added "
               "first come, first served. Try more trucks or a longer search.")

with st.expander("OR-Tools plan vs. first-come-first-served baseline", expanded=False):
    rows = [("On-time jobs", s["on_time"], b["on_time"]), ("Late jobs", s["late"], b["late"]),
            ("Minutes late (total)", round(s["total_late_min"]), round(b["total_late_min"])),
            ("Drive time (h)", round(s["drive_min"] / 60, 1), round(b["drive_min"] / 60, 1)),
            ("Reload trips", s["reloads"], b["reloads"]),
            ("Avg truck utilization", f"{s['utilization']:.0%}", f"{b['utilization']:.0%}")]
    cmp_df = pd.DataFrame(rows, columns=["", "OR-Tools", "Greedy"]).astype(str)
    st.dataframe(cmp_df, hide_index=True, width="stretch")
    st.caption("Greedy gives each job, in order of release time, to the truck that can finish it on time "
               "with the least driving. OR-Tools solves a vehicle routing problem with time windows and "
               "capacity in rolling two-hour blocks. Each block starts from the greedy plan and Guided Local "
               "Search improves it, minimizing drive time plus a penalty per minute late.")

# ---- Truck Gantt ----------------------------------------------------------
st.subheader("Truck schedules")
stops = opt.stops.copy()
due = opt.jobs.set_index("job_id")["due_end"]
segs = []
for r in stops.itertuples():
    if r.drive_min > 0.05:
        segs.append({"truck": r.truck, "start": r.depart, "end": r.arrive, "activity": "Driving",
                     "detail": f"To {r.location}", "late": 0.0})
    if r.kind == "job":
        late = float(r.late_min)
        segs.append({"truck": r.truck, "start": r.start, "end": r.end,
                     "activity": "Servicing (late)" if late > 0.5 else "Servicing",
                     "detail": f"{r.flight} at {r.location} · due {fmt_hhmm(due.get(r.job_id))}", "late": late})
    elif r.kind == "reload":
        segs.append({"truck": r.truck, "start": r.start, "end": r.end, "activity": "Reloading",
                     "detail": f"At {cfg.airport['road_nodes'][r.location]['name']}", "late": 0.0})
seg = pd.DataFrame(segs)
seg["Start"] = to_timestamps(seg["start"], day)
seg["End"] = to_timestamps(seg["end"], day)
seg["From"] = seg["start"].map(fmt_hhmm)
seg["To"] = seg["end"].map(fmt_hhmm)
seg["Minutes late"] = seg["late"].round(0)
colors = {"Driving": pal()["muted"], "Servicing": series(0), "Reloading": series(2),
          "Servicing (late)": STATUS["critical"]}
order = ["Servicing", "Servicing (late)", "Reloading", "Driving"]
gantt = px.timeline(seg, x_start="Start", x_end="End", y="truck", color="activity",
                    color_discrete_map=colors, category_orders={"activity": order},
                    hover_data={"detail": True, "From": True, "To": True, "Minutes late": True,
                                "Start": False, "End": False, "activity": False, "truck": False},
                    labels={"truck": "Truck", "activity": "Activity", "detail": "Stop"})
gantt.update_traces(marker_line_width=1, marker_line_color=pal()["surface"])
gantt.update_yaxes(autorange="reversed", title=None)
gantt.update_xaxes(tickformat="%H:%M", title=None)
st.plotly_chart(tidy(gantt, max(300, 30 * n_trucks + 90)), width="stretch")

# ---- Utilization ------------------------------------------------------------
c1, c2 = st.columns(2)
tr = opt.trucks.copy()
util = go.Figure()
util.add_bar(y=tr["truck"], x=tr["utilization"] * 100, orientation="h", marker_color=series(0),
             customdata=tr[["jobs", "drive_min"]].round(0),
             hovertemplate="%{y}: %{x:.0f}% busy · %{customdata[0]} jobs · %{customdata[1]} min driving<extra></extra>")
util.update_yaxes(autorange="reversed")
util.update_xaxes(title="% of shift busy (driving, servicing, reloading)", range=[0, 100])
c1.plotly_chart(tidy(util, max(280, 24 * n_trucks + 80), legend=False, title="Truck utilization"),
                width="stretch")

jobs = opt.jobs.copy()
jobs["hour"] = (jobs["earliest"] // 60).astype(int)
per_hour = jobs.groupby("hour").agg(jobs=("job_id", "count"), late=("late_min", lambda x: int((x > 0.5).sum())))
per_hour = per_hour.reindex(range(int(jobs["hour"].min()), int(jobs["hour"].max()) + 1), fill_value=0)
ph = go.Figure()
ph.add_bar(x=[fmt_hhmm(h * 60) for h in per_hour.index], y=per_hour["jobs"] - per_hour["late"], name="On time",
           marker_color=series(0), hovertemplate="%{x} · %{y} on time<extra></extra>")
ph.add_bar(x=[fmt_hhmm(h * 60) for h in per_hour.index], y=per_hour["late"], name="Late",
           marker_color=STATUS["critical"], hovertemplate="%{x} · %{y} late<extra></extra>")
ph.update_layout(barmode="stack", yaxis_title="Jobs", xaxis_title="Hour released")
c2.plotly_chart(tidy(ph, max(280, 24 * n_trucks + 80), title="Jobs per hour"), width="stretch")

# ---- Job list -----------------------------------------------------------------
st.subheader("Job list")
show = jobs[["flight", "aircraft_type", "gate", "truck", "demand", "earliest", "start", "end", "due_end",
             "late_min"]].sort_values("start").copy()
for col in ["earliest", "start", "end", "due_end"]:
    show[col] = show[col].map(fmt_hhmm)
show["late_min"] = show["late_min"].round(0)
unit = cfg.services[service].get("capacity_unit", "")
st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
    "flight": "Flight", "aircraft_type": "Aircraft", "gate": "Gate", "truck": "Truck",
    "demand": st.column_config.NumberColumn(f"Load ({unit})", format="%d"),
    "earliest": "Can start", "start": "Start", "end": "Finish", "due_end": "Due",
    "late_min": st.column_config.NumberColumn("Min late", format="%d"),
})
st.download_button("Download truck stops (CSV)", opt.stops.to_csv(index=False),
                   f"rampops_{service}_stops.csv", "text/csv")
