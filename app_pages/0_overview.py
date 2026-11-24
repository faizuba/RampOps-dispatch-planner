import streamlit as st

from core.timeutil import fmt_hhmm
from ui.state import config, schedule_label, turns

cfg = config()
df = turns()

st.title("RampOps")
st.markdown(
    f"Ground crew and truck dispatch planner for **{cfg.airport['name']} ({cfg.code})**. "
    "Pick a day of flights in the sidebar; RampOps staffs the ramp, routes the fuel and "
    "catering trucks, and shows what happens when the day goes sideways."
)

wide = int((df["category"] == "widebody").sum())
hourly = df.groupby(df["sta"] // 60).size()
peak_hour = int(hourly.idxmax()) if len(hourly) else 0
c = st.columns(4)
c[0].metric("Turns", f"{len(df)}", help="Aircraft that arrive and depart from the same gate")
c[1].metric("Movements", f"{2 * len(df)}", help="Arrivals + departures")
c[2].metric("Widebodies", f"{wide}")
c[3].metric("Peak arrivals", f"{int(hourly.max()) if len(hourly) else 0}/h",
            help=f"Busiest hour starts {fmt_hhmm(peak_hour * 60)}")
st.caption(f"Using: {schedule_label()} · {len(cfg.gates)} gates in {len(cfg.concourses)} concourses")

st.subheader("What's inside")
cols = st.columns(3)
items = [
    (":material/flight: Flight board", "app_pages/1_flight_board.py",
     "The day's arrivals and departures by gate and aircraft type, plus gate occupancy."),
    (":material/groups: Crew staffing", "app_pages/2_crew_staffing.py",
     "Crew needed vs. scheduled by concourse and half hour. Short-staffed hours are flagged, and "
     "an optimizer can suggest a leaner roster."),
    (":material/local_shipping: Fuel & catering dispatch", "app_pages/3_dispatch.py",
     "Google OR-Tools assigns trucks to flights and sequences their routes, including trips back "
     "to the fuel farm or flight kitchen to reload."),
    (":material/map: Airfield map", "app_pages/4_airfield_map.py",
     "Gates, service roads, depots and each truck's route on a map of O'Hare."),
    (":material/tune: What-if simulator", "app_pages/5_what_if.py",
     "Change trucks, crew and traffic, add a lightning ramp closure, and see how on-time "
     "pushbacks respond."),
    (":material/monitoring: KPIs & export", "app_pages/6_kpis.py",
     "On-time pushback, truck drive time and utilization, crew idle time. Download CSVs for "
     "Power BI or Excel."),
]
for i, (title, page, text) in enumerate(items):
    with cols[i % 3].container(border=True):
        st.page_link(page, label=title)
        st.caption(text)

with st.expander("How the model works"):
    st.markdown(
        """
- **Turns.** Each row is an aircraft arriving (STA) and departing (STD) from one gate. A generated day
  follows O'Hare's hub banks; widebodies arrive late morning and sit for a few hours.
- **Ramp crew.** Each turn needs a crew (size by aircraft type) to meet the aircraft and unload bags,
  then again to load bags and push back.
- **Trucks.** Fuel trucks (10,000 gal) and catering trucks (18 load units) start at the fuel farm and
  flight kitchen, serve jobs inside each flight's time window, and go back to reload when they run low.
  Widebodies take fuel from the hydrant system instead of a truck.
- **Optimizer.** The dispatch page plans the day with OR-Tools as a vehicle routing problem with time
  windows and capacity, solved in rolling two-hour blocks that start from a first-come-first-served
  plan and improve on it. That greedy dispatcher is also the baseline it's compared against.
- **Simulator.** Adds inbound delays, then pushes every flight through gates, crew and trucks in
  block-in order. A late pushback holds the gate for the next arrival, so delays spread.
        """
    )
    st.caption(cfg.airport.get("note", ""))
