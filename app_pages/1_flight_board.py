import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.schedule import flight_board, movements_per_hour
from core.timeutil import fmt_hhmm, to_timestamps
from ui.state import config, ops_date, schedule_label, turns
from ui.style import CATEGORY_ORDER, category_colors, pal, series, tidy

cfg = config()
df = turns()
day = ops_date()

st.title("Flight board")
st.caption(f"{cfg.code} · {day:%a %d %b %Y} · {schedule_label()}")

f0, f1, f2, f3 = st.columns(4)
query = f0.text_input("Find", key="fb_search", placeholder="Flight, airport or gate",
                      help="Matches part of a flight number, origin, destination or gate, e.g. UA12 or B7.")
concs = f1.multiselect("Concourse", cfg.concourse_ids, placeholder="All concourses")
airlines = f2.multiselect("Airline", sorted(df["airline"].unique()), placeholder="All airlines",
                          format_func=lambda a: f"{a} · {cfg.airline_name(a)}")
cats = f3.multiselect("Aircraft size", CATEGORY_ORDER, placeholder="All sizes")
view = df
if query.strip():
    text = query.strip().upper()
    fields = view[["arr_flight", "dep_flight", "origin", "destination", "gate"]].astype(str)
    view = view[fields.apply(lambda col: col.str.upper().str.contains(text, regex=False)).any(axis=1)]
if concs:
    view = view[view["concourse"].isin(concs)]
if airlines:
    view = view[view["airline"].isin(airlines)]
if cats:
    view = view[view["category"].isin(cats)]

if view.empty:
    st.info("No flights match these filters.")
    st.stop()

m = st.columns(4)
m[0].metric("Arrivals", len(view))
m[1].metric("Departures", len(view))
m[2].metric("Gates used", view["gate"].nunique())
m[3].metric("Median ground time", f"{int((view['std'] - view['sta']).median())} min")

# ---- Movements per hour -------------------------------------------------
hourly = movements_per_hour(view)
labels = [fmt_hhmm(h * 60) for h in hourly["hour"]]
fig = go.Figure()
fig.add_bar(x=labels, y=hourly["arrivals"], name="Arrivals", marker_color=series(0),
            hovertemplate="%{x} · %{y} arrivals<extra></extra>")
fig.add_bar(x=labels, y=hourly["departures"], name="Departures", marker_color=series(1),
            hovertemplate="%{x} · %{y} departures<extra></extra>")
fig.update_layout(barmode="group", bargroupgap=0.08, yaxis_title="Flights", xaxis_title="Hour starting")
st.plotly_chart(tidy(fig, 320, title="Movements per hour"), width="stretch")

# ---- Gate occupancy -----------------------------------------------------
st.subheader("Gate occupancy")
g = view.copy()
g["Block-in"] = to_timestamps(g["sta"], day)
g["Pushback"] = to_timestamps(g["std"], day)
g["STA"] = g["sta"].map(fmt_hhmm)
g["STD"] = g["std"].map(fmt_hhmm)
gate_order = [x for x in cfg.gates["gate"] if x in set(g["gate"])]
tl = px.timeline(
    g, x_start="Block-in", x_end="Pushback", y="gate", color="category",
    color_discrete_map=category_colors(), category_orders={"gate": gate_order, "category": CATEGORY_ORDER},
    hover_data={"arr_flight": True, "dep_flight": True, "aircraft_type": True, "STA": True, "STD": True,
                "origin": True, "destination": True, "Block-in": False, "Pushback": False, "category": False},
    labels={"gate": "Gate", "category": "Aircraft"},
)
tl.update_traces(marker_line_width=1, marker_line_color=pal()["surface"])
tl.update_yaxes(autorange="reversed", title=None)
tl.update_xaxes(tickformat="%H:%M", title=None)
st.plotly_chart(tidy(tl, max(320, 16 * len(gate_order) + 80)), width="stretch")

# ---- Table --------------------------------------------------------------
st.subheader("Arrivals and departures")
board = flight_board(view)
board["time"] = board["time"].map(fmt_hhmm)
board["airline"] = board["airline"].map(lambda a: f"{a} · {cfg.airline_name(a)}")
st.dataframe(
    board.drop(columns=["turn_id"]),
    hide_index=True, width="stretch", height=420,
    column_config={
        "time": st.column_config.TextColumn("Time"),
        "kind": st.column_config.TextColumn("Type"),
        "flight": st.column_config.TextColumn("Flight"),
        "airline": st.column_config.TextColumn("Airline"),
        "station": st.column_config.TextColumn("From / to"),
        "aircraft_type": st.column_config.TextColumn("Aircraft"),
        "category": st.column_config.TextColumn("Size"),
        "concourse": st.column_config.TextColumn("Concourse"),
        "gate": st.column_config.TextColumn("Gate"),
    },
)
st.download_button("Download flights (CSV)", view.to_csv(index=False), "rampops_turns.csv", "text/csv")
