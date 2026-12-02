import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.timeutil import fmt_hhmm
from ui.state import config, fleet_size, plan
from ui.style import is_dark, pal, series

cfg = config()
af = cfg.airfield
p = pal()

st.title("Airfield map")
st.caption(cfg.airport.get("note", ""))

c1, c2, c3 = st.columns([1.3, 2.5, 3])
svc_label = c1.segmented_control("Service", ["Fueling", "Catering"], default="Fueling") or "Fueling"
service = svc_label.lower()
res = plan(service, fleet_size(service), "ortools")
truck_names = res.trucks["truck"].tolist() if len(res.trucks) else []
busiest = res.trucks.sort_values("jobs", ascending=False)["truck"].tolist()[:1] if len(res.trucks) else []
picked = c2.multiselect("Trucks (up to 3)", truck_names, default=busiest, max_selections=3)
t0, t1 = cfg.chart_range()
window = c3.select_slider("Time window", options=list(range(t0, t1 + 1, 15)), value=(8 * 60, 11 * 60),
                          format_func=fmt_hhmm, help="Show route legs that start in this window")

fig = go.Figure()

# Service roads
lat, lon = [], []
for a, b in cfg.airport["road_edges"]:
    for n in (a, b):
        lat.append(af.nodes[n]["lat"])
        lon.append(af.nodes[n]["lon"])
    lat.append(None)
    lon.append(None)
fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", line=dict(width=3, color=p["road"]),
                            name="Service roads", hoverinfo="skip", opacity=0.6))

# Gates
g = cfg.gates
fig.add_trace(go.Scattermap(
    lat=g["lat"], lon=g["lon"], mode="markers", name="Gates",
    marker=dict(size=8, color=p["gate_dot"]),
    customdata=g[["gate", "concourse", "terminal"]].assign(
        size=g["widebody"].map({True: "widebody", False: "narrowbody"})),
    hovertemplate="Gate %{customdata[0]} · Concourse %{customdata[1]} (%{customdata[2]})"
                  "<br>%{customdata[3]}<extra></extra>",
))
# Concourse labels at the far end of each pier
lab = pd.DataFrame([{"id": c["id"], "lat": c["end"][0], "lon": c["end"][1], "t": c["terminal"]}
                    for c in cfg.concourses])
fig.add_trace(go.Scattermap(lat=lab["lat"], lon=lab["lon"], mode="text", text=lab["id"],
                            textfont=dict(size=16, color=p["ink"]), name="Concourses", hoverinfo="skip",
                            showlegend=False))

# Depots
for key in ("fueling", "catering"):
    node = cfg.services[key]["depot"]
    n = af.nodes[node]
    fig.add_trace(go.Scattermap(lat=[n["lat"]], lon=[n["lon"]], mode="markers+text", text=[n["name"]],
                                textposition="bottom center", textfont=dict(size=12, color=p["ink"]),
                                marker=dict(size=16, color=p["ink2"]), name=n["name"],
                                hovertemplate=f"{n['name']}<extra></extra>", showlegend=False))

# Truck routes
legs_out = []
for i, truck in enumerate(picked):
    st_ = res.stops[res.stops["truck"] == truck].sort_values("seq")
    prev = cfg.services[service]["depot"]
    rlat, rlon, slat, slon, stext = [], [], [], [], []
    for r in st_.itertuples():
        if window[0] <= r.depart <= window[1]:
            pts = af.polyline(prev, r.location)
            rlat += [q[0] for q in pts] + [None]
            rlon += [q[1] for q in pts] + [None]
            la, lo = af.latlon(r.location)
            what = {"job": f"{r.flight} at {r.location}", "reload": "Reload",
                    "return": "Back to base"}[r.kind]
            slat.append(la)
            slon.append(lo)
            stext.append(f"{truck} · {fmt_hhmm(r.arrive)} · {what}")
            legs_out.append({"Truck": truck, "Leave": fmt_hhmm(r.depart), "From": prev, "To": r.location,
                             "Arrive": fmt_hhmm(r.arrive), "Drive (min)": round(r.drive_min, 1),
                             "Stop": what, "Done": fmt_hhmm(r.end)})
        prev = r.location
    color = series(i)
    fig.add_trace(go.Scattermap(lat=rlat, lon=rlon, mode="lines", line=dict(width=3, color=color),
                                name=truck, hoverinfo="skip"))
    fig.add_trace(go.Scattermap(lat=slat, lon=slon, mode="markers", marker=dict(size=11, color=color),
                                text=stext, hovertemplate="%{text}<extra></extra>", showlegend=False))

lat0, lon0 = cfg.airport["center"]
fig.update_layout(
    map=dict(style="carto-darkmatter" if is_dark() else "carto-positron",
             center=dict(lat=lat0, lon=lon0), zoom=float(cfg.airport.get("map_zoom", 14))),
    height=620, margin=dict(l=0, r=0, t=0, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
                bgcolor="rgba(252,252,251,0.85)" if not is_dark() else "rgba(26,26,25,0.85)"),
)
st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})

if picked and legs_out:
    st.subheader("Route legs")
    st.dataframe(pd.DataFrame(legs_out), hide_index=True, width="stretch")
elif picked:
    st.info("The selected trucks have no moves in this time window.")
else:
    st.info("Pick a truck to draw its route.")

with st.expander("Drive time between depots and concourses"):
    locs = ([cfg.services["fueling"]["depot"], cfg.services["catering"]["depot"]]
            + [c["gates"][0] for c in cfg.concourses])
    names = ["Fuel Farm", "Flight Kitchen"] + [f"Gate {c['gates'][0]}" for c in cfg.concourses]
    mat = pd.DataFrame(af.matrix_min(locs).round(1), index=names, columns=names)
    st.dataframe(mat, width="stretch")
    st.caption(f"Minutes at {cfg.airport.get('ramp_speed_mph', 15)} mph ramp speed along the service roads.")
