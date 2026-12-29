"""KPI roll-ups and CSV exports (ready for Power BI or Excel)."""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from .simulation import CAUSE_ON_TIME, SimResult
from .timeutil import fmt_hhmm


def summarize(sim: SimResult) -> dict:
    """The day's headline numbers, keyed as in KPI_LABELS.

    On time means pushback no later than the on-time threshold after STD
    (services.yaml turnaround.on_time_threshold_min, 0 = D0). Pushback is
    never before STD, so delays are 0 or more. Truck utilization is busy
    time (driving, service, reloads) over shift time, averaged over the
    fleet's trucks; crew utilization is total working hours over total
    scheduled hours. With no flights the on-time figures are 100%."""
    f = sim.flights
    n = len(f)
    late = f[~f["on_time"]]
    fs, cs = sim.fuel.summary, sim.catering.summary
    crew = sim.crew
    return {
        "flights": n,
        "on_time_pct": 100.0 * f["on_time"].mean() if n else 100.0,
        "within_15_pct": 100.0 * f["within_15"].mean() if n else 100.0,
        "late_flights": int(len(late)),
        "avg_delay_min": float(late["dep_delay"].mean()) if len(late) else 0.0,
        "total_delay_min": float(f["dep_delay"].clip(lower=0).sum()),
        "fuel_drive_h": fs["drive_min"] / 60,
        "fuel_util_pct": 100.0 * fs["utilization"],
        "fuel_late_jobs": fs["late"],
        "catering_drive_h": cs["drive_min"] / 60,
        "catering_util_pct": 100.0 * cs["utilization"],
        "catering_late_jobs": cs["late"],
        "truck_drive_h": (fs["drive_min"] + cs["drive_min"]) / 60,
        "crew_scheduled_h": float(crew["scheduled_h"].sum()),
        "crew_idle_h": float(crew["idle_h"].sum()),
        "crew_overtime_h": float(crew["overtime_h"].sum()),
        "crew_util_pct": 100.0 * float(crew["working_h"].sum() / crew["scheduled_h"].sum())
        if crew["scheduled_h"].sum() else 0.0,
        "fuel_trucks": fs["trucks"],
        "catering_trucks": cs["trucks"],
    }


KPI_LABELS = {
    "flights": "Flights (turns)",
    "on_time_pct": "On-time pushback (D0) %",
    "within_15_pct": "Pushback within 15 min %",
    "late_flights": "Late pushbacks",
    "avg_delay_min": "Avg delay of late flights (min)",
    "total_delay_min": "Total departure delay (min)",
    "fuel_drive_h": "Fuel truck drive time (h)",
    "fuel_util_pct": "Fuel truck utilization %",
    "fuel_late_jobs": "Late fueling jobs",
    "catering_drive_h": "Catering truck drive time (h)",
    "catering_util_pct": "Catering truck utilization %",
    "catering_late_jobs": "Late catering jobs",
    "truck_drive_h": "Total truck drive time (h)",
    "crew_scheduled_h": "Crew hours scheduled",
    "crew_idle_h": "Crew idle hours",
    "crew_overtime_h": "Crew overtime hours",
    "crew_util_pct": "Crew utilization %",
    "fuel_trucks": "Fuel trucks",
    "catering_trucks": "Catering trucks",
}


def _min(n) -> str:
    """5 -> '5', 2.5 -> '2.5': thresholds are usually whole minutes."""
    return f"{float(n):g}"


def pushback_labels(services: dict) -> dict[str, str]:
    """Short names and help text for the two pushback KPIs, from the thresholds in
    services.yaml (turnaround.on_time_threshold_min and d15_threshold_min), so a
    changed threshold changes the label too: on_time, on_time_help, within, within_help.

    Airlines name on-time by how many minutes after STD still count: D0 means at or
    before STD, D5 means up to 5 minutes late."""
    ta = services["turnaround"]
    on, d15 = _min(ta["on_time_threshold_min"]), _min(ta["d15_threshold_min"])
    return {
        "on_time": f"On-time pushback (D{on})",
        "on_time_help": ("Pushback at or before scheduled departure" if float(on) == 0
                         else f"Pushback no more than {on} min after scheduled departure"),
        "within": f"Within {d15} min",
        "within_help": f"Pushback no more than {d15} min after scheduled departure",
    }


def kpi_labels(services: dict | None = None) -> dict[str, str]:
    """KPI_LABELS, with the pushback thresholds from services.yaml in the two
    pushback labels. Without services, the defaults (D0, 15 min)."""
    labels = dict(KPI_LABELS)
    if services is not None:
        d15 = _min(services["turnaround"]["d15_threshold_min"])
        labels["on_time_pct"] = f"{pushback_labels(services)['on_time']} %"
        labels["within_15_pct"] = f"Pushback within {d15} min %"
    return labels


def delay_causes(sim: SimResult) -> pd.DataFrame:
    """Late flights by the constraint that held them up: cause, flights and
    delay_min (their total departure delay), biggest delay first. Each late
    flight has exactly one cause (see core/simulation.py)."""
    f = sim.flights
    late = f[f["cause"] != CAUSE_ON_TIME]
    return (late.groupby("cause")
            .agg(flights=("turn_id", "count"), delay_min=("dep_delay", "sum"))
            .reset_index().sort_values("delay_min", ascending=False))


def hourly_otp(sim: SimResult) -> pd.DataFrame:
    """On-time performance by scheduled departure hour: hour (25 = 01:00 the
    next day), departures, on_time, avg_delay (mean departure delay over all
    of the hour's departures, on-time ones counting as 0) and on_time_pct."""
    f = sim.flights.copy()
    f["hour"] = (f["std"] // 60).astype(int)
    g = f.groupby("hour").agg(departures=("turn_id", "count"), on_time=("on_time", "sum"),
                              avg_delay=("dep_delay", lambda s: float(s.clip(lower=0).mean())))
    g["on_time_pct"] = 100.0 * g["on_time"] / g["departures"]
    return g.reset_index()


def by_concourse(sim: SimResult) -> pd.DataFrame:
    """Per concourse: flights, delay_min (total departure delay) and
    on_time_pct."""
    f = sim.flights
    g = f.groupby("concourse").agg(flights=("turn_id", "count"), on_time=("on_time", "mean"),
                                   delay_min=("dep_delay", lambda s: float(s.clip(lower=0).sum())))
    g["on_time_pct"] = 100.0 * g["on_time"]
    return g.drop(columns="on_time").reset_index()


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------
def _clock_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """A copy of df with an added `<col>_hhmm` text column for each of the
    given minute columns it has (1470 -> '00:30+1'), for spreadsheet users."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c + "_hhmm"] = df[c].map(fmt_hhmm)
    return df


def export_tables(sim: SimResult, coverage: pd.DataFrame | None = None,
                  labels: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    """Flat tables with one fact per row; each has both minutes and HH:MM.
    `labels` names the KPIs in kpi_summary (default KPI_LABELS; pass kpi_labels(cfg.services))."""
    labels = labels or KPI_LABELS
    flights = _clock_cols(sim.flights, ["sta", "std", "act_arr", "block_in", "pushback",
                                        "fuel_end", "catering_end", "crew_ready"])
    jobs = pd.concat([sim.fuel.jobs, sim.catering.jobs], ignore_index=True)
    jobs = _clock_cols(jobs, ["earliest", "due_end", "start", "end"])
    stops = pd.concat([sim.fuel.stops, sim.catering.stops], ignore_index=True)
    stops = _clock_cols(stops, ["depart", "arrive", "start", "end"])
    trucks = pd.concat([sim.fuel.trucks, sim.catering.trucks], ignore_index=True)
    kpi = summarize(sim)
    kpi_df = pd.DataFrame([{"kpi": k, "label": labels.get(k, k), "value": round(float(v), 2)}
                           for k, v in kpi.items()])
    sc = sim.scenario.as_dict()
    scenario_df = pd.DataFrame([{"setting": k, "value": str(v)} for k, v in sc.items()])
    tables = {
        "flights": flights,
        "truck_jobs": jobs,
        "truck_stops": stops,
        "truck_summary": trucks,
        "crew_summary": sim.crew,
        "crew_timeline": _clock_cols(sim.crew_timeline, ["bin_start"]),
        "delay_causes": delay_causes(sim),
        "hourly_on_time": hourly_otp(sim),
        "concourse_on_time": by_concourse(sim),
        "kpi_summary": kpi_df,
        "scenario": scenario_df,
    }
    if coverage is not None:
        tables["crew_coverage"] = _clock_cols(coverage, ["bin_start"])
    return tables


def zip_tables(tables: dict[str, pd.DataFrame]) -> bytes:
    """The tables as one zip file in memory, one `<name>.csv` per table."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(f"{name}.csv", df.to_csv(index=False))
    return buf.getvalue()


def compare(base: dict, scen: dict, labels: dict[str, str] | None = None) -> pd.DataFrame:
    """Two summarize() results side by side: kpi (its label), baseline,
    scenario and change (scenario - baseline), in KPI_LABELS order. KPIs
    missing from either side are left out. `labels` as in export_tables."""
    labels = labels or KPI_LABELS
    rows = []
    for k in labels:
        b, s = base.get(k), scen.get(k)
        if b is None or s is None:
            continue
        rows.append({"kpi": labels[k], "baseline": float(b), "scenario": float(s),
                     "change": float(s) - float(b)})
    return pd.DataFrame(rows)
