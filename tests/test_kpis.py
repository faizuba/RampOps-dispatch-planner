"""The KPI roll-ups must agree with the flight-level results they summarize."""

import io
import zipfile

import pandas as pd
import pytest

from core.kpis import (
    KPI_LABELS,
    by_concourse,
    compare,
    delay_causes,
    export_tables,
    hourly_otp,
    kpi_labels,
    pushback_labels,
    summarize,
    zip_tables,
)
from core.simulation import CAUSE_ON_TIME, Scenario, simulate
from core.staffing import coverage


@pytest.fixture(scope="module")
def sim(cfg, turns):
    return simulate(turns, cfg, cfg.roster, Scenario(fuel_trucks=6, catering_trucks=6, delay_level="bad", seed=3))


def test_summary_counts_match_flights(sim):
    f, k = sim.flights, summarize(sim)
    assert k["flights"] == len(f)
    assert 0 < k["late_flights"] < len(f), "the scenario should have both late and on-time flights"
    assert k["late_flights"] == int((~f["on_time"]).sum())
    assert k["on_time_pct"] == pytest.approx(100 * f["on_time"].mean())
    assert k["within_15_pct"] >= k["on_time_pct"]
    assert k["total_delay_min"] == pytest.approx(f["dep_delay"].clip(lower=0).sum())
    assert k["truck_drive_h"] == pytest.approx(k["fuel_drive_h"] + k["catering_drive_h"])
    assert 0 <= k["crew_util_pct"] <= 100


def test_every_kpi_has_a_label(sim):
    assert set(summarize(sim)) == set(KPI_LABELS)


def test_delay_causes_cover_every_late_flight(sim):
    dc = delay_causes(sim)
    late = sim.flights[sim.flights["cause"] != CAUSE_ON_TIME]
    assert CAUSE_ON_TIME not in set(dc["cause"])
    assert dc["flights"].sum() == len(late)
    assert dc["delay_min"].sum() == pytest.approx(late["dep_delay"].sum())
    assert dc["delay_min"].is_monotonic_decreasing


def test_hourly_and_concourse_tables_add_up(sim):
    f = sim.flights
    hourly = hourly_otp(sim)
    assert hourly["departures"].sum() == len(f)
    assert hourly["on_time"].sum() == int(f["on_time"].sum())
    assert hourly["on_time_pct"].between(0, 100).all()
    conc = by_concourse(sim)
    assert conc["flights"].sum() == len(f)
    assert conc["delay_min"].sum() == pytest.approx(f["dep_delay"].clip(lower=0).sum())


def test_compare_reports_the_change(sim):
    base = summarize(sim)
    worse = {**base, "late_flights": base["late_flights"] + 4}
    row = compare(base, worse).set_index("kpi").loc[KPI_LABELS["late_flights"]]
    assert row["change"] == 4
    assert (compare(base, base)["change"] == 0).all()


def test_zip_holds_every_table(cfg, turns, sim):
    cov = coverage(turns, cfg.roster, cfg, bin_min=30, by="concourse")
    tables = export_tables(sim, cov)
    assert "crew_coverage" in tables
    with zipfile.ZipFile(io.BytesIO(zip_tables(tables))) as z:
        assert sorted(z.namelist()) == sorted(f"{name}.csv" for name in tables)
        flights = pd.read_csv(z.open("flights.csv"))
    assert len(flights) == len(sim.flights)
    assert flights["std_hhmm"].str.match(r"^\d\d:\d\d(\+1)?$").all()


def test_export_has_on_time_by_concourse(sim):
    # The KPI page charts this, so it should be in the export too.
    conc = export_tables(sim)["concourse_on_time"].set_index("concourse")
    assert list(conc.columns) == ["flights", "delay_min", "on_time_pct"]
    f = sim.flights
    assert conc["flights"].sum() == len(f)
    for name, group in f.groupby("concourse"):
        assert conc.loc[name, "on_time_pct"] == pytest.approx(100 * group["on_time"].mean())


def _services_with(cfg, on_time, d15):
    """cfg.services with other pushback thresholds (a deep-enough copy; cfg itself is shared)."""
    services = dict(cfg.services)
    services["turnaround"] = {**cfg.services["turnaround"], "on_time_threshold_min": on_time, "d15_threshold_min": d15}
    return services


def test_labels_name_the_configured_thresholds(cfg):
    # services.yaml ships with D0 and 15 minutes, which is what the fixed labels said
    assert kpi_labels(cfg.services) == KPI_LABELS
    assert pushback_labels(cfg.services)["on_time_help"] == "Pushback at or before scheduled departure"

    labels = kpi_labels(_services_with(cfg, 5, 20))
    assert labels["on_time_pct"] == "On-time pushback (D5) %"
    assert labels["within_15_pct"] == "Pushback within 20 min %"
    assert labels.keys() == KPI_LABELS.keys()
    p = pushback_labels(_services_with(cfg, 2.5, 15))
    assert p["on_time"] == "On-time pushback (D2.5)"
    assert p["on_time_help"] == "Pushback no more than 2.5 min after scheduled departure"
    assert p["within"] == "Within 15 min"


def test_export_and_compare_use_the_labels_they_are_given(cfg, sim):
    labels = kpi_labels(_services_with(cfg, 5, 20))
    kpis = export_tables(sim, labels=labels)["kpi_summary"].set_index("kpi")["label"]
    assert kpis["on_time_pct"] == "On-time pushback (D5) %"
    assert kpis["within_15_pct"] == "Pushback within 20 min %"
    k = summarize(sim)
    assert "On-time pushback (D5) %" in set(compare(k, k, labels=labels)["kpi"])
    # without labels, both keep the defaults
    assert export_tables(sim)["kpi_summary"].set_index("kpi").loc["on_time_pct", "label"] == KPI_LABELS["on_time_pct"]
    assert KPI_LABELS["on_time_pct"] in set(compare(k, k)["kpi"])
