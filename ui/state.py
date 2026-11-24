"""Shared sidebar, cached data loading and solver calls for all pages."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from core.config import CONFIG_DIR, Config, load_config
from core.routing import DispatchResult, build_jobs, fleet_from_config, greedy_dispatch, solve_ortools
from core.schedule import generate_schedule, load_schedule_csv, template_csv
from core.simulation import Scenario, SimResult, scenario_from_ui, simulate
from core.staffing import coverage

DEFAULT_TURNS = 300
DEFAULT_SEED = 7


# --------------------------------------------------------------------------
# Config & schedule
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_config(_stamp: tuple) -> Config:
    return load_config(CONFIG_DIR)


def config() -> Config:
    """Reloads automatically when any file in config/ is edited."""
    stamp = tuple(sorted((p.name, p.stat().st_mtime_ns) for p in CONFIG_DIR.iterdir() if p.is_file()))
    return _load_config(stamp)


@st.cache_data(show_spinner="Generating flights…")
def _generated(fp: str, n: int, seed: int) -> pd.DataFrame:
    return generate_schedule(config(), n, seed)


@st.cache_data(show_spinner="Reading flight file…")
def _uploaded(fp: str, data: bytes) -> tuple[pd.DataFrame, list[str]]:
    res = load_schedule_csv(data, config())
    return res.turns, res.warnings


def ops_date() -> dt.date:
    return st.session_state.get("ops_date") or dt.date.today()


def turns() -> pd.DataFrame:
    cfg = config()
    if st.session_state.get("source") == "Upload CSV":
        up = st.session_state.get("upload")
        if up is not None:
            try:
                df, _ = _uploaded(cfg.fingerprint, up.getvalue())
                return df
            except ValueError:
                pass
    n = int(st.session_state.get("n_turns", DEFAULT_TURNS))
    seed = int(st.session_state.get("seed", DEFAULT_SEED))
    return _generated(cfg.fingerprint, n, seed)


def schedule_label() -> str:
    if st.session_state.get("source") == "Upload CSV" and st.session_state.get("upload") is not None:
        return f"uploaded file {st.session_state['upload'].name}"
    return (f"generated day, {st.session_state.get('n_turns', DEFAULT_TURNS)} turns, "
            f"seed {st.session_state.get('seed', DEFAULT_SEED)}")


# --------------------------------------------------------------------------
# Roster (editable on the staffing page, shared with the simulator)
# --------------------------------------------------------------------------
def roster() -> pd.DataFrame:
    """The roster in effect (including unsaved edits from the staffing page)."""
    if "roster" not in st.session_state:
        st.session_state["roster"] = config().roster.copy()
    return st.session_state["roster"]


def set_roster(df: pd.DataFrame) -> None:
    st.session_state["roster"] = df.reset_index(drop=True)


def roster_base() -> pd.DataFrame:
    """What the roster editor starts from (config file, or a loaded suggestion)."""
    if "roster_base" not in st.session_state:
        st.session_state["roster_base"] = config().roster.copy()
    return st.session_state["roster_base"]


def replace_roster(df: pd.DataFrame) -> None:
    """Swap the editor's starting point (resets any manual edits)."""
    st.session_state["roster_base"] = df.reset_index(drop=True)
    st.session_state["roster"] = df.reset_index(drop=True)
    st.session_state["roster_ver"] = st.session_state.get("roster_ver", 0) + 1


@st.cache_data(show_spinner=False)
def crew_coverage(fp: str, turns_df: pd.DataFrame, roster_df: pd.DataFrame, bin_min: int, by: str) -> pd.DataFrame:
    return coverage(turns_df, roster_df, config(), bin_min=bin_min, by=by)


# --------------------------------------------------------------------------
# Dispatch plans
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _plan(fp: str, turns_df: pd.DataFrame, service: str, n_trucks: int, method: str,
          time_limit: float) -> DispatchResult:
    cfg = config()
    jobs = build_jobs(turns_df, cfg, service)
    fleet = fleet_from_config(cfg, service, n_trucks)
    if method == "ortools":
        return solve_ortools(jobs, cfg, fleet, time_limit)
    return greedy_dispatch(jobs, cfg, fleet)


def plan(service: str, n_trucks: int | None = None, method: str = "ortools",
         time_limit: float | None = None) -> DispatchResult:
    cfg = config()
    n = int(n_trucks if n_trucks is not None else cfg.services[service]["fleet_size"])
    tl = float(time_limit if time_limit is not None else cfg.services["optimizer"]["time_limit_s"])
    label = "Optimizing truck routes with OR-Tools…" if method == "ortools" else "Dispatching…"
    with st.spinner(label):
        return _plan(cfg.fingerprint, turns(), service, n, method, tl)


def fleet_size(service: str) -> int:
    return int(st.session_state.get(f"fleet_{service}", config().services[service]["fleet_size"]))


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Simulating the day…")
def _simulate(fp: str, turns_df: pd.DataFrame, roster_df: pd.DataFrame, scenario: dict) -> SimResult:
    return simulate(turns_df, config(), roster_df, Scenario(**scenario))


def run_sim(scenario: Scenario) -> SimResult:
    return _simulate(config().fingerprint, turns(), roster(), scenario.as_dict())


def baseline_scenario() -> Scenario:
    cfg = config()
    return scenario_from_ui(cfg, fuel_trucks=fleet_size("fueling"),
                            catering_trucks=fleet_size("catering"),
                            seed=int(st.session_state.get("seed", DEFAULT_SEED)))


def current_scenario() -> Scenario:
    """The what-if settings if the user has run one, else the baseline."""
    return st.session_state.get("scenario") or baseline_scenario()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def sidebar() -> None:
    cfg = config()
    with st.sidebar:
        st.markdown(f"**{cfg.code}** · {cfg.airport['name']}")
        st.date_input("Operating day", value=dt.date.today(), key="ops_date")
        st.radio("Flight data", ["Generated day", "Upload CSV"], key="source", horizontal=True)
        if st.session_state.get("source") == "Upload CSV":
            st.file_uploader("Flight file (CSV)", type=["csv"], key="upload",
                             help="Columns: airline, aircraft_type, sta, std (HH:MM). Optional: "
                                  "arr_flight, dep_flight, origin, destination, gate, concourse.")
            st.download_button("Download template CSV", template_csv(cfg), "rampops_flights_template.csv",
                               "text/csv", width="stretch")
            up = st.session_state.get("upload")
            if up is not None:
                try:
                    df, warns = _uploaded(cfg.fingerprint, up.getvalue())
                    st.success(f"{len(df)} turns loaded")
                    if warns:
                        with st.expander(f"{len(warns)} warnings"):
                            st.write("\n".join(f"- {w}" for w in warns[:50]))
                except ValueError as exc:
                    st.error(f"Couldn't read the file: {exc}. Using a generated day instead.")
            else:
                st.info("No file yet. Showing a generated day.")
        else:
            st.slider("Turns (arrival + departure pairs)", 60, 450, DEFAULT_TURNS, step=10, key="n_turns",
                      help="Each turn is one aircraft arriving and departing from the same gate.")
            st.number_input("Random seed", 1, 9999, DEFAULT_SEED, key="seed",
                            help="Change it for a different synthetic day.")
        st.divider()
        st.caption("Fleet on duty")
        c1, c2 = st.columns(2)
        c1.number_input("Fuel trucks", 1, 40, int(cfg.services["fueling"]["fleet_size"]), key="fleet_fueling")
        c2.number_input("Catering", 1, 40, int(cfg.services["catering"]["fleet_size"]), key="fleet_catering")
        st.caption("Edit `config/` to change gates, aircraft, service times and the crew roster.")
