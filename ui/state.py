"""Shared sidebar, cached data loading and solver calls for all pages."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from core.config import CONFIG_DIR, Config, ConfigError, load_config
from core.routing import DispatchResult, build_jobs, fleet_from_config, greedy_dispatch, solve_ortools
from core.schedule import generate_schedule, load_schedule_csv, template_csv
from core.simulation import Scenario, SimResult, scenario_from_ui, simulate
from core.staffing import coverage
from core.timeutil import parse_hhmm

DEFAULT_TURNS = 300
DEFAULT_SEED = 7
MAX_TRUCKS = 40
CLOSURE_STARTS = list(range(6 * 60, 23 * 60, 15))
CLOSURE_MIN, CLOSURE_MAX = 15, 180  # minutes
# Each fleet's slider on the what-if page.
WHAT_IF_TRUCKS = {"fueling": "wi_fuel", "catering": "wi_cat"}


# --------------------------------------------------------------------------
# Config & schedule
# --------------------------------------------------------------------------
# Streamlit leaves arguments that start with "_" out of the cache key, so
# `stamp` must not start with one or config edits would never be noticed.
@st.cache_resource(show_spinner=False, max_entries=2)
def _load_config(config_dir: str, stamp: tuple) -> Config:
    return load_config(config_dir)


def config() -> Config:
    """Reloads automatically when any file in config/ is edited."""
    stamp = tuple(sorted((p.name, p.stat().st_mtime_ns) for p in CONFIG_DIR.iterdir() if p.is_file()))
    return _load_config(str(CONFIG_DIR), stamp)


def _hold_widgets(*prefixes: str) -> None:
    """Keep widgets' values through a run that doesn't show them. Streamlit
    would otherwise drop them; setting a value again keeps it."""
    for key in [k for k in st.session_state if str(k).startswith(prefixes)]:
        st.session_state[key] = st.session_state[key]


def require_config() -> None:
    """Stop with a readable message if a config file has a mistake."""
    try:
        config()
    except ConfigError as exc:
        _hold_widgets("wi_", "fleet_", "n_turns", "seed", "source", "ops_date")
        st.error(f"There's a problem in the `config/` folder: {exc}")
        st.write("Fix the file and save it, then check again.")
        st.button("Check again", key="config_retry", type="primary")
        st.stop()


def sync_config() -> None:
    """Bring config file edits into an open session, which keeps its own copy
    of the roster and fleet sizes. Only a value that changed in its file
    replaces what's in the session."""
    cfg = config()
    seen = st.session_state.get("file_roster")
    if seen is not None and not seen.equals(cfg.roster):
        replace_roster(cfg.roster.copy())
        st.session_state.pop("roster_suggestion_hours", None)
        st.toast("crew_roster.csv changed, so the roster was reloaded.")
    st.session_state["file_roster"] = cfg.roster
    for service in WHAT_IF_TRUCKS:
        size, seen_key = int(cfg.services[service]["fleet_size"]), f"file_fleet_{service}"
        if st.session_state.get(seen_key, size) != size:
            st.session_state[f"fleet_{service}"] = size
        st.session_state.setdefault(f"fleet_{service}", size)
        st.session_state[seen_key] = size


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


def roster_editor_key() -> str:
    return f"roster_editor_{st.session_state.get('roster_ver', 0)}"


def roster_base() -> pd.DataFrame:
    """What the roster editor starts from.

    Streamlit forgets the editor's edits once another page is shown. When the
    editor is new to the screen, start it from the last draft instead. While
    it's on screen the base must not change, or edits would apply twice."""
    if "roster_base" not in st.session_state:
        st.session_state["roster_base"] = config().roster.copy()
    if roster_editor_key() not in st.session_state and "roster_draft" in st.session_state:
        st.session_state["roster_base"] = st.session_state["roster_draft"]
    return st.session_state["roster_base"]


def set_roster_draft(df: pd.DataFrame) -> None:
    """Remember the editor's table as typed, including unfinished rows."""
    st.session_state["roster_draft"] = df.reset_index(drop=True)


def replace_roster(df: pd.DataFrame) -> None:
    """Swap the editor's starting point (resets any manual edits)."""
    for key in ("roster_base", "roster_draft", "roster"):
        st.session_state[key] = df.reset_index(drop=True)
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


def max_trucks(service: str) -> int:
    """Upper limit for truck inputs: 40, or the config file's fleet if it's bigger."""
    return max(MAX_TRUCKS, int(config().services[service]["fleet_size"]))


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


def init_what_if() -> None:
    """Fill in any what-if setting that isn't set yet. The widgets read these
    by key, so they must not be given a default value of their own."""
    cfg = config()
    sim = cfg.services["simulation"]
    defaults = {
        "wi_fuel": fleet_size("fueling"),
        "wi_cat": fleet_size("catering"),
        "wi_crew": 100,
        "wi_extra": 0,
        "wi_level": sim["default_delay_level"],
        "wi_seed": int(st.session_state.get("seed", DEFAULT_SEED)),
        "wi_lightning": False,
        "wi_lstart": parse_hhmm(sim["lightning"]["default_start"]),
        "wi_ldur": int(sim["lightning"]["default_duration_min"]),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state["wi_level"] not in sim["delay_levels"]:  # removed from services.yaml
        st.session_state["wi_level"] = sim["default_delay_level"]
    # A config file can hold values the sliders don't offer; use the nearest one.
    for service, key in WHAT_IF_TRUCKS.items():
        st.session_state[key] = min(st.session_state[key], max_trucks(service))
    start = st.session_state["wi_lstart"]
    st.session_state["wi_lstart"] = min(CLOSURE_STARTS, key=lambda m: abs(m - start))
    st.session_state["wi_ldur"] = min(max(st.session_state["wi_ldur"], CLOSURE_MIN), CLOSURE_MAX)


def keep_what_if() -> None:
    """Streamlit drops a widget's value when its page isn't shown. Setting it
    again on every run keeps the what-if settings for the whole session."""
    if "wi_fuel" not in st.session_state:
        return  # what-if page not opened yet
    _hold_widgets("wi_")
    init_what_if()


def what_if_scenario() -> Scenario | None:
    """The what-if page's settings, or None if it hasn't been opened."""
    s = st.session_state
    if "wi_fuel" not in s:
        return None
    return Scenario(fuel_trucks=int(s["wi_fuel"]), catering_trucks=int(s["wi_cat"]),
                    crew_pct=float(s["wi_crew"]), extra_flights=int(s["wi_extra"]),
                    delay_level=s["wi_level"], lightning=bool(s["wi_lightning"]),
                    lightning_start=int(s["wi_lstart"]), lightning_duration=int(s["wi_ldur"]),
                    seed=int(s["wi_seed"]))


def _follow_fleet(service: str) -> None:
    """When the sidebar fleet changes, move the what-if slider with it, unless
    it was already set to something else for the scenario."""
    size, seen_key, slider = fleet_size(service), f"fleet_seen_{service}", WHAT_IF_TRUCKS[service]
    seen = st.session_state.get(seen_key)
    if seen is not None and seen != size and st.session_state.get(slider) == seen:
        st.session_state[slider] = size
    st.session_state[seen_key] = size


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def sidebar() -> None:
    cfg = config()
    sync_config()
    keep_what_if()
    # The generated-day inputs are hidden while Upload CSV is picked; keep their values.
    st.session_state.setdefault("n_turns", DEFAULT_TURNS)
    st.session_state.setdefault("seed", DEFAULT_SEED)
    _hold_widgets("n_turns", "seed")
    with st.sidebar:
        st.markdown(f"**{cfg.code}** · {cfg.airport['name']}")
        st.date_input("Operating day", value=dt.date.today(), key="ops_date")
        st.radio("Flight data", ["Generated day", "Upload CSV"], key="source", horizontal=True)
        if st.session_state.get("source") == "Upload CSV":
            st.file_uploader("Flight file (CSV)", type=["csv"], key="upload",
                             help="Columns: airline, aircraft_type, sta, std (HH:MM or 8:05 PM). Optional: "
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
            st.slider("Turns (arrival + departure pairs)", 60, 450, step=10, key="n_turns",
                      help="Each turn is one aircraft arriving and departing from the same gate.")
            st.number_input("Random seed", 1, 9999, key="seed",
                            help="Change it for a different synthetic day.")
        st.divider()
        st.caption("Fleet on duty")
        c1, c2 = st.columns(2)
        c1.number_input("Fuel trucks", 1, max_trucks("fueling"), key="fleet_fueling")
        c2.number_input("Catering", 1, max_trucks("catering"), key="fleet_catering")
        for service in WHAT_IF_TRUCKS:
            _follow_fleet(service)
        st.caption("Edit `config/` to change gates, aircraft, service times and the crew roster.")
