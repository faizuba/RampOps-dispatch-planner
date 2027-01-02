# RampOps

[![Tests](https://github.com/faizuba/RampOps-dispatch-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/faizuba/RampOps-dispatch-planner/actions/workflows/tests.yml)

**Ground crew and truck dispatch planner for Chicago O'Hare (ORD).**
Pick a day of flights and RampOps plans the ramp: how many agents each concourse needs, which fuel and
catering truck serves which flight and in what order, and what happens to on-time pushbacks when trucks,
crew or the weather don't cooperate.

Built with Python, Streamlit, Google OR-Tools and Plotly.

![Fuel & catering dispatch](docs/screenshots/dispatch.jpg)

---

## What it does

| Page | What you see |
|---|---|
| **Flight board** | The day's arrivals and departures by gate and aircraft type, movements per hour, and a gate-occupancy timeline. Search by flight number, airport or gate. Uses a generated ORD day or a flight file you upload. |
| **Crew staffing** | A concourse × half-hour heatmap of ramp agents needed vs. scheduled, with short-staffed slots in red. Edit the roster in place, or let an integer program (OR-Tools CP-SAT) suggest the smallest roster that covers demand. |
| **Fuel & catering dispatch** | OR-Tools assigns trucks to flights and sequences their routes, including trips back to the fuel farm or flight kitchen to reload. Compared against a first-come-first-served dispatcher. |
| **Airfield map** | Gates, service roads, depots and each truck's route on a map of O'Hare. |
| **What-if simulator** | Sliders for trucks, crew turnout and extra flights, inbound delay level, plus a lightning ramp-closure toggle. See how on-time pushbacks and delay causes change. |
| **KPIs & export** | On-time pushback %, truck drive time and utilization, crew idle time, delay causes. Exports flat CSVs for Power BI or Excel. |

| Crew staffing | What-if simulator |
|---|---|
| ![Crew staffing](docs/screenshots/staffing.jpg) | ![What-if](docs/screenshots/what_if.jpg) |

| Flight board | Airfield map |
|---|---|
| ![Flight board](docs/screenshots/flight_board.jpg) | ![Map](docs/screenshots/map.jpg) |

## Quick start

```bash
git clone https://github.com/faizuba/RampOps-dispatch-planner.git
cd RampOps-dispatch-planner
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Open http://localhost:8501. Needs Python 3.11 or newer.

## How it works

**Turns.** A turn is one aircraft arriving (STA) and departing (STD) from the same gate. A generated day
follows O'Hare's hub-bank pattern, mixes each concourse's real operators and fleets (United on B/C/E/F,
American on G/H/K/L, Southwest, Delta and the international carriers at Terminal 5), and is gate-assigned
with a best-fit rule that never double-books a gate.

**Ramp crew.** Each turn needs a crew (3 to 8 agents by aircraft type) to meet the aircraft and unload bags,
and again to load bags and push back. Demand is computed minute by minute per concourse and compared with
the rostered shifts. The roster repeats every day, so a shift that runs past midnight (a 22:00–06:00 night
shift, or the default 16:00–24:30) is also on duty from 00:00 until it ends, at the start of the day.

**Roster suggestion.** For each concourse, a CP-SAT integer program picks how many agents start at each
allowed shift start so that every 15-minute slot those shifts can reach is covered at peak, minimizing
total headcount. A late shift counts for the early hours it reaches too, so a 16:30 start of 8.5 hours
covers a 00:40 arrival. The app lists any times the roster leaves short, such as late flights with short
shifts.

**Truck dispatch.** Every flight that needs fuel or catering becomes a job with a time window: it can start
a few minutes after block-in and must finish a set time before departure. Fuel trucks carry 10,000 gal and
catering trucks 18 load units, so they return to the fuel farm or flight kitchen to reload. Widebodies fuel
from the hydrant system and don't need a truck.

The optimizer is a capacitated vehicle routing problem with time windows (CVRPTW) and optional depot
reloads, solved with OR-Tools in rolling two-hour blocks. Each block starts from the greedy dispatcher's
plan and Guided Local Search improves it, minimizing drive time plus a penalty per minute late. On the
default 300-turn day it serves every job on time with about 20% less driving than first come, first served.

**Simulation.** The what-if simulator adds random inbound delays, then processes flights in block-in order
through an event queue. Block-in waits for the gate, a marshalling crew and any lightning closure; trucks
are dispatched first come, first served; pushback is the latest of STD, minimum turn time, fueling,
catering and crew. A late pushback holds the gate for the next arrival, so delays spread through the day.
If a concourse has no rostered crew free, an overtime crew is called in and takes `overtime_callin_min`
(2 hours by default, in `services.yaml`) to arrive, so running short always costs time. Each late flight
records the constraint that held it up.

## Make it your airport

Everything airport-specific lives in `config/`, so you can change the operation without touching code.
Save a file and the running app picks it up the next time you click something or refresh; no restart
needed. If a file has a mistake, the app says which file and setting instead of crashing.

| File | What it controls |
|---|---|
| `config/airport.json` | Concourses (gates, widebody gates, operators and fleet mix), service-road nodes and edges, depot locations, ramp speed, traffic profile by hour |
| `config/aircraft.csv` | Per aircraft type: seats, fuel uplift, hydrant or truck, catering load, crew size, minimum turn, service and bag-handling times |
| `config/services.yaml` | Truck fleet sizes and capacities, reload times, service windows, overtime call-in time, on-time threshold, optimizer settings, delay levels, lightning defaults |
| `config/crew_roster.csv` | Shifts per concourse: start, end, headcount. An end at or before the start runs into the next day (22:00–06:00); a shift that starts and ends at the same time, or runs over 16 hours, is refused as a likely typo, here and in the roster editor |

Gate coordinates are spread evenly along each concourse's `start`→`end` line; add a `gate_coords` map to a
concourse to pin individual gates. ORD coordinates in this repo are approximate and for illustration.
Every coordinate (`center`, concourse `start`/`end`, road nodes, `gate_coords`) is `[lat, lon]` and must sit
within 20 km of `center`, so a pair written `[lon, lat]` is caught when the file loads. `ramp_speed_mph`
(default 15) can be 1 to 60.

## Uploading real flights

Choose **Upload CSV** in the sidebar. Required columns: `airline`, `aircraft_type`, `sta`, `std` (local
time as `HH:MM`, or 12-hour like `8:05 PM` the way Excel often saves it). Optional: `arr_flight`,
`dep_flight`, `origin`, `destination`, `gate`, `concourse`. Flights without a gate are assigned one, on
their `concourse` if the row gives one and otherwise on a concourse their airline uses (an airline that
isn't in any concourse's `operators` in `airport.json`, like a typo such as `UAL`, can land on any
concourse, with a warning). A flight given a gate keeps it even when another flight in the file is on that
gate at the same time, or closer to it than `turnaround.gate_buffer_min` in `services.yaml`; the warning names
the other flight's line and its time on the gate. A flight given a
concourse keeps it, and is skipped if that concourse has no free gate. The airline's concourses are used
instead, with a warning, when the gate or concourse can't take the flight: it isn't in `airport.json`, or
it's a widebody on a narrowbody gate or on a concourse with no widebody gates (only C, K and M have them at
ORD). A departure earlier than its arrival is read as after midnight; a row that still departs before it
arrives (say `sta` 25:00, `std` 00:30) is skipped with a warning. A flight with less ground time than its
aircraft's `min_turn_min` (in `aircraft.csv`) is kept, with a warning saying how late it will push back
even if it arrives on time. Every warning starts with the line in the file it's about. See `data/sample_flights.csv`, or download the template from the sidebar.

## Power BI / Excel export

The KPIs page exports a zip of flat tables: `flights`, `truck_jobs`, `truck_stops`, `truck_summary`,
`crew_summary`, `crew_timeline`, `crew_coverage`, `delay_causes`, `hourly_on_time`, `concourse_on_time`,
`kpi_summary` and `scenario`. Times are minutes after midnight plus an `_hhmm` text column. In Power BI use
**Get data → Folder** on the unzipped folder; `turn_id`, `job_id` and `truck` join the tables.

The on-time KPIs are named after the thresholds in `services.yaml` (`turnaround.on_time_threshold_min` and
`d15_threshold_min`): set the first to 5 and the KPIs page, the what-if comparison and `kpi_summary` say
"On-time pushback (D5)". The `kpi` column in `kpi_summary` (`on_time_pct`, `within_15_pct`) never changes, so
reports built on it keep working.

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Pick the repo and branch, set the main file to `app.py`, and click **Deploy**.

You get a public link like `https://rampops.streamlit.app`. Every push to the branch redeploys the app.
The OR-Tools search time (`optimizer.time_limit_s` in `services.yaml`) is 8 s per fleet; lower it if the
free tier feels slow. Results are cached per schedule.

## Project layout

```
RampOps-dispatch-planner/
├── app.py                  # Streamlit entry point and navigation
├── app_pages/              # one file per page (not named pages/ so Streamlit doesn't auto-load them)
├── ui/
│   ├── state.py            # sidebar, cached data loading and solver calls
│   └── style.py            # chart palette (colorblind-checked, light + dark)
├── core/                   # plain Python, no Streamlit; fully testable
│   ├── config.py           # loads and validates config/
│   ├── geo.py              # gate layout, service-road graph, drive times
│   ├── schedule.py         # flight generation, upload parsing, gate assignment
│   ├── staffing.py         # crew demand, coverage, CP-SAT roster suggestion
│   ├── routing.py          # truck dispatch: greedy + OR-Tools CVRPTW
│   ├── simulation.py       # what-if simulation and delay propagation
│   ├── kpis.py             # KPI roll-ups and CSV exports
│   └── timeutil.py
├── config/                 # airport.json, aircraft.csv, services.yaml, crew_roster.csv
├── data/sample_flights.csv
├── tests/                  # pytest suite, including every page and moving between pages
├── .github/workflows/      # runs lint and tests on every push
├── pyproject.toml          # ruff and pytest settings
├── requirements.txt
└── requirements-dev.txt    # adds pytest and ruff
```

## Development

```bash
ruff check .     # lint
pytest           # about 100 tests, around 30 s
```

With `make` installed (macOS and Linux have it), `make check` runs both, `make run` starts the app and
`make` lists the other shortcuts.

GitHub runs both on every push and pull request (Python 3.11 and 3.13), and once a week to catch a new
package release that breaks something. The badge at the top shows the latest result. Dependabot opens a pull
request when a GitHub Action used by the workflow has a new version.

## Limitations

- Flights are synthetic unless you upload a file; the airline and fleet mix is representative, not a real
  schedule.
- Airfield geometry is simplified: one ramp node per concourse pair and straight apron legs to gates.
- Trucks are interchangeable within a fleet; crews are pooled per concourse.
- The simulator dispatches greedily (no re-optimization during the day).
