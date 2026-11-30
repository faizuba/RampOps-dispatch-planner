"""RampOps: ground crew and truck dispatch planner for Chicago O'Hare (ORD).

Run locally:  streamlit run app.py
"""

import streamlit as st

from ui.state import require_config, sidebar

st.set_page_config(page_title="RampOps · ORD", page_icon="✈️", layout="wide")

pages = {
    "RampOps": [
        st.Page("app_pages/0_overview.py", title="Overview", icon=":material/home:", url_path="overview", default=True),
    ],
    "Plan the day": [
        st.Page("app_pages/1_flight_board.py", title="Flight board", icon=":material/flight:", url_path="flights"),
        st.Page("app_pages/2_crew_staffing.py", title="Crew staffing", icon=":material/groups:", url_path="staffing"),
        st.Page("app_pages/3_dispatch.py", title="Fuel & catering dispatch", icon=":material/local_shipping:",
                url_path="dispatch"),
        st.Page("app_pages/4_airfield_map.py", title="Airfield map", icon=":material/map:", url_path="map"),
    ],
    "Analyze": [
        st.Page("app_pages/5_what_if.py", title="What-if simulator", icon=":material/tune:", url_path="what-if"),
        st.Page("app_pages/6_kpis.py", title="KPIs & export", icon=":material/monitoring:", url_path="kpis"),
    ],
}

nav = st.navigation(pages)
require_config()
sidebar()
nav.run()
