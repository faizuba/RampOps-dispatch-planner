"""Clock helpers. All times in RampOps are integer/float minutes after local
midnight of the operating day, so 05:30 is 330 and 00:30 the next morning is 1470."""

from __future__ import annotations

import datetime as dt
import math
import re

import pandas as pd

# '8:05 PM', '8:05:00 pm', '12:30 a.m.', '8 PM': the clock part, then A or P, then M.
_AM_PM = re.compile(r"^(?P<clock>.*?)\s*(?P<half>[AP])\.?\s*M\.?$", re.IGNORECASE)


def _unreadable(value) -> ValueError:
    return ValueError(f"can't read time {value!r}; use HH:MM")


def parse_hhmm(value) -> int:
    """'05:30' -> 330. Accepts '24:30' for after midnight, ints, and timestamps."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("missing time")
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return value.hour * 60 + value.minute
    if isinstance(value, dt.time):
        return value.hour * 60 + value.minute
    text = str(value).strip()
    if "T" in text or " " in text:  # ISO datetime: keep the clock part
        text = text.replace("T", " ").split(" ")[-1]
    parts = text.split(":")
    if len(parts) < 2:
        raise _unreadable(value)
    try:
        hours, minutes = int(parts[0]), int(parts[1])
    except ValueError:  # e.g. '8:6o': say which value, not Python's "invalid literal for int()"
        raise _unreadable(value) from None
    if not (0 <= minutes < 60) or hours < 0:
        raise _unreadable(value)
    return hours * 60 + minutes


def parse_flight_time(value) -> int:
    """Like parse_hhmm, but also reads 12-hour times that spreadsheets and airline
    exports write: '8:05 PM' -> 1205, '12:30 AM' -> 30, '12:15 PM' -> 735.

    Only for uploaded flight files, where a departure before its arrival is read as
    after midnight anyway. Config files keep strict HH:MM, because there '12:30 AM'
    would clash with writing half past midnight as '24:30'."""
    match = _AM_PM.match(value.strip()) if isinstance(value, str) else None
    if match is None:
        return parse_hhmm(value)
    clock = match["clock"].strip()
    if clock.isdigit():  # '8 PM'
        clock += ":00"
    try:
        hours, minutes = divmod(parse_hhmm(clock), 60)
    except ValueError:
        raise _unreadable(value) from None
    if not 1 <= hours <= 12:
        raise ValueError(f"can't read time {value!r}; with AM/PM the hour must be 1 to 12")
    hours %= 12  # 12 AM is midnight, 12 PM is noon
    if match["half"].upper() == "P":
        hours += 12
    return hours * 60 + minutes


def fmt_hhmm(minutes) -> str:
    """330 -> '05:30'; 1470 -> '00:30+1'."""
    if minutes is None or (isinstance(minutes, float) and math.isnan(minutes)):
        return ""
    total = int(round(minutes))
    day, rem = divmod(total, 1440)
    text = f"{rem // 60:02d}:{rem % 60:02d}"
    if day > 0:
        text += f"+{day}"
    elif day < 0:
        text += f"{day}"
    return text


def to_timestamps(series: pd.Series, base_date: dt.date) -> pd.Series:
    """Minutes after midnight -> pandas Timestamps on the operating date (for charts)."""
    return pd.Timestamp(base_date) + pd.to_timedelta(series.astype(float), unit="min")
