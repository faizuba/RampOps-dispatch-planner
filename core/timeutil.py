"""Clock helpers. All times in RampOps are integer/float minutes after local
midnight of the operating day, so 05:30 is 330 and 00:30 the next morning is 1470."""

from __future__ import annotations

import datetime as dt
import math

import pandas as pd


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
        raise ValueError(f"can't read time {value!r}; use HH:MM")
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= minutes < 60) or hours < 0:
        raise ValueError(f"can't read time {value!r}; use HH:MM")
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


def to_timestamp(minutes, base_date: dt.date) -> pd.Timestamp:
    """Minutes after midnight -> pandas Timestamp on the operating date (for charts)."""
    return pd.Timestamp(base_date) + pd.to_timedelta(minutes, unit="min")


def to_timestamps(series: pd.Series, base_date: dt.date) -> pd.Series:
    return pd.Timestamp(base_date) + pd.to_timedelta(series.astype(float), unit="min")
