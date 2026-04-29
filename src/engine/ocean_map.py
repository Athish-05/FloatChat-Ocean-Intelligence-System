"""
Interactive Argo float map for FloatChat.

Uses Plotly scattergeo with real recent Argo profile positions from NOAA/OSMC
ERDDAP. Region shapes are offshore focus outlines only; float markers are real
profile positions, not synthetic points.
"""

from __future__ import annotations

import os
from io import StringIO
from pathlib import Path
from time import time
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()
_engine = create_engine(os.getenv("DATABASE_URL"))

ERDDAP_FLOATS_URL = "https://osmc.noaa.gov/erddap/tabledap/ArgoFloats.csv"
CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "argo_float_positions_cache.csv"
CACHE_MAX_AGE_SECONDS = 6 * 60 * 60

DEPTH_ORDER = ["Surface", "Epipelagic", "Mesopelagic", "Bathypelagic"]

REGION_LABELS = {
    "Arabian Sea": {"lat": 16.2, "lon": 64.8, "color": "#22d3ee"},
    "Bay of Bengal": {"lat": 16.1, "lon": 87.3, "color": "#10b981"},
}

SEA_FOCUS_RINGS = {
    "Arabian Sea": {
        "lat": [17.2, 20.4, 22.2, 22.6, 20.5, 16.8, 13.2, 11.4, 12.4, 15.1, 17.2],
        "lon": [58.8, 60.5, 64.3, 68.9, 72.0, 72.2, 68.9, 64.0, 59.8, 57.9, 58.8],
        "color": "#22d3ee",
    },
    "Bay of Bengal": {
        "lat": [17.4, 19.5, 20.3, 18.8, 15.8, 12.2, 9.6, 10.2, 13.5, 16.3, 17.4],
        "lon": [83.4, 86.2, 89.3, 91.4, 91.6, 90.0, 86.7, 83.2, 81.7, 82.2, 83.4],
        "color": "#10b981",
    },
}

VARIABLES = {
    "Temperature": {"col": "avg_temp_celsius", "unit": "°C"},
    "Salinity": {"col": "avg_salinity_psu", "unit": "PSU"},
    "Oxygen": {"col": "avg_doxy_umol_kg", "unit": "umol/kg"},
    "Chlorophyll": {"col": "avg_chla_mg_m3", "unit": "mg/m³"},
}


def fetch_latest_local_values() -> pd.DataFrame:
    query = """
        SELECT region_name, depth_zone, year, month,
               avg_temp_celsius, avg_salinity_psu,
               avg_doxy_umol_kg, avg_chla_mg_m3
        FROM argo_ocean_data
        WHERE (year, month) = (
            SELECT year, month
            FROM argo_ocean_data
            ORDER BY year DESC, month DESC
            LIMIT 1
        )
        ORDER BY region_name, depth_zone;
    """
    try:
        return pd.read_sql(query, _engine)
    except Exception as exc:
        print(f"[Map] Local aggregate fetch failed: {exc}")
        return pd.DataFrame()


def fetch_float_positions() -> pd.DataFrame:
    cached = read_float_cache()
    if cached is not None:
        return cached

    columns = [
        "platform_number",
        "cycle_number",
        "time",
        "latitude",
        "longitude",
        "position_qc",
        "profile_temp_qc",
        "profile_psal_qc",
    ]
    constraints = [
        "latitude>=3",
        "latitude<=31",
        "longitude>=42",
        "longitude<=104",
        "time>=now-365days",
        "position_qc=\"1\"",
        "distinct()",
    ]
    query = ",".join(columns) + "&" + "&".join(quote(item, safe=">=(),\"") for item in constraints)
    response = requests.get(f"{ERDDAP_FLOATS_URL}?{query}", timeout=12)
    response.raise_for_status()

    raw = pd.read_csv(StringIO(response.text))
    if raw.empty:
        return raw

    df = raw[pd.to_numeric(raw["latitude"], errors="coerce").notna()].copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["cycle_number"] = pd.to_numeric(df["cycle_number"], errors="coerce")
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    df = df.dropna(subset=["platform_number", "time", "latitude", "longitude"])
    df = df.sort_values(["platform_number", "time"])

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_PATH, index=False)
    return df


def read_float_cache() -> pd.DataFrame | None:
    if not CACHE_PATH.exists():
        return None
    if time() - CACHE_PATH.stat().st_mtime > CACHE_MAX_AGE_SECONDS:
        return None
    try:
        df = pd.read_csv(CACHE_PATH)
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
        return df.dropna(subset=["time", "latitude", "longitude"])
    except Exception:
        return None


def latest_per_float(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values("time").groupby("platform_number", as_index=False).tail(1)


def classify_region(lat: float, lon: float) -> str:
    if 54 <= lon <= 76 and 6 <= lat <= 26:
        return "Arabian Sea"
    if 78 <= lon <= 96 and 6 <= lat <= 23:
        return "Bay of Bengal"
    return "Indian Ocean"


def date_label(df: pd.DataFrame) -> str:
    if df.empty or "year" not in df or "month" not in df:
        return "Latest available month"
    year = int(df["year"].iloc[0])
    month = int(df["month"].iloc[0])
    return pd.Timestamp(year=year, month=month, day=1).strftime("%B %Y")


def region_value(df: pd.DataFrame, region: str, depth: str, column: str):
    if df.empty or "region_name" not in df:
        return None
    match = df[(df["region_name"] == region) & (df["depth_zone"] == depth)]
    if match.empty or pd.isna(match[column].iloc[0]):
        return None
    return float(match[column].iloc[0])


def region_average(df: pd.DataFrame, region: str, column: str):
    values = [region_value(df, region, depth, column) for depth in DEPTH_ORDER]
    values = [value for value in values if value is not None]
    return None if not values else sum(values) / len(values)


def build_region_hover(region: str, local_df: pd.DataFrame, variable: str) -> str:
    column = VARIABLES[variable]["col"]
    unit = VARIABLES[variable]["unit"]
    avg = region_average(local_df, region, column)
    avg_text = f"{avg:.2f} {unit}" if avg is not None else "N/A"
    rows = [
        f"<b>{region}</b>",
        f"<span style='color:#94a3b8'>Local aggregate: {date_label(local_df)}</span>",
        f"Average across depth zones: <b>{avg_text}</b>",
        "<span style='color:#475569'>------------------------------</span>",
    ]
    for depth in DEPTH_ORDER:
        value = region_value(local_df, region, depth, column)
        rows.append(f"{depth}: <b>{format_value(value, unit)}</b>")
    return "<br>".join(rows)


def format_value(value, unit: str) -> str:
    return "N/A" if value is None else f"{value:.3f} {unit}"


def add_sea_focus_rings(fig: go.Figure, local_df: pd.DataFrame, variable: str) -> None:
    for region, meta in SEA_FOCUS_RINGS.items():
        fig.add_trace(
            go.Scattergeo(
                lat=meta["lat"],
                lon=meta["lon"],
                mode="lines",
                line=dict(color=meta["color"], width=2.6, dash="dot"),
                hoverinfo="text",
                hovertext=build_region_hover(region, local_df, variable),
                hoverlabel=dict(
                    bgcolor="#071423",
                    bordercolor=meta["color"],
                    font=dict(color="#f8fafc", size=12),
                    align="left",
                ),
                name=f"{region} focus",
                showlegend=False,
            )
        )


def add_region_labels(fig: go.Figure, local_df: pd.DataFrame, variable: str) -> None:
    for region, meta in REGION_LABELS.items():
        fig.add_trace(
            go.Scattergeo(
                lat=[meta["lat"]],
                lon=[meta["lon"]],
                mode="text",
                text=[region],
                textposition="middle center",
                textfont=dict(color="#f8fafc", size=14, family="DM Sans"),
                hoverinfo="text",
                hovertext=build_region_hover(region, local_df, variable),
                hoverlabel=dict(bgcolor="#071423", bordercolor=meta["color"], font=dict(color="#f8fafc", size=12)),
                showlegend=False,
            )
        )


def add_float_markers(fig: go.Figure, floats_df: pd.DataFrame) -> None:
    if floats_df.empty:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Real-time Argo float positions unavailable right now",
            showarrow=False,
            font=dict(color="#cbd5e1", size=14),
            bgcolor="rgba(7,20,35,0.82)",
            bordercolor="rgba(148,163,184,0.2)",
            borderwidth=1,
            borderpad=10,
        )
        return

    points = floats_df.copy()
    points["region"] = points.apply(lambda row: classify_region(row["latitude"], row["longitude"]), axis=1)
    points["time_label"] = points["time"].dt.strftime("%d %b %Y %H:%M UTC")
    points = points[points["region"].isin(["Arabian Sea", "Bay of Bengal"])]
    if points.empty:
        return

    colors = {
        "Arabian Sea": "#facc15",
        "Bay of Bengal": "#fb7185",
    }

    for region, color in colors.items():
        group = points[points["region"] == region]
        if group.empty:
            continue
        fig.add_trace(
            go.Scattergeo(
                lon=group["longitude"].astype(float).tolist(),
                lat=group["latitude"].astype(float).tolist(),
                mode="markers",
                marker=dict(size=16, color=color, opacity=0.22, line=dict(width=0)),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scattergeo(
                lon=group["longitude"].astype(float).tolist(),
                lat=group["latitude"].astype(float).tolist(),
                mode="markers",
                marker=dict(size=7, color=color, opacity=0.95, symbol="circle", line=dict(color="#111827", width=0.7)),
                customdata=group[["platform_number", "cycle_number", "time_label", "region"]].astype(str).values.tolist(),
                hovertemplate=(
                    "<b>Float %{customdata[0]}</b><br>"
                    "Region: %{customdata[3]}<br>"
                    "Cycle: %{customdata[1]}<br>"
                    "Last profile: %{customdata[2]}"
                    "<extra></extra>"
                ),
                name=f"{region} profiles",
                showlegend=True,
            )
        )


def add_recent_tracks(fig: go.Figure, floats_df: pd.DataFrame) -> None:
    if floats_df.empty:
        return
    latest = latest_per_float(floats_df)
    selected_ids = latest.sort_values("time", ascending=False)["platform_number"].head(20).tolist()
    track_df = floats_df[floats_df["platform_number"].isin(selected_ids)]

    for _, group in track_df.groupby("platform_number"):
        group = group.sort_values("time").tail(8)
        if len(group) < 2:
            continue
        fig.add_trace(
            go.Scattergeo(
                lon=group["longitude"].astype(float).tolist(),
                lat=group["latitude"].astype(float).tolist(),
                mode="lines",
                line=dict(color="rgba(226,232,240,0.42)", width=1.6),
                hoverinfo="skip",
                showlegend=False,
            )
        )


def add_status_annotation(fig: go.Figure, floats_df: pd.DataFrame, local_df: pd.DataFrame) -> None:
    latest = latest_per_float(floats_df)
    if latest.empty:
        total = ar_count = bob_count = 0
        latest_profile = "Unavailable"
    else:
        regions = latest.apply(lambda row: classify_region(row["latitude"], row["longitude"]), axis=1)
        total = len(latest)
        ar_count = int((regions == "Arabian Sea").sum())
        bob_count = int((regions == "Bay of Bengal").sum())
        latest_profile = latest["time"].max().strftime("%d %b %Y")

    fig.add_annotation(
        x=0.015,
        y=0.035,
        xref="paper",
        yref="paper",
        align="left",
        text=(
            f"<b>Real Argo float positions</b><br>"
            f"{total} recent floats in view · latest profile {latest_profile}<br>"
            f"Arabian Sea {ar_count} · Bay of Bengal {bob_count}<br>"
            f"Local aggregate values: {date_label(local_df)}"
        ),
        showarrow=False,
        font=dict(color="#dbeafe", size=11),
        bgcolor="rgba(7,20,35,0.78)",
        bordercolor="rgba(148,163,184,0.18)",
        borderwidth=1,
        borderpad=8,
    )


def build_ocean_map(variable_name: str = "Temperature") -> go.Figure:
    variable_name = variable_name if variable_name in VARIABLES else "Temperature"
    local_df = fetch_latest_local_values()

    try:
        floats_df = fetch_float_positions()
    except Exception as exc:
        print(f"[Map] Float position fetch failed: {exc}")
        floats_df = pd.DataFrame()

    fig = go.Figure()
    add_sea_focus_rings(fig, local_df, variable_name)
    add_recent_tracks(fig, floats_df)
    add_float_markers(fig, floats_df)
    add_region_labels(fig, local_df, variable_name)
    add_status_annotation(fig, floats_df, local_df)

    fig.update_geos(
        projection_type="natural earth",
        center=dict(lat=13.2, lon=74.5),
        projection_scale=3.55,
        showland=True,
        landcolor="#1e2f43",
        showocean=True,
        oceancolor="#071423",
        showlakes=True,
        lakecolor="#071423",
        showcountries=True,
        countrycolor="#334155",
        countrywidth=0.55,
        showcoastlines=True,
        coastlinecolor="#64748b",
        coastlinewidth=0.85,
        lonaxis=dict(range=[42, 104], showgrid=False),
        lataxis=dict(range=[3, 31], showgrid=False),
        showframe=False,
        bgcolor="#071423",
    )

    fig.update_layout(
        meta={
            "date_label": date_label(local_df),
            "variable_name": variable_name,
            "unit": VARIABLES[variable_name]["unit"],
        },
        paper_bgcolor="#071423",
        plot_bgcolor="#071423",
        height=560,
        margin=dict(t=10, b=10, l=8, r=8),
        font=dict(color="#e2e8f0", family="DM Sans"),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=0.995,
            yanchor="top",
            bgcolor="rgba(7,20,35,0.78)",
            bordercolor="rgba(148,163,184,0.2)",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=11),
        ),
    )

    return fig
