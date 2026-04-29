import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── COLUMN METADATA ───────────────────────────────────────────────────────────
UNITS = {
    "avg_temp_celsius":  "°C",
    "avg_salinity_psu":  "PSU",
    "avg_doxy_umol_kg":  "µmol/kg",
    "avg_chla_mg_m3":    "mg/m³",
}

FULL_NAMES = {
    "avg_temp_celsius":  "Temperature",
    "avg_salinity_psu":  "Salinity",
    "avg_doxy_umol_kg":  "Dissolved Oxygen",
    "avg_chla_mg_m3":    "Chlorophyll-a",
}

MONTH_NAMES = {
    1:"Jan", 2:"Feb", 3:"Mar", 4:"Apr", 5:"May", 6:"Jun",
    7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"
}

DEPTH_ORDER = ["Surface", "Epipelagic", "Mesopelagic", "Bathypelagic"]

COLORS = {
    "Arabian Sea":   "#0EA5E9",   # ocean blue
    "Bay of Bengal": "#10B981",   # teal green
    "Surface":       "#F59E0B",
    "Epipelagic":    "#3B82F6",
    "Mesopelagic":   "#8B5CF6",
    "Bathypelagic":  "#1E293B",
}

# ── KEYWORD DETECTION ─────────────────────────────────────────────────────────

VISUALIZATION_TRIGGERS = [
    "show", "plot", "chart", "graph", "visualize", "visualise",
    "display", "draw", "render", "trend", "compare visually"
]

def should_visualize(question: str) -> bool:
    """Returns True if the user wants a chart."""
    q = question.lower()
    return any(trigger in q for trigger in VISUALIZATION_TRIGGERS)


def detect_chart_type(question: str, df: pd.DataFrame) -> str:
    q = question.lower()
    has_depth = "depth_zone" in df.columns and df["depth_zone"].nunique() > 1
    has_months = "month" in df.columns and df["month"].nunique() > 3
    has_regions = "region_name" in df.columns and df["region_name"].nunique() > 1
    has_multi_year = "year" in df.columns and df["year"].nunique() > 1
    explicit_year_range = len(re.findall(r"\b20\d{2}\b", q)) >= 2 or "from 20" in q

    # Single value → metric card (clearest for single numbers)
    if len(df) == 1:
        return "metric"

    # ── Multi-variable (8 cols) — check FIRST before anything else ───────
    var_cols = [c for c in FULL_NAMES.keys() if c in df.columns]
    if len(var_cols) >= 2:
        return "multivar_line"

    # ── Heatmap: keyword OR depth × month structure (great for patterns) ───────────────────────
    if any(w in q for w in ["heatmap", "heat map", "pattern", "depth x month", "depth × month"]):
        return "heatmap"

    if has_regions and has_depth and ("month" not in df.columns or df["month"].nunique() <= 2):
        return "depth_compare"

    if explicit_year_range and has_depth and "month" in df.columns:
        return "line"

    if has_depth and has_months and not has_multi_year and not has_regions:
        return "heatmap"

    # Multiple depth zones, single/few time points → horizontal bar (very clear)
    if has_depth:
        if df["month"].nunique() <= 2 if "month" in df.columns else True:
            return "hbar"

    # Two regions across time → multiline comparison (good for comparison)
    if has_regions and ("month" in df.columns or "year" in df.columns):
        return "multiline"

    # Time series (many points) → line chart (shows trends)
    if has_months:
        return "line"
    if "year" in df.columns and df["year"].nunique() > 2:
        return "line"

    # Few data points with categories → bar chart (simple, clear)
    return "bar"

def build_multivar_line(df: pd.DataFrame, question: str) -> go.Figure:
    """
    Multi-variable line chart — one subplot per variable (temp, sal, O2, chla).
    Used when SQL returns all four numeric columns.
    Each variable gets its own Y axis so different units don't clash.
    """
    var_cols = [c for c in FULL_NAMES.keys() if c in df.columns]
    
    if not var_cols:
        return build_line_chart(df, question)  # fallback

    # Build time label
    df = df.sort_values(["year", "month"])
    df["x_label"] = df["month_label"] + " " + df["year"].astype(str)

    # If multiple depth zones, plot one line per depth per variable
    color_col = None
    if "depth_zone" in df.columns and df["depth_zone"].nunique() > 1:
        color_col = "depth_zone"

    n_vars = len(var_cols)
    fig    = make_subplots(
        rows=n_vars, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            f"{FULL_NAMES[c]} ({UNITS.get(c,'')})" for c in var_cols
        ]
    )

    for row_idx, col in enumerate(var_cols, start=1):
        if color_col:
            for depth_val in df[color_col].cat.categories:
                sub = df[df[color_col] == depth_val]
                if sub[col].isna().all():
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=sub["x_label"],
                        y=sub[col],
                        mode="lines+markers",
                        name=str(depth_val),
                        line=dict(color=COLORS.get(str(depth_val))),
                        showlegend=(row_idx == 1),  # legend only on first subplot
                        legendgroup=str(depth_val)
                    ),
                    row=row_idx, col=1
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=df["x_label"],
                    y=df[col],
                    mode="lines+markers",
                    name=FULL_NAMES[col],
                    line=dict(width=2.5),
                    showlegend=True
                ),
                row=row_idx, col=1
            )

    region = df["region_name"].iloc[0] if "region_name" in df.columns else ""
    fig.update_layout(
        height=220 * n_vars,
        title_text=f"Ocean Conditions — {region}",
        template="plotly_white",
        hovermode="x unified",
        legend_title_text="Depth Zone",
        margin=dict(t=60, b=40, l=60, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

# ── SQL RESULT → DATAFRAME ────────────────────────────────────────────────────

def parse_sql_to_df(sql_data: str) -> pd.DataFrame | None:
    """
    Converts raw SQL result string (tabular format from df.to_string()) into a clean DataFrame.
    Handles the standard column order: region_name, depth_zone, year, month, value(s)
    """
    try:
        # Remove truncation message if present
        sql_data = sql_data.split("\n[TRUNCATED")[0].strip()
        
        # Split into lines
        lines = sql_data.strip().split('\n')
        if len(lines) < 2:
            return None
        
        # First line is headers
        headers = [h.strip() for h in lines[0].split() if h.strip()]
        
        # Rest are data rows
        rows = []
        for line in lines[1:]:
            if line.strip() and not line.strip().startswith('['):  # Skip truncation or other non-data lines
                parts = line.split()
                if len(parts) == len(headers):
                    rows.append(parts)
                elif len(parts) == len(headers) + 1:
                    # Assume the first column has a space, merge first two
                    merged = [parts[0] + ' ' + parts[1]] + parts[2:]
                    if len(merged) == len(headers):
                        rows.append(merged)
                # Else skip invalid lines
        
        if not rows:
            return None
        
        df = pd.DataFrame(rows, columns=headers)
        
        # Detect number of columns and set appropriate columns
        n_cols = len(headers)
        
        if n_cols == 5:
            df.columns = ["region_name", "depth_zone", "year", "month", "value"]
            df["value_col"] = "value"
        elif n_cols == 6:
            df.columns = ["region_name", "depth_zone", "year", "month", "value1", "value2"]
        elif n_cols >= 8:
            # Assume it's the full columns
            expected_cols = ["region_name", "depth_zone", "year", "month", "avg_temp_celsius", "avg_salinity_psu", "avg_doxy_umol_kg", "avg_chla_mg_m3"]
            df.columns = expected_cols[:n_cols]
            # Convert value columns to numeric
            for col in ["avg_temp_celsius","avg_salinity_psu", "avg_doxy_umol_kg","avg_chla_mg_m3"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            # Generic, keep as is
            pass
        
        # Clean types
        for col in ["year", "month"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        if "value" in df.columns:
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
        
        # Add readable month labels
        if "month" in df.columns:
            df["month_label"] = df["month"].map(MONTH_NAMES)
        
        # Sort by depth zone properly
        if "depth_zone" in df.columns:
            df["depth_zone"] = pd.Categorical(
                df["depth_zone"], categories=DEPTH_ORDER, ordered=True
            )
            df = df.sort_values("depth_zone")
        
        return df
    
    except Exception as e:
        print(f"   [Chart] Could not parse SQL to DataFrame: {e}")
        return None


def detect_value_column(sql_query_hint: str, df: pd.DataFrame) -> str:
    """
    Figures out which column holds the actual data values.
    Checks the column names against known variable names.
    """
    for col in FULL_NAMES.keys():
        if col in df.columns:
            return col
    if "value" in df.columns:
        return "value"
    # Last numeric column as fallback
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    exclude      = ["year", "month"]
    candidates   = [c for c in numeric_cols if c not in exclude]
    return candidates[-1] if candidates else None


def detect_value_meta(question: str, val_col: str | None) -> tuple[str, str]:
    """Infer a friendly label and unit even when SQL aliases the measure as `value`."""
    if val_col in FULL_NAMES:
        return FULL_NAMES[val_col], UNITS.get(val_col, "")

    q = question.lower()
    keyword_map = [
        ("avg_temp_celsius", ["temperature", "temp"]),
        ("avg_salinity_psu", ["salinity"]),
        ("avg_doxy_umol_kg", ["oxygen", "dissolved oxygen", "o2"]),
        ("avg_chla_mg_m3", ["chlorophyll", "chla"]),
    ]
    for source_col, keywords in keyword_map:
        if any(keyword in q for keyword in keywords):
            return FULL_NAMES[source_col], UNITS.get(source_col, "")

    return FULL_NAMES.get(val_col, val_col or "Value"), UNITS.get(val_col, "")


def normalize_chart_df(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce SQL result frames into chart-friendly types and ordering."""
    df = df.copy()

    for col in ["year", "month"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["value", *FULL_NAMES.keys()]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "month" in df.columns:
        df["month_label"] = df["month"].map(MONTH_NAMES)

    if "depth_zone" in df.columns:
        df["depth_zone"] = pd.Categorical(
            df["depth_zone"], categories=DEPTH_ORDER, ordered=True
        )
        df = df.sort_values("depth_zone")

    if {"year", "month"}.issubset(df.columns):
        sort_cols = ["year", "month"]
        if "depth_zone" in df.columns:
            sort_cols.append("depth_zone")
        df = df.sort_values(sort_cols)

    return df


# ── CHART BUILDERS ────────────────────────────────────────────────────────────

def build_metric_card(df: pd.DataFrame, question: str) -> go.Figure:
    """Single value — big number display."""
    val_col  = detect_value_column("", df)
    value    = df[val_col].iloc[0] if val_col else "N/A"
    label, unit = detect_value_meta(question, val_col)

    region   = df["region_name"].iloc[0] if "region_name" in df.columns else ""
    depth    = df["depth_zone"].iloc[0]  if "depth_zone"  in df.columns else ""
    year     = int(df["year"].iloc[0])   if "year"        in df.columns else ""
    month    = MONTH_NAMES.get(int(df["month"].iloc[0]), "") if "month" in df.columns else ""

    fig = go.Figure(go.Indicator(
        mode  = "number",
        value = float(value) if value != "N/A" else 0,
        number = {"suffix": f" {unit}", "font": {"size": 56, "color": "#0EA5E9", "family": "DM Sans, sans-serif"}},
        title  = {"text": f"<b>{label}</b><br><span style='font-size:0.75em;color:#94a3b8'>"
                           f"{region} • {depth} • {month} {year}</span>",
                  "font": {"size": 14, "color": "#e2f4ff", "family": "DM Sans, sans-serif"}}
    ))
    fig.update_layout(
        height=300,
        margin=dict(t=80, b=30, l=30, r=30),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)"
    )
    return fig


def build_line_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Time series — temperature/salinity over months or years."""
    val_col   = detect_value_column("", df)
    var_label, unit = detect_value_meta(question, val_col)

    # X axis: prefer month label, else year
    if "month" in df.columns and df["month"].nunique() > 1:
        df = df.sort_values(["year", "month"])
        df["x_label"] = df["month_label"] + " " + df["year"].astype(str)
        x_col = "x_label"
    else:
        df = df.sort_values("year")
        x_col = "year"

    color_col = None
    if "region_name" in df.columns and df["region_name"].nunique() > 1:
        color_col = "region_name"
    elif "depth_zone" in df.columns and df["depth_zone"].nunique() > 1:
        color_col = "depth_zone"

    fig = px.line(
        df, x=x_col, y=val_col,
        color=color_col,
        markers=True,
        color_discrete_map=COLORS,
        labels={val_col: f"{var_label} ({unit})", x_col: ""},
        title=f"<b>{var_label} ({unit}) Over Time</b>",
        template="plotly_dark"
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.update_layout(
        height=420,
        legend_title_text="",
        hovermode="x unified",
        margin=dict(t=60, b=50, l=70, r=20),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title_font=dict(size=16, color="#0EA5E9"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True, zeroline=False)
    )
    return fig


def build_bar_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Comparison bar chart — regions or depths side by side."""
    val_col   = detect_value_column("", df)
    var_label, unit = detect_value_meta(question, val_col)

    # Group label
    if "region_name" in df.columns and df["region_name"].nunique() > 1:
        x_col     = "region_name"
        color_col = "region_name"
    elif "depth_zone" in df.columns and df["depth_zone"].nunique() > 1:
        x_col     = "depth_zone"
        color_col = "depth_zone"
    else:
        x_col     = df.columns[0]
        color_col = None

    fig = px.bar(
        df, x=x_col, y=val_col,
        color=color_col,
        color_discrete_map=COLORS,
        text=df[val_col].round(2).astype(str) + f" {unit}",
        labels={val_col: f"{var_label} ({unit})", x_col: ""},
        title=f"{var_label} by {x_col.replace('_', ' ').title()}",
        template="plotly_dark"
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#e2f4ff", size=12))
    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(t=60, b=50, l=70, r=20),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title_font=dict(size=16, color="#0EA5E9"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True)
    )
    return fig


def build_depth_compare_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Grouped bars comparing regions within each depth zone for a single/latest period."""
    val_col = detect_value_column("", df)
    var_label, unit = detect_value_meta(question, val_col)

    df = df.copy()
    df["depth_zone"] = pd.Categorical(df["depth_zone"], categories=DEPTH_ORDER, ordered=True)
    df = df.sort_values(["depth_zone", "region_name"])

    fig = px.bar(
        df,
        x="depth_zone",
        y=val_col,
        color="region_name",
        barmode="group",
        color_discrete_map=COLORS,
        labels={val_col: f"{var_label} ({unit})", "depth_zone": "Depth Zone", "region_name": "Region"},
        title=f"{var_label} by Depth Zone",
        template="plotly_dark",
        text=df[val_col].round(2).astype(str) + f" {unit}"
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color="#e2f4ff", size=11),
        marker_line_color="rgba(255,255,255,0.12)",
        marker_line_width=1,
    )
    fig.update_layout(
        height=420,
        legend_title_text="",
        margin=dict(t=62, b=56, l=70, r=24),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title_font=dict(size=16, color="#0EA5E9"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.08)", showgrid=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True, zeroline=False)
    )
    return fig


def build_hbar_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Vertical bar chart for depth zones - shows temperature/property gradient clearly."""
    val_col   = detect_value_column("", df)
    unit      = UNITS.get(val_col, "")
    var_label = FULL_NAMES.get(val_col, val_col or "Value")

    # Keep depth zone order: Surface → Deep
    df["depth_zone"] = pd.Categorical(df["depth_zone"], categories=DEPTH_ORDER, ordered=True)
    df = df.sort_values("depth_zone")

    fig = px.bar(
        df, x="depth_zone", y=val_col,
        color="depth_zone",
        color_discrete_map=COLORS,
        text=df[val_col].round(2).astype(str) + f" {unit}",
        labels={val_col: f"{var_label} ({unit})", "depth_zone": "Depth Zone"},
        title=f"<b>{var_label} Gradient by Depth Zone</b>",
        template="plotly_dark"
    )
    fig.update_traces(
        textposition="outside", 
        textfont=dict(color="#0EA5E9", size=13, family="DM Sans, sans-serif"),
        hovertemplate="<b>%{x}</b><br>" + var_label + ": %{y:.2f} " + unit + "<extra></extra>"
    )
    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(t=70, b=60, l=70, r=30),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title_font=dict(size=18, color="#0EA5E9"),
        xaxis=dict(
            title="Depth Zone",
            title_font=dict(size=14, color="#e2f4ff"),
            gridcolor="rgba(148,163,184,0.1)", 
            showgrid=False,
            tickfont=dict(size=12)
        ),
        yaxis=dict(
            title=f"{var_label} ({unit})",
            title_font=dict(size=14, color="#e2f4ff"),
            gridcolor="rgba(148,163,184,0.1)", 
            showgrid=True,
            tickfont=dict(size=12)
        )
    )
    return fig


def build_depth_profile_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Depth profile chart that reads like an ocean section, not random bars."""
    val_col   = detect_value_column("", df)
    var_label, unit = detect_value_meta(question, val_col)

    df = df.copy()
    df["depth_zone"] = pd.Categorical(df["depth_zone"], categories=DEPTH_ORDER, ordered=True)
    df = df.sort_values("depth_zone")

    depth_midpoints = {
        "Surface": 5,
        "Epipelagic": 100,
        "Mesopelagic": 500,
        "Bathypelagic": 2000,
    }
    depth_ranges = {
        "Surface": (0, 20),
        "Epipelagic": (20, 200),
        "Mesopelagic": (200, 1000),
        "Bathypelagic": (1000, 4000),
    }

    plot_df = df.dropna(subset=[val_col]).copy()
    plot_df["depth_m"] = plot_df["depth_zone"].astype(str).map(depth_midpoints)
    plot_df["zone_label"] = plot_df["depth_zone"].astype(str).map(
        lambda zone: f"{zone} ({depth_ranges[zone][0]}-{depth_ranges[zone][1]} m)"
    )

    x_min = float(plot_df[val_col].min())
    x_max = float(plot_df[val_col].max())
    x_span = max(x_max - x_min, 1.0)

    fig = go.Figure()

    for zone in DEPTH_ORDER:
        if zone not in depth_ranges:
            continue
        top, bottom = depth_ranges[zone]
        fig.add_hrect(
            y0=top,
            y1=bottom,
            fillcolor=COLORS.get(zone, "#334155"),
            opacity=0.08,
            line_width=0,
            layer="below",
        )

    fig.add_trace(go.Bar(
        x=plot_df[val_col],
        y=plot_df["depth_m"],
        orientation="h",
        width=[18, 120, 450, 800][:len(plot_df)],
        marker=dict(
            color=[COLORS.get(str(zone), "#38BDF8") for zone in plot_df["depth_zone"]],
            opacity=0.26,
            line=dict(color="rgba(255,255,255,0.18)", width=1),
        ),
        hoverinfo="skip",
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=plot_df[val_col],
        y=plot_df["depth_m"],
        mode="lines+markers+text",
        text=[f"{v:.2f} {unit}".strip() for v in plot_df[val_col]],
        textposition="middle right",
        line=dict(color="#38BDF8", width=4, shape="spline"),
        marker=dict(
            size=16,
            color=[COLORS.get(str(zone), "#38BDF8") for zone in plot_df["depth_zone"]],
            line=dict(color="#E0F2FE", width=2),
        ),
        customdata=plot_df[["zone_label"]],
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            + var_label + ": %{x:.2f} " + unit + "<br>"
            + "Representative depth: %{y:.0f} m<extra></extra>"
        ),
        showlegend=False,
    ))

    region = ""
    if "region_name" in plot_df.columns and plot_df["region_name"].nunique() == 1:
        region = plot_df["region_name"].iloc[0]

    period = ""
    if {"month", "year"}.issubset(plot_df.columns):
        month_vals = plot_df["month"].dropna()
        year_vals = plot_df["year"].dropna()
        if not month_vals.empty and not year_vals.empty:
            period = f"{MONTH_NAMES.get(int(month_vals.iloc[0]), '')} {int(year_vals.iloc[0])}".strip()

    title_bits = [bit for bit in [region, period] if bit]
    title_suffix = ""
    if title_bits:
        title_suffix = "<br><span style='font-size:0.72em;color:#94a3b8'>" + " • ".join(title_bits) + "</span>"

    visible_zones = plot_df["depth_zone"].astype(str).tolist()
    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(t=78, b=55, l=85, r=150),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title=dict(
            text=f"<b>{var_label} Profile by Depth Zone</b>{title_suffix}",
            font=dict(size=18, color="#0EA5E9"),
        ),
        xaxis=dict(
            title=f"{var_label} ({unit})",
            title_font=dict(size=14, color="#e2f4ff"),
            gridcolor="rgba(148,163,184,0.14)",
            zeroline=False,
            tickfont=dict(size=12),
            range=[x_min - (x_span * 0.08), x_max + (x_span * 0.22)],
        ),
        yaxis=dict(
            title="Depth (m)",
            title_font=dict(size=14, color="#e2f4ff"),
            gridcolor="rgba(148,163,184,0.1)",
            showgrid=True,
            tickfont=dict(size=12),
            autorange="reversed",
            tickvals=[depth_midpoints[zone] for zone in DEPTH_ORDER if zone in visible_zones],
            ticktext=[zone for zone in DEPTH_ORDER if zone in visible_zones],
        ),
        bargap=0.55,
    )
    return fig


def build_multiline_chart(df: pd.DataFrame, question: str) -> go.Figure:
    """Two regions on same chart for direct comparison over time."""
    val_col   = detect_value_column("", df)
    var_label, unit = detect_value_meta(question, val_col)

    df = df.sort_values(["region_name", "year", "month"])
    df["x_label"] = df["month_label"] + " " + df["year"].astype(str)

    fig = px.line(
        df, x="x_label", y=val_col,
        color="region_name",
        markers=True,
        color_discrete_map=COLORS,
        labels={val_col: f"{var_label} ({unit})", "x_label": ""},
        title=f"{var_label} — Arabian Sea vs Bay of Bengal",
        template="plotly_dark"
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.update_layout(
        height=420,
        legend_title_text="",
        hovermode="x unified",
        margin=dict(t=60, b=50, l=70, r=20),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=13, color="#e2f4ff"),
        title_font=dict(size=16, color="#0EA5E9"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", showgrid=True, zeroline=False)
    )
    return fig


def build_heatmap(df: pd.DataFrame, question: str) -> go.Figure:
    """Depth × month heatmap — shows seasonal + vertical structure."""
    val_col   = detect_value_column("", df)
    unit      = UNITS.get(val_col, "")
    var_label = FULL_NAMES.get(val_col, val_col or "Value")

    pivot = df.pivot_table(
        index="depth_zone", columns="month_label",
        values=val_col, aggfunc="mean"
    )

    # Reorder depth zones surface → bottom
    pivot = pivot.reindex([d for d in DEPTH_ORDER if d in pivot.index])

    # Reorder months
    month_order = [MONTH_NAMES[i] for i in range(1, 13) if MONTH_NAMES[i] in pivot.columns]
    pivot       = pivot[month_order]

    fig = px.imshow(
        pivot,
        color_continuous_scale="Viridis",
        labels={"color": f"{var_label} ({unit})"},
        title=f"{var_label} — Depth × Month Pattern",
        template="plotly_dark",
        aspect="auto"
    )
    fig.update_layout(
        height=400,
        margin=dict(t=60, b=50, l=140, r=80),
        paper_bgcolor="rgba(10,22,40,0.8)",
        plot_bgcolor="rgba(15,30,50,0.5)",
        font=dict(family="DM Sans, sans-serif", size=12, color="#e2f4ff"),
        title_font=dict(size=16, color="#0EA5E9"),
        coloraxis_colorbar=dict(title=unit, tickfont=dict(color="#e2f4ff", size=11))
    )
    return fig


# ── MAIN ENTRY POINT ──────────────────────────────────────────────────────────

def build_chart(data, question: str) -> go.Figure | None:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = parse_sql_to_df(data)
    if df is None or len(df) == 0:
        print("   [Chart] No data to chart.")
        return None

    df = normalize_chart_df(df)

    val_col    = detect_value_column("", df)
    chart_type = detect_chart_type(question, df)
    print(f"   [Chart] Type: {chart_type} | Rows: {len(df)} | Cols: {list(df.columns)}")

    try:
        if chart_type == "metric":
            return build_metric_card(df, question)
        elif chart_type == "line":
            return build_line_chart(df, question)
        elif chart_type == "bar":
            return build_bar_chart(df, question)
        elif chart_type == "depth_compare":
            return build_depth_compare_chart(df, question)
        elif chart_type == "hbar":
            return build_depth_profile_chart(df, question)
        elif chart_type == "multiline":
            return build_multiline_chart(df, question)
        elif chart_type == "heatmap":
            return build_heatmap(df, question)
        elif chart_type == "multivar_line":          # ← ADD THIS
            return build_multivar_line(df, question)
        else:
            return build_bar_chart(df, question)
    except Exception as e:
        print(f"   [Chart] Build failed: {e}")
        return None
