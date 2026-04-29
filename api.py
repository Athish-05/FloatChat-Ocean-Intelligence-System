"""
api.py — FloatChat FastAPI Backend
===================================
Place this in the project root alongside apps/streamlit_app.py

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

The HTML frontend (frontend/) talks to this.
Streamlit can still run separately on port 8501.
"""

import sys
import json
import asyncio
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.engine.ocean_engine import execute_hybrid_workflow
from src.engine.ocean_map import build_ocean_map, VARIABLES

app = FastAPI(title="FloatChat API", version="1.0")

# ── CORS — allow the HTML frontend served from any origin ─────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve the frontend folder as static files ─────────────────────────────────
frontend_dir = ROOT_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:     str
    history:     list[dict] = []


class MapRequest(BaseModel):
    variable: str = "Temperature"


# ── CHAT ENDPOINT ─────────────────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Main chat endpoint. Runs the hybrid workflow and returns:
    {
        "answer":  str,
        "route":   str,   — SQL_ONLY | VECTOR_ONLY | HYBRID | PREDICTION
        "has_chart": bool
    }
    Chart data is returned separately via /api/chart if needed.
    """
    try:
        answer, chart_figure = await asyncio.to_thread(
            execute_hybrid_workflow,
            req.message,
            req.history,
        )

        # Detect route from answer content for badge display
        route = _detect_route(req.message)

        # Serialize chart if present
        chart_json = None
        if chart_figure is not None:
            chart_json = chart_figure.to_json()

        return JSONResponse({
            "answer":    answer,
            "route":     route,
            "chart":     chart_json,
        })

    except Exception as e:
        return JSONResponse(
            {"error": str(e), "answer": "Something went wrong. Please try again."},
            status_code=500
        )


def _detect_route(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["will", "predict", "forecast", "2026", "2027", "future"]):
        return "PREDICTION"
    if any(w in q for w in ["current", "right now", "suitable", "recommend", "where should"]):
        return "HYBRID"
    if any(w in q for w in ["temperature", "salinity", "oxygen", "chlorophyll",
                              "show", "plot", "chart", "trend"]):
        return "SQL_ONLY"
    return "VECTOR_ONLY"


# ── MAP ENDPOINT ──────────────────────────────────────────────────────────────

@app.get("/api/map/{variable}")
async def ocean_map(variable: str = "Temperature"):
    """Returns Plotly figure JSON for the ocean map."""
    if variable not in VARIABLES:
        variable = "Temperature"
    try:
        fig = await asyncio.to_thread(build_ocean_map, variable)
        return JSONResponse({"figure": fig.to_json()})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── HEALTH CHECK ──────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "FloatChat API"}


# ── MAP VALUES ENDPOINT — feeds the sidebar info cards ───────────────────────

VAR_COLS = {
    "Temperature":  "avg_temp_celsius",
    "Salinity":     "avg_salinity_psu",
    "Oxygen":       "avg_doxy_umol_kg",
    "Chlorophyll":  "avg_chla_mg_m3",
}

@app.get("/api/map-values")
async def map_values(variable: str = "Temperature"):
    """
    Returns latest depth-zone values for both regions for the info panel.
    Response: { arabian: {Surface, Epipelagic, Mesopelagic, Bathypelagic}, bob: {...} }
    """
    col = VAR_COLS.get(variable)
    if not col:
        return JSONResponse({"error": "Unknown variable"}, status_code=400)

    try:
        import sys
        from pathlib import Path
        ROOT_DIR = Path(__file__).resolve().parent
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        from src.engine.ocean_engine import run_sql

        query = f"""
            SELECT region_name, depth_zone, year, month, "{col}" AS value
            FROM argo_ocean_data
            WHERE (year, month) = (
                SELECT year, month FROM argo_ocean_data
                ORDER BY year DESC, month DESC LIMIT 1
            )
            AND "{col}" IS NOT NULL
            ORDER BY region_name, depth_zone;
        """
        df = await asyncio.to_thread(run_sql, query)

        result = {"arabian": {}, "bob": {}, "date_label": None}
        for _, row in df.iterrows():
            region = "arabian" if "Arabian" in row["region_name"] else "bob"
            result[region][row["depth_zone"]] = float(row["value"]) if row["value"] is not None else None
            if result["date_label"] is None and row.get("year") is not None and row.get("month") is not None:
                result["date_label"] = f'{int(row["year"]):04d}-{int(row["month"]):02d}-01'

        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── SUGGESTIONS ENDPOINT ──────────────────────────────────────────────────────

@app.get("/api/suggestions")
async def suggestions():
    return {"suggestions": [
        "Plot the temperature in each depth zone of Arabian Sea in June 2023",
        "What are the ideal conditions for fishing tuna in the Bay of Bengal?",
        "Show the surface temperature trend of Arabian Sea across all months of 2023",
        "What will the Arabian Sea surface temperature be in August 2026?",
        "Plot the salinity across all depth zones of Bay of Bengal in March 2024",
        "What causes algal blooms in the Arabian Sea?",
    ]}
