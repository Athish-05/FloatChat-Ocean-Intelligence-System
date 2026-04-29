# 🌊 FloatChat — Ocean Intelligence Assistant

An AI-powered chat system for querying real-time oceanographic data from the **Arabian Sea** and **Bay of Bengal**, combining SQL retrieval, semantic vector search, and ML-based forecasting with conformal prediction intervals.

---

## 🧠 What It Does

FloatChat answers natural language questions about ocean conditions and marine species by intelligently routing each query across three data pipelines:

| Route | Trigger | Example |
|---|---|---|
| **SQL_ONLY** | Data/chart requests | *"Plot the temperature in each depth zone of the Arabian Sea in June 2023"* |
| **VECTOR_ONLY** | Biology/ecology questions | *"What do Indian mackerel eat?"* |
| **HYBRID** | Species + current conditions | *"Is the current salinity suitable for tiger prawns?"* |
| **PREDICTION** | Future forecasting | *"What will the Arabian Sea surface temp be in August 2026?"* |

---

## 🏗️ Architecture

```
FloatChat/
├── api.py                    # FastAPI backend (REST + static serving)
├── apps/
│   └── streamlit_app.py      # Streamlit UI
├── frontend/                 # HTML/CSS/JS chat interface
├── src/
│   └── engine/
│       ├── ocean_engine.py   # Core hybrid workflow (SQL + Vector + ML)
│       ├── chart_engine.py   # Plotly chart auto-selection and rendering
│       ├── ocean_map.py      # Interactive ocean variable map
│       └── query_cache.py    # Response caching layer
│   └── ingestion/
│       ├── load_chunks.py    # Marine biology chunk loader
│       └── sql_neon_data_insertion.py  # Argo float data ingestion
├── train_conformal.py        # Conformal prediction model training
├── data/
│   ├── chunks_clean.json     # Vectorised marine biology knowledge base
│   └── models/               # Trained RidgeCV + conformal .pkl files
└── requirements.txt
```

---

## ⚙️ Core Components

### 1. Hybrid Query Engine (`ocean_engine.py`)
- **LLM Router**: Uses Groq (LLaMA-based) to classify each query into SQL, Vector, Hybrid, or Prediction routes
- **Vector Search**: Hybrid BM25 (30%) + Dense (70%) retrieval from Pinecone, filtered by species and chunk type (feeding, spawning, habitat, fishery, etc.)
- **SQL Generation**: LLM generates parameterised SQL against a PostgreSQL/Neon database of Argo float observations (2020–Feb 2026), covering 4 depth zones × 2 regions × 4 variables
- **Response Synthesis**: All retrieved context is passed to the LLM for a final grounded answer

### 2. ML Forecasting with Conformal Prediction (`train_conformal.py`)
- **Models**: RidgeCV trained per region × depth zone × variable (temperature, salinity)
- **Features**: Month sin/cos cyclical encoding, lag-1/lag-2/lag-12 features, 3-month rolling mean
- **Conformal Method**: CV+ (cross-conformal / Jackknife+) — provides distribution-free, statistically guaranteed prediction intervals at 90% coverage
- **Coverage guarantee**: `P(y_true ∈ [pred − q̂, pred + q̂]) ≥ 1 − α` on new test points
- Reference: Barber et al. 2021, *"Predictive Inference with the Jackknife+"*

### 3. Chart Engine (`chart_engine.py`)
Auto-selects the best chart type based on query semantics and data structure:
- Line, multiline, heatmap (depth × month), horizontal bar (depth profile), metric card, multi-variable subplot, depth compare

### 4. FastAPI Backend (`api.py`)
- `POST /api/chat` — main chat endpoint, returns answer + Plotly chart JSON
- `GET /api/map/{variable}` — ocean variable map (Temperature, Salinity, Oxygen, Chlorophyll)
- `GET /api/map-values` — latest depth-zone readings for sidebar info cards
- `GET /api/suggestions` — pre-built example queries

---

## 🗃️ Data Sources

- **Oceanographic data**: [Argo Float Programme](https://argo.ucsd.edu/) — autonomous profiling floats measuring temperature, salinity, dissolved oxygen, and chlorophyll-a
- **Marine biology knowledge base**: Custom chunked corpus on 12 commercially important species (hilsa, yellowfin tuna, sardine, mackerel, squid, lobster, etc.) across feeding, spawning, habitat, fishery, and lifecycle topics
- **Database**: PostgreSQL (Neon serverless), queried live via SQLAlchemy

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- PostgreSQL database (Neon or local)
- Pinecone account (vector index)
- Groq API key

### Installation

```bash
git clone https://github.com/Athish-05/floatchat.git
cd floatchat
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql://user:password@host/dbname
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX=your_index_name
GROQ_API_KEY=your_groq_key
```

### Run the FastAPI Backend

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000/app` for the HTML frontend.

### Run the Streamlit App (alternative UI)

```bash
streamlit run apps/streamlit_app.py
```

### Train / Retrain Forecasting Models

```bash
python train_conformal.py
```

Models are saved to `data/models/` as `.pkl` files (one base model + one conformal bundle per region × depth × variable).

---

## 📊 Example Queries

```
Plot the temperature in each depth zone of Arabian Sea in June 2023
What are the ideal conditions for fishing tuna in the Bay of Bengal?
Show the surface temperature trend of Arabian Sea across all months of 2023
What will the Arabian Sea surface temperature be in August 2026?
Plot the salinity across all depth zones of Bay of Bengal in March 2024
What causes algal blooms in the Arabian Sea?
Is the current salinity in the Arabian Sea suitable for tiger prawns?
```

---

## 🔬 Tech Stack

| Component | Technology |
|---|---|
| LLM / Router / Synthesis | Groq (LLaMA 3) |
| Vector DB | Pinecone |
| Sparse Retrieval | BM25 (rank-bm25) |
| Embeddings | HuggingFace Sentence Transformers |
| SQL Database | PostgreSQL via SQLAlchemy (Neon) |
| Forecasting | Scikit-learn RidgeCV + CV+ Conformal |
| Visualisation | Plotly |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit / HTML+CSS+JS |

---

## 📁 Model Artefacts

Each trained conformal bundle (`data/models/<region>_<depth>_<variable>_conformal.pkl`) contains:

```python
{
  'model':          RidgeCV,       # trained on full dataset
  'residuals':      np.ndarray,    # leave-one-out calibration residuals
  'q_hat':          float,         # conformal quantile (interval half-width)
  'alpha':          0.1,           # significance level (90% coverage)
  'cv_coverage':    float,         # empirical LOO coverage
  'n_calibration':  int,
  'test_coverage':  float,
  'test_mae':       float,
  'test_rmse':      float,
}
```

---

## ⚠️ Notes

- `.env` is excluded from this repository. You must supply your own API keys.
- The `venv/` directory and compiled `.pyc` files are excluded via `.gitignore`.
- Argo float data in the database currently covers **January 2020 – February 2026**. Queries outside this range will return an appropriate message.
- BGC variables (oxygen, chlorophyll) have fewer float observations; ML forecasting is currently limited to temperature and salinity.

---

## 📄 Licence

MIT