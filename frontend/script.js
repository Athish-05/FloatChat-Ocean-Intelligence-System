/* ═══════════════════════════════════════════════════════════════
   FloatChat — script.js  (v2)
   All 9 fixes applied
   ═══════════════════════════════════════════════════════════════ */

const API = "http://localhost:8000/api";

/* ── UNITS for map info panel ────────────────────────────────── */
const VAR_META = {
  Temperature:  { col: "avg_temp_celsius",  unit: "°C",      label: "Temperature" },
  Salinity:     { col: "avg_salinity_psu",  unit: " PSU",    label: "Salinity" },
  Oxygen:       { col: "avg_doxy_umol_kg",  unit: " µmol/kg",label: "Oxygen" },
  Chlorophyll:  { col: "avg_chla_mg_m3",    unit: " mg/m³",  label: "Chlorophyll-a" },
};

const DEPTH_ORDER = ["Surface", "Epipelagic", "Mesopelagic", "Bathypelagic"];
const MAP_LAYER_COPY = {
  Temperature: {
    caption: "Recent real Argo float profile positions with local temperature aggregates on region hover",
    legend: "Colored dots are real recent Argo float positions"
  },
  Salinity: {
    caption: "Recent real Argo float profile positions with local salinity aggregates on region hover",
    legend: "Colored dots are real recent Argo float positions"
  },
  Oxygen: {
    caption: "Recent real Argo float profile positions with local oxygen aggregates on region hover",
    legend: "Colored dots are real recent Argo float positions"
  },
  Chlorophyll: {
    caption: "Recent real Argo float profile positions with local chlorophyll aggregates on region hover",
    legend: "Colored dots are real recent Argo float positions"
  }
};

/* ════════════════════════════════════════════════════════════════
   LANDING PARTICLES
   ════════════════════════════════════════════════════════════════ */

(function initLandingParticles() {
  const canvas = document.getElementById("particle-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dots = [];
  const N = 60;
  function rand(a,b){ return Math.random()*(b-a)+a; }
  function resize(){ canvas.width=canvas.clientWidth; canvas.height=canvas.clientHeight; }
  function makeDot(){ return {x:rand(0,canvas.width),y:rand(0,canvas.height),r:rand(0.6,2.0),vx:rand(-0.04,0.04),vy:rand(-0.07,-0.015),alpha:rand(0.14,0.5)}; }
  function seed(){ dots.length=0; for(let i=0;i<N;i++) dots.push(makeDot()); }
  function tick(d){ d.x+=d.vx; d.y+=d.vy; if(d.y<-8){d.y=canvas.height+8;d.x=rand(0,canvas.width);} if(d.x<-12)d.x=canvas.width+12; if(d.x>canvas.width+12)d.x=-12; }
  function draw(d){ ctx.beginPath();ctx.arc(d.x,d.y,d.r,0,Math.PI*2);ctx.fillStyle=`rgba(120,226,255,${d.alpha})`;ctx.shadowColor="rgba(56,189,248,0.5)";ctx.shadowBlur=7;ctx.fill(); }
  function render(){ ctx.clearRect(0,0,canvas.width,canvas.height);dots.forEach(d=>{tick(d);draw(d);});requestAnimationFrame(render); }
  resize();seed();render();
  window.addEventListener("resize",()=>{resize();seed();});
  async function loadMap(variable) {
    if (variable === currentMapVar) return;
    currentMapVar = variable;

    const varLabel = document.getElementById("info-var-label");
    if (varLabel) varLabel.textContent = VAR_META[variable]?.label || variable;

    updateMapSummary(variable);
    resetMapHoverState(variable);

    if (mapDataCache[variable]) {
      updateInfoCards(variable, mapDataCache[variable]);
    } else {
      resetInfoCards();
    }

    const loadingEl = document.getElementById("map-loading");
    const plotEl = document.getElementById("map-plot");
    if (!loadingEl || !plotEl) return;

    loadingEl.classList.remove("hidden");

    try {
      const res = await fetch(`${API}/map/${variable}`);
      const data = await res.json();
      loadingEl.classList.add("hidden");

      if (data.figure) {
        const parsed = JSON.parse(data.figure);
        applyMapDateLabel(parsed.layout);

        Plotly.react(
          "map-plot",
          parsed.data,
          {
            ...parsed.layout,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            title: undefined,
            margin: { t: 10, b: 10, l: 10, r: 10 },
            height: undefined,
          },
          { responsive: true, displayModeBar: false }
        );

        bindMapInteractions(plotEl, variable);
        fetchMapValues(variable);
      }
    } catch (err) {
      loadingEl.classList.add("hidden");
      plotEl.innerHTML = `<div style="padding:40px;color:#94a3b8;text-align:center">Map unavailable - check API connection on port 8000</div>`;
    }
  }

  async function fetchMapValues(variable) {
    const col = VAR_META[variable]?.col;
    const unit = VAR_META[variable]?.unit || "";
    if (!col) return;

    try {
      const res = await fetch(`${API}/map-values?variable=${encodeURIComponent(variable)}`);
      if (!res.ok) return;
      const data = await res.json();
      mapDataCache[variable] = { ...data, unit: normalizeUnit(unit) };
      updateInfoCards(variable, mapDataCache[variable]);
    } catch (_) {}
  }

  function updateInfoCards(variable, data) {
    const unit = normalizeUnit(data.unit || VAR_META[variable]?.unit || "");
    const depths = ["surface", "epi", "meso", "bathy"];

    updateMapSummary(variable, data);
    updateSpotlightCard(variable, data);

    DEPTH_ORDER.forEach((depthName, index) => {
      const arabianEl = document.getElementById(`ar-${depths[index]}`);
      const bobEl = document.getElementById(`bob-${depths[index]}`);

      if (arabianEl) {
        arabianEl.textContent = data.arabian?.[depthName] != null
          ? `${Number(data.arabian[depthName]).toFixed(3)}${unit}`
          : "--";
      }

      if (bobEl) {
        bobEl.textContent = data.bob?.[depthName] != null
          ? `${Number(data.bob[depthName]).toFixed(3)}${unit}`
          : "--";
      }
    });

    const dateNode = document.getElementById("map-date-label");
    if (dateNode && data.date_label) dateNode.textContent = `Latest: ${formatMapDateLabel(data.date_label)}`;
  }

  function resetInfoCards() {
    ["ar", "bob"].forEach(prefix => {
      ["surface", "epi", "meso", "bathy"].forEach(depth => {
        const el = document.getElementById(`${prefix}-${depth}`);
        if (el) el.textContent = "--";
      });
    });
  }

  function updateMapSummary(variable, data = null) {
    const activeLayer = document.getElementById("map-active-layer");
    const activeCaption = document.getElementById("map-active-caption");
    const latestWindow = document.getElementById("map-latest-window");
    const latestCaption = document.getElementById("map-latest-caption");
    const rangeValue = document.getElementById("map-range-value");
    const rangeCaption = document.getElementById("map-range-caption");
    const legendScale = document.getElementById("map-legend-scale");
    const copy = MAP_LAYER_COPY[variable] || {};

    if (activeLayer) activeLayer.textContent = VAR_META[variable]?.label || variable;
    if (activeCaption) activeCaption.textContent = copy.caption || "Layer summary";
    if (legendScale) legendScale.textContent = copy.legend || "Color intensity follows the selected variable";

    if (!data) {
      if (latestWindow) latestWindow.textContent = "Awaiting data";
      if (latestCaption) latestCaption.textContent = "Depth-resolved monthly aggregate from Argo observations";
      if (rangeValue) rangeValue.textContent = "--";
      if (rangeCaption) rangeCaption.textContent = "Hover a glowing station or region boundary to inspect values";
      return;
    }

    const unit = normalizeUnit(data.unit || VAR_META[variable]?.unit || "");
    const values = [
      ...DEPTH_ORDER.map(depth => Number(data.arabian?.[depth])).filter(Number.isFinite),
      ...DEPTH_ORDER.map(depth => Number(data.bob?.[depth])).filter(Number.isFinite)
    ];

    if (latestWindow) latestWindow.textContent = data.date_label ? formatMapDateLabel(data.date_label) : "Latest available month";
    if (latestCaption) latestCaption.textContent = "Monthly aggregate blended from four depth-zone snapshots";

    if (!values.length) {
      if (rangeValue) rangeValue.textContent = "--";
      if (rangeCaption) rangeCaption.textContent = "No values available for this variable yet";
      return;
    }

    const min = Math.min(...values);
    const max = Math.max(...values);
    const spread = max - min;

    if (rangeValue) rangeValue.textContent = `${formatNumber(min)} to ${formatNumber(max)}${unit}`;
    if (rangeCaption) rangeCaption.textContent = `Observed spread: ${formatNumber(spread)}${unit} across Arabian Sea and Bay of Bengal`;
  }

  function updateSpotlightCard(variable, data) {
    const spotlightRegion = document.getElementById("spotlight-region");
    const spotlightValue = document.getElementById("spotlight-value");
    const spotlightMeta = document.getElementById("spotlight-meta");
    if (!spotlightRegion || !spotlightValue || !spotlightMeta) return;

    const unit = normalizeUnit(data.unit || VAR_META[variable]?.unit || "");
    const candidates = [];

    [["Arabian Sea", data.arabian], ["Bay of Bengal", data.bob]].forEach(([region, regionData]) => {
      DEPTH_ORDER.forEach(depth => {
        const value = Number(regionData?.[depth]);
        if (Number.isFinite(value)) candidates.push({ region, depth, value });
      });
    });

    if (!candidates.length) {
      spotlightRegion.textContent = "No data";
      spotlightValue.textContent = "--";
      spotlightMeta.textContent = "The sidebar will pin the strongest signal in the selected layer.";
      return;
    }

    const preferred = variable === "Oxygen"
      ? candidates.reduce((best, item) => item.value < best.value ? item : best)
      : candidates.reduce((best, item) => item.value > best.value ? item : best);

    spotlightRegion.textContent = preferred.region;
    spotlightValue.textContent = `${formatNumber(preferred.value)}${unit}`;
    spotlightMeta.textContent = `${preferred.depth} shows the strongest ${VAR_META[variable]?.label?.toLowerCase() || variable.toLowerCase()} signal in the latest monthly snapshot.`;
  }

  function bindMapInteractions(plotEl, variable) {
    if (!plotEl?.on) return;

    plotEl.removeAllListeners?.("plotly_hover");
    plotEl.removeAllListeners?.("plotly_unhover");

    plotEl.on("plotly_hover", event => {
      const point = event?.points?.[0];
      if (!point) return;
      const traceMeta = point.data?.meta || {};
      const pointMeta = Array.isArray(point.customdata) ? point.customdata : [];
      const region = traceMeta.region || pointMeta[0];
      const depth = pointMeta[1] || traceMeta.depth || null;
      const value = pointMeta[2] ?? point.z ?? null;
      setMapHoverState({ variable, region, depth, value });
    });

    plotEl.on("plotly_unhover", () => resetMapHoverState(variable));
  }

  function setMapHoverState({ variable, region, depth, value }) {
    const hoverRegion = document.getElementById("map-hover-region");
    const hoverValue = document.getElementById("map-hover-value");
    const hoverMeta = document.getElementById("map-hover-meta");
    const unit = normalizeUnit(VAR_META[variable]?.unit || "");

    if (hoverRegion) hoverRegion.textContent = region || "Open ocean";
    if (hoverValue) hoverValue.textContent = Number.isFinite(Number(value)) ? `${formatNumber(value)}${unit}` : "--";
    if (hoverMeta) {
      hoverMeta.textContent = depth
        ? `${depth} depth signal for ${VAR_META[variable]?.label || variable}.`
        : "Region boundary highlighting the monitored sea.";
    }
  }

  function resetMapHoverState(variable) {
    const label = VAR_META[variable]?.label || variable;
    const hoverRegion = document.getElementById("map-hover-region");
    const hoverValue = document.getElementById("map-hover-value");
    const hoverMeta = document.getElementById("map-hover-meta");

    if (hoverRegion) hoverRegion.textContent = "Hover over a sea";
    if (hoverValue) hoverValue.textContent = "--";
    if (hoverMeta) hoverMeta.textContent = `Move across the map to inspect ${label.toLowerCase()} values by depth zone.`;
  }

  function applyMapDateLabel(layout) {
    const dateNode = document.getElementById("map-date-label");
    if (!dateNode) return;

    const fromMeta = layout?.meta?.date_label;
    if (fromMeta) {
      dateNode.textContent = `Latest: ${formatMapDateLabel(fromMeta)}`;
      return;
    }

    const titleText = layout?.title?.text || "";
    const match = String(titleText).match(/Latest:\s*([^<]+)/i);
    if (match) dateNode.textContent = `Latest: ${match[1].trim()}`;
  }

  function normalizeUnit(unit) {
    return String(unit || "")
      .replace(/Â/g, "")
      .replace(/µ/g, "u")
      .trimStart();
  }

  function formatMapDateLabel(value) {
    const parsed = new Date(value);
    if (Number.isNaN(parsed.getTime())) return String(value || "Latest available month");
    return parsed.toLocaleDateString(undefined, { month: "long", year: "numeric" });
  }

})();

/* Clean Ocean Map controller. This replaces the older scoped map handlers above. */
(function initOceanMapController() {
  const mapTab = document.getElementById("tab-map");
  const chatTab = document.getElementById("tab-chat");
  const panelMap = document.getElementById("panel-map");
  const panelChat = document.getElementById("panel-chat");
  const plotEl = document.getElementById("map-plot");
  if (!mapTab || !panelMap || !plotEl) return;

  let activeVariable = null;
  const cache = {};

  const load = async variable => {
    activeVariable = variable;
    setActiveVariableButton(variable);
    updateMapShell(variable);
    resetMapValues();

    const loadingEl = document.getElementById("map-loading");
    loadingEl?.classList.remove("hidden");

    try {
      const response = await fetch(`${API}/map/${encodeURIComponent(variable)}?t=${Date.now()}`);
      const payload = await response.json();
      if (!response.ok || payload.error) {
        throw new Error(payload.error || `API returned ${response.status}`);
      }
      const figure = JSON.parse(payload.figure);
      updateMapDate(figure.layout);

      await Plotly.react(
        plotEl,
        figure.data,
        {
          ...figure.layout,
          paper_bgcolor: "transparent",
          plot_bgcolor: "transparent",
          title: undefined,
          margin: { t: 10, b: 10, l: 10, r: 10 },
          autosize: true,
          height: undefined
        },
        { responsive: true, displayModeBar: false }
      );

      bindHover(variable);
      await loadValues(variable);
    } catch (error) {
      plotEl.innerHTML = `<div style="padding:40px;color:#94a3b8;text-align:center">Map unavailable - ${escapeHtml(error.message || "check API connection")}</div>`;
    } finally {
      loadingEl?.classList.add("hidden");
    }
  };

  const showMap = () => {
    document.querySelectorAll(".nav-tab").forEach(button => button.classList.remove("active"));
    document.getElementById("tab-map")?.classList.add("active");
    panelChat?.classList.add("hidden");
    panelMap.classList.remove("hidden");
    load(activeVariable || "Temperature");
  };

  const showChat = () => {
    document.querySelectorAll(".nav-tab").forEach(button => button.classList.remove("active"));
    document.getElementById("tab-chat")?.classList.add("active");
    panelMap.classList.add("hidden");
    panelChat?.classList.remove("hidden");
  };

  replaceClickHandler(mapTab, showMap);
  if (chatTab) replaceClickHandler(chatTab, showChat);
  document.querySelectorAll(".var-btn").forEach(button => {
    replaceClickHandler(button, () => load(button.dataset.var || "Temperature"));
  });

  async function loadValues(variable) {
    if (cache[variable]) {
      updateCards(variable, cache[variable]);
      return;
    }

    const response = await fetch(`${API}/map-values?variable=${encodeURIComponent(variable)}&t=${Date.now()}`);
    if (!response.ok) return;
    const values = await response.json();
    cache[variable] = { ...values, unit: cleanMapUnit(VAR_META[variable]?.unit || "") };
    updateCards(variable, cache[variable]);
  }

  function replaceClickHandler(button, handler) {
    const clone = button.cloneNode(true);
    button.replaceWith(clone);
    clone.addEventListener("click", handler);
  }

  function setActiveVariableButton(variable) {
    document.querySelectorAll(".var-btn").forEach(button => {
      button.classList.toggle("active", button.dataset.var === variable);
    });
  }

  function updateMapShell(variable) {
    const copy = MAP_LAYER_COPY[variable] || {};
    setText("info-var-label", VAR_META[variable]?.label || variable);
    setText("map-active-layer", VAR_META[variable]?.label || variable);
    setText("map-active-caption", copy.caption || "Selected ocean layer");
    setText("map-latest-window", "Awaiting data");
    setText("map-latest-caption", "Depth-resolved monthly aggregate from Argo observations");
    setText("map-range-value", "--");
    setText("map-range-caption", "Hover a glowing station or region boundary to inspect values");
    setText("map-legend-scale", copy.legend || "Color intensity follows the selected variable");
    resetHover(variable);
  }

  function updateCards(variable, data) {
    const unit = cleanMapUnit(data.unit || VAR_META[variable]?.unit || "");
    const ids = ["surface", "epi", "meso", "bathy"];

    DEPTH_ORDER.forEach((depth, index) => {
      setText(`ar-${ids[index]}`, valueText(data.arabian?.[depth], unit));
      setText(`bob-${ids[index]}`, valueText(data.bob?.[depth], unit));
    });

    const values = [
      ...DEPTH_ORDER.map(depth => Number(data.arabian?.[depth])).filter(Number.isFinite),
      ...DEPTH_ORDER.map(depth => Number(data.bob?.[depth])).filter(Number.isFinite)
    ];

    if (data.date_label) {
      const label = formatMapDate(data.date_label);
      setText("map-date-label", `Latest: ${label}`);
      setText("map-latest-window", label);
    }

    if (values.length) {
      const min = Math.min(...values);
      const max = Math.max(...values);
      setText("map-range-value", `${formatNumber(min)} to ${formatNumber(max)}${unit}`);
      setText("map-range-caption", `Observed spread: ${formatNumber(max - min)}${unit} across both monitored seas`);
      updateSpotlight(variable, data, unit);
    }
  }

  function resetMapValues() {
    ["ar", "bob"].forEach(prefix => {
      ["surface", "epi", "meso", "bathy"].forEach(depth => setText(`${prefix}-${depth}`, "--"));
    });
    setText("spotlight-region", "Arabian Sea");
    setText("spotlight-value", "--");
    setText("spotlight-meta", "The sidebar will pin the strongest signal in the selected layer.");
  }

  function updateSpotlight(variable, data, unit) {
    const points = [];
    [["Arabian Sea", data.arabian], ["Bay of Bengal", data.bob]].forEach(([region, regionData]) => {
      DEPTH_ORDER.forEach(depth => {
        const value = Number(regionData?.[depth]);
        if (Number.isFinite(value)) points.push({ region, depth, value });
      });
    });
    if (!points.length) return;

    const best = variable === "Oxygen"
      ? points.reduce((a, b) => b.value < a.value ? b : a)
      : points.reduce((a, b) => b.value > a.value ? b : a);

    setText("spotlight-region", best.region);
    setText("spotlight-value", `${formatNumber(best.value)}${unit}`);
    setText("spotlight-meta", `${best.depth} has the strongest ${VAR_META[variable]?.label?.toLowerCase() || variable.toLowerCase()} signal in the latest snapshot.`);
  }

  function bindHover(variable) {
    if (!plotEl.on) return;
    plotEl.removeAllListeners?.("plotly_hover");
    plotEl.removeAllListeners?.("plotly_unhover");
    plotEl.on("plotly_hover", event => {
      const point = event?.points?.[0];
      if (!point) return;
      const custom = Array.isArray(point.customdata) ? point.customdata : [];
      const meta = point.data?.meta || {};
      const region = meta.region || custom[0] || "Open ocean";
      const depth = custom[1] || meta.depth || "";
      const value = custom[2];
      setText("map-hover-region", region);
      setText("map-hover-value", Number.isFinite(Number(value)) ? `${formatNumber(value)}${cleanMapUnit(VAR_META[variable]?.unit || "")}` : "--");
      setText("map-hover-meta", depth ? `${depth} depth signal for ${VAR_META[variable]?.label || variable}.` : "Region boundary highlighting the monitored sea.");
    });
    plotEl.on("plotly_unhover", () => resetHover(variable));
  }

  function resetHover(variable) {
    setText("map-hover-region", "Hover over a sea");
    setText("map-hover-value", "--");
    setText("map-hover-meta", `Move across the map to inspect ${(VAR_META[variable]?.label || variable).toLowerCase()} values by depth zone.`);
  }

  function updateMapDate(layout) {
    const metaDate = layout?.meta?.date_label;
    if (metaDate) {
      setText("map-date-label", `Latest: ${formatMapDate(metaDate)}`);
      return;
    }
    const match = String(layout?.title?.text || "").match(/Latest:\s*([^<]+)/i);
    if (match) setText("map-date-label", `Latest: ${match[1].trim()}`);
  }

  function valueText(value, unit) {
    return Number.isFinite(Number(value)) ? `${Number(value).toFixed(3)}${unit}` : "--";
  }

  function setText(id, text) {
    const node = document.getElementById(id);
    if (node) node.textContent = text;
  }

  function cleanMapUnit(unit) {
    return String(unit || "").replace(/Â/g, "").replace(/µ/g, "u").trimStart();
  }

  function formatMapDate(value) {
    const parsed = new Date(value);
    if (Number.isNaN(parsed.getTime())) return String(value || "Latest available month");
    return parsed.toLocaleDateString(undefined, { month: "long", year: "numeric" });
  }
})();

/* ════════════════════════════════════════════════════════════════
   CHAT PAGE
   ════════════════════════════════════════════════════════════════ */

(function initChatPage() {
  const thread        = document.getElementById("chat-thread");
  const inputEl       = document.getElementById("chat-input");
  const sendBtn       = document.getElementById("send-btn");
  const clearBtn      = document.getElementById("clear-chat-btn");
  const sidebarEl     = document.getElementById("sidebar");
  const sidebarToggle = document.getElementById("sidebar-toggle");
  const suggestWrap   = document.getElementById("suggestions-wrap");
  const suggestGrid   = document.getElementById("suggestions-grid");

  if (!thread || !inputEl || !sendBtn) return;

  let history    = [];
  let isLoading  = false;
  let chartCount = 0;
  let currentMapVar = null;
  const responseChartInstances = new Map();
  let mapDataCache  = {};   // variable → {arabian, bob, date}

  /* ── Sidebar ─────────────────────────────────────────────── */
  sidebarToggle?.addEventListener("click", () => sidebarEl.classList.toggle("collapsed"));

  /* ── Tab switching ───────────────────────────────────────── */
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("panel-chat").classList.toggle("hidden", tab !== "chat");
      document.getElementById("panel-map").classList.toggle("hidden",  tab !== "map");
      if (tab === "map") loadMap("Temperature");
    });
  });

  /* ── Map variable buttons ────────────────────────────────── */
  document.querySelectorAll(".var-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".var-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      loadMap(btn.dataset.var);
    });
  });

  /* ── Sidebar region shortcuts → quick chat ───────────────── */
  document.querySelectorAll(".region-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const r = btn.dataset.region;
      // Switch to chat tab
      document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
      document.getElementById("tab-chat").classList.add("active");
      document.getElementById("panel-chat").classList.remove("hidden");
      document.getElementById("panel-map").classList.add("hidden");
      hideSuggestions();
      submitMessage(`What is the current surface temperature and salinity in the ${r}?`);
    });
  });

  /* ── Sidebar topic chips ─────────────────────────────────── */
  document.querySelectorAll(".topic-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      // Switch to chat tab
      document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
      document.getElementById("tab-chat").classList.add("active");
      document.getElementById("panel-chat").classList.remove("hidden");
      document.getElementById("panel-map").classList.add("hidden");
      hideEmptyState();
      submitMessage(btn.dataset.q);
    });
  });

  /* ── Welcome block ───────────────────────────────────────── */
  const welcomeRow = document.createElement("div");
  welcomeRow.className = "welcome-block";
  welcomeRow.innerHTML = `
    <div class="welcome-title">FloatChat</div>
    <p class="welcome-tagline">
      Your AI assistant for Argo float ocean intelligence. Query historical data,
      explore marine species ecology, and get calibrated forecasts for the
      Arabian Sea and Bay of Bengal.
    </p>
    <div class="welcome-capabilities">
      <div class="cap-item">
        <span class="cap-icon">📊</span>
        <div class="cap-text"><strong>Historical Data</strong>Temperature, salinity, oxygen and chlorophyll from 2020 to Feb 2026.</div>
      </div>
      <div class="cap-item">
        <span class="cap-icon">🐟</span>
        <div class="cap-text"><strong>Marine Biology</strong>Species ecology, fishing seasons, habitat conditions for 12+ species.</div>
      </div>
      <div class="cap-item">
        <span class="cap-icon">📈</span>
        <div class="cap-text"><strong>ML Forecasts</strong>Ridge regression with 90% conformal prediction intervals.</div>
      </div>
      <div class="cap-item">
        <span class="cap-icon">🌊</span>
        <div class="cap-text"><strong>Oceanography</strong>Upwelling, monsoon dynamics, PFZ advisories, OMZ effects.</div>
      </div>
    </div>
    <p class="welcome-note">Try: "Plot the temperature by depth in the Arabian Sea in June 2023" or "Where should I fish for yellowfin tuna in May?"</p>
  `;
  thread.appendChild(welcomeRow);

  /* ── Load suggestions ────────────────────────────────────── */
  fetch(`${API}/suggestions`)
    .then(r => r.json())
    .then(data => {
      if (!suggestGrid) return;
      if (!document.querySelector(".suggestions-label")) {
        const lbl = document.createElement("div");
        lbl.className = "suggestions-label";
        lbl.textContent = "Suggested questions";
        suggestWrap.insertBefore(lbl, suggestGrid);
      }
      data.suggestions.forEach(s => {
        const btn = document.createElement("button");
        btn.className   = "suggestion-btn";
        btn.textContent = s;
        btn.addEventListener("click", () => { hideSuggestions(); submitMessage(s); });
        suggestGrid.appendChild(btn);
      });
    })
    .catch(() => {});

  function hideSuggestions() {
    thread.classList.remove("chat-thread-empty");
    welcomeRow.remove();
    if (suggestWrap) suggestWrap.style.display = "none";
  }

  welcomeRow.innerHTML = `
    <div class="welcome-orb" aria-hidden="true"></div>
    <div class="welcome-title">Hi there, I'm FloatChat</div>
  `;

  function enforceSuggestionLayout() {
    document.querySelector(".suggestions-label")?.remove();
    if (!suggestGrid) return;
    Array.from(suggestGrid.children).slice(6).forEach(node => node.remove());
  }

  function showEmptyState() {
    thread.innerHTML = "";
    thread.classList.add("chat-thread-empty");
    thread.appendChild(welcomeRow);
    if (suggestWrap) suggestWrap.style.display = "";
    enforceSuggestionLayout();
  }

  function hideEmptyState() {
    thread.classList.remove("chat-thread-empty");
    welcomeRow.remove();
    hideSuggestions();
  }

  if (suggestGrid) {
    const suggestionObserver = new MutationObserver(() => enforceSuggestionLayout());
    suggestionObserver.observe(suggestGrid, { childList: true });
  }

  showEmptyState();

  /* ── Input auto-resize ───────────────────────────────────── */
  inputEl.addEventListener("input", () => {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
  });

  inputEl.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); }
  });

  sendBtn.addEventListener("click", handleSend);

  clearBtn?.addEventListener("click", () => {
    responseChartInstances.forEach(chart => chart.dispose());
    responseChartInstances.clear();
    history = [];
    thread.innerHTML = "";
    if (suggestWrap) { suggestWrap.style.display = ""; suggestGrid.innerHTML = ""; }
    showEmptyState();
    fetch(`${API}/suggestions`).then(r=>r.json()).then(data=>{
      data.suggestions.forEach(s => {
        const btn = document.createElement("button");
        btn.className = "suggestion-btn";
        btn.textContent = s;
        btn.addEventListener("click", () => { hideSuggestions(); submitMessage(s); });
        suggestGrid.appendChild(btn);
      });
    });
  });

  /* ── Send ────────────────────────────────────────────────── */
  function handleSend() {
    const text = inputEl.value.trim();
    if (!text || isLoading) return;
    inputEl.value = "";
    inputEl.style.height = "auto";
    hideSuggestions();
    submitMessage(text);
  }

  async function submitMessage(text) {
    isLoading = true;
    sendBtn.disabled = true;

    appendUserMessage(text);
    history.push({ role: "user", content: text });

    const typingEl = appendTyping();

    try {
      const res  = await fetch(`${API}/chat`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ message: text, history }),
      });
      const data = await res.json();
      typingEl.remove();

      if (data.error) {
        appendBotMessage("⚠️ " + data.error, null, null);
      } else {
        /* Fix 1: route is NOT shown to user — only used internally */
        appendBotMessage(data.answer, null, data.chart);
        history.push({ role: "assistant", content: data.answer });
      }

    } catch (err) {
      typingEl.remove();
      appendBotMessage(
        "⚠️ Could not reach the FloatChat server.\n\nMake sure the API is running:\n`uvicorn api:app --port 8000`",
        null, null
      );
    }

    isLoading = false;
    sendBtn.disabled = false;
    inputEl.focus();
  }

  /* ── Message builders ────────────────────────────────────── */

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "bubble user-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    thread.appendChild(row);
    scrollToBottom();
  }

  function appendBotMessage(text, _route, chartJson) {
    /* Fix 1: no route badge shown */
    const row = document.createElement("div");
    row.className = "msg-row bot";

    const bubble = document.createElement("div");
    bubble.className = "bubble bot-bubble";
    bubble.innerHTML = renderMarkdown(text);
    row.appendChild(bubble);
    thread.appendChild(row);
    scrollToBottom();

    /* Fix 9: chart rendering — inject AFTER row is in DOM */
    if (chartJson) {
      try {
        const parsed = JSON.parse(chartJson);
        const wrap   = document.createElement("div");
        const plotId = `chart-${++chartCount}`;
        wrap.className = "msg-row bot";
        wrap.style.cssText = "padding:2px 40px";

        const chartDiv = document.createElement("div");
        chartDiv.className = "chart-wrap";
        chartDiv.id        = plotId;
        wrap.appendChild(chartDiv);
        thread.appendChild(wrap);
        scrollToBottom();

        /* Delay slightly to ensure layout is settled */
        setTimeout(() => {
          renderResponseChart(plotId, parsed);
          scrollToBottom();
        }, 120);
      } catch(e) {
        console.warn("Chart parse error:", e);
      }
    }
  }

  function appendTyping() {
    const row = document.createElement("div");
    row.className = "typing-row";
    const ind = document.createElement("div");
    ind.className = "typing-indicator";
    for (let i = 0; i < 3; i++) {
      const d = document.createElement("div");
      d.className = "typing-dot";
      ind.appendChild(d);
    }
    row.appendChild(ind);
    thread.appendChild(row);
    scrollToBottom();
    return row;
  }

  function scrollToBottom() {
    setTimeout(() => { thread.scrollTop = thread.scrollHeight; }, 60);
  }

  /* ── Markdown renderer ───────────────────────────────────── */
  function renderMarkdown(text) {
    return text
      .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
      .replace(/\*\*(.*?)\*\*/g,"<strong>$1</strong>")
      .replace(/\*(.*?)\*/g,"<em>$1</em>")
      .replace(/`([^`]+)`/g,"<code style='background:rgba(34,211,238,0.1);padding:1px 5px;border-radius:4px;font-size:0.87em;'>$1</code>")
      .replace(/^[\-\*] (.+)$/gm,"<li style='margin:3px 0'>$1</li>")
      .replace(/(<li.*<\/li>[\s\S]*?(?=\n\n|$))/g,"<ul style='margin:8px 0 8px 18px;'>$1</ul>")
      .replace(/\n/g,"<br>");
  }

  function renderResponseChart(containerId, figure) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (typeof echarts === "undefined") {
      container.innerHTML = `<div style="padding:40px;color:#94a3b8;text-align:center">Chart renderer unavailable</div>`;
      return;
    }

    const option = plotlyFigureToEcharts(figure);
    if (!option) {
      container.innerHTML = `<div style="padding:40px;color:#94a3b8;text-align:center">This chart format is not supported yet</div>`;
      return;
    }

    container.style.height = `${determineChartHeight(option, figure)}px`;

    let chart = responseChartInstances.get(containerId);
    if (!chart) {
      chart = echarts.init(container, null, { renderer: "canvas" });
      responseChartInstances.set(containerId, chart);
      window.addEventListener("resize", () => chart.resize(), { passive: true });
    }
    chart.setOption(option, true);
  }

  function plotlyFigureToEcharts(figure) {
    if (!figure?.data?.length) return null;

    const normalizedFigure = normalizePlotlyFigure(figure);

    const profileOption = buildDepthProfileOption(normalizedFigure);
    if (profileOption) return profileOption;

    const heatmapOption = buildHeatmapOption(normalizedFigure);
    if (heatmapOption) return heatmapOption;

    const traces = normalizedFigure.data.filter(trace => Array.isArray(trace.x) || Array.isArray(trace.y));
    if (!traces.length) return null;

    const title = stripHtml(normalizedFigure.layout?.title?.text || "");
    const xAxisTitle = prettifyAxisName(stripHtml(normalizedFigure.layout?.xaxis?.title?.text || ""));
    const yAxisTitle = prettifyAxisName(stripHtml(normalizedFigure.layout?.yaxis?.title?.text || ""));
    const firstTrace = traces[0];
    const categoryX = Array.isArray(firstTrace.x) && firstTrace.x.every(v => typeof v === "string");
    const horizontalBars = traces.every(trace => trace.type === "bar" && trace.orientation === "h");
    const categories = categoryX ? Array.from(new Set(firstTrace.x)) : null;

    const series = traces.map((trace, index) => {
      const color = trace.marker?.color || trace.line?.color || chartPalette(index);
      const isSingleSeries = traces.length === 1;
      const pointCount = Array.isArray(trace.x) ? trace.x.length : (Array.isArray(trace.y) ? trace.y.length : 0);

      if (trace.type === "bar") {
        return {
          type: "bar",
          name: trace.name || `Series ${index + 1}`,
          data: horizontalBars ? trace.x : trace.y,
          itemStyle: { color, borderRadius: 8 },
          label: {
            show: true,
            position: horizontalBars ? "right" : "top",
            color: "#dbeafe",
            formatter: params => formatNumber(params.value)
          }
        };
      }

      const points = categoryX
        ? buildCategorySeriesData(trace, categories)
        : (trace.x || []).map((x, i) => [x, trace.y?.[i]]);

      return {
        type: "line",
        name: trace.name || `Series ${index + 1}`,
        data: points,
        smooth: true,
        symbol: "circle",
        symbolSize: isSingleSeries ? 8 : 6,
        lineStyle: { width: 3, color },
        itemStyle: { color },
        label: {
          show: isSingleSeries && pointCount <= 6,
          position: "top",
          color: "#dbeafe",
          formatter: params => formatNumber(Array.isArray(params.value) ? params.value[1] : params.value)
        },
        endLabel: isSingleSeries ? {
          show: true,
          formatter: params => `${trace.name || ""} ${formatNumber(Array.isArray(params.value) ? params.value[1] : params.value)}`.trim(),
          color: "#dbeafe",
          backgroundColor: "rgba(15,23,42,0.72)",
          padding: [4, 8],
          borderRadius: 8
        } : undefined,
        emphasis: {
          focus: "series"
        }
      };
    });

    return buildBaseEchartsOption({
      title,
      legend: traces.some(trace => trace.name),
      xAxis: horizontalBars
        ? {
            type: "value",
            name: xAxisTitle || yAxisTitle,
            nameLocation: "middle",
            nameGap: 32
          }
        : {
            type: categoryX ? "category" : "value",
            data: categories || undefined,
            name: xAxisTitle
          },
      yAxis: horizontalBars
        ? {
            type: "category",
            data: firstTrace.y,
            name: yAxisTitle || xAxisTitle,
            inverse: true
          }
        : {
            type: "value",
            name: yAxisTitle
          },
      series
    });
  }

  function buildHeatmapOption(figure) {
    const heatmapTrace = figure.data.find(trace => trace.type === "heatmap");
    if (!heatmapTrace || !Array.isArray(heatmapTrace.x) || !Array.isArray(heatmapTrace.y) || !Array.isArray(heatmapTrace.z)) {
      return null;
    }

    const title = stripHtml(figure.layout?.title?.text || "");
    const xAxisName = prettifyAxisName(stripHtml(figure.layout?.xaxis?.title?.text || "")) || "Month";
    const yAxisName = prettifyAxisName(stripHtml(figure.layout?.yaxis?.title?.text || "")) || "Depth Zone";
    const colorLabel = stripHtml(figure.layout?.coloraxis?.colorbar?.title?.text || "");
    const subtitle = deriveChartSubtitle(title);
    const mainTitle = deriveChartTitle(title);

    const data = [];
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;

    heatmapTrace.y.forEach((depth, rowIndex) => {
      heatmapTrace.x.forEach((month, colIndex) => {
        const value = heatmapTrace.z?.[rowIndex]?.[colIndex];
        if (value == null || Number.isNaN(Number(value))) return;
        const numericValue = Number(value);
        min = Math.min(min, numericValue);
        max = Math.max(max, numericValue);
        data.push([colIndex, rowIndex, numericValue]);
      });
    });

    if (!data.length) return null;

    const valueSpan = max - min;
    const rowCount = heatmapTrace.y.length;
    const colCount = heatmapTrace.x.length;
    const totalCells = rowCount * colCount;
    const showCellLabels = totalCells <= 24 && valueSpan <= 12;
    const rotateLabels = colCount > 6 ? 24 : 0;
    const longDepthLabels = heatmapTrace.y.some(label => String(label).length > 12);
    const leftGrid = longDepthLabels ? 156 : 136;
    const bottomGrid = rotateLabels ? 92 : 72;
    const rightGrid = 108;

    return buildBaseEchartsOption({
      title: mainTitle,
      subtitle,
      legend: false,
      grid: { top: 94, right: rightGrid, bottom: bottomGrid, left: leftGrid, containLabel: false },
      tooltipFormatter: params => {
        const point = Array.isArray(params) ? params[0] : params;
        const [xIndex, yIndex, value] = point.value;
        return `<strong>${heatmapTrace.y[yIndex]}</strong><br>${xAxisName}: ${heatmapTrace.x[xIndex]}<br>${formatNumber(value)}${colorLabel ? ` ${colorLabel}` : ""}`;
      },
      xAxis: {
        type: "category",
        data: heatmapTrace.x,
        name: xAxisName,
        nameLocation: "end",
        nameGap: 28,
        boundaryGap: false,
        axisLabel: {
          interval: 0,
          rotate: rotateLabels,
          margin: 16,
          align: rotateLabels ? "right" : "center"
        }
      },
      yAxis: {
        type: "category",
        data: heatmapTrace.y,
        name: yAxisName,
        nameLocation: "start",
        nameGap: 22,
        inverse: true,
        axisLabel: {
          width: leftGrid - 36,
          lineHeight: 18,
          overflow: "break"
        }
      },
      visualMap: {
        min,
        max,
        calculable: false,
        orient: "vertical",
        right: 34,
        top: "middle",
        text: ["High", "Low"],
        textStyle: { color: "#cbd5e1" },
        inRange: {
          color: ["#11253c", "#1c4c73", "#2d7ca6", "#6fc7df", "#d7f3fb"]
        },
        itemWidth: 18,
        itemHeight: Math.max(120, rowCount * 28),
        formatter: value => formatNumber(value)
      },
      series: [{
        type: "heatmap",
        data,
        label: {
          show: showCellLabels,
          color: "#f8fafc",
          fontSize: totalCells <= 16 ? 12 : 11,
          textBorderColor: "rgba(15,23,42,0.65)",
          textBorderWidth: 2,
          formatter: params => formatNumber(params.value[2])
        },
        itemStyle: {
          borderColor: "rgba(148,163,184,0.08)",
          borderWidth: 1,
          borderRadius: 8
        },
        emphasis: {
          itemStyle: {
            shadowBlur: 18,
            shadowColor: "rgba(76,201,240,0.22)",
            borderColor: "rgba(224,242,254,0.38)"
          }
        }
      }]
    });
  }

  function buildDepthProfileOption(figure) {
    const title = stripHtml(figure.layout?.title?.text || "");
    const yAxisTitle = stripHtml(figure.layout?.yaxis?.title?.text || "");
    const isProfile = /profile by depth zone/i.test(title) || /depth/i.test(yAxisTitle);
    if (!isProfile) return null;

    const scatterTrace = figure.data.find(trace => trace.type === "scatter" && Array.isArray(trace.x));
    if (!scatterTrace?.x?.length) return null;

    const categories = (scatterTrace.customdata || []).map(row => String(Array.isArray(row) ? row[0] : row).split(" (")[0]);
    if (!categories.length) return null;

    const xAxisName = stripHtml(figure.layout?.xaxis?.title?.text || "") || "Value";
    const titleParts = title.split("Arabian Sea •");
    const mainTitle = titleParts[0]?.trim() || title;
    const subtitle = titleParts[1] ? `Arabian Sea •${titleParts[1]}`.trim() : "";
    const unitMatch = xAxisName.match(/\(([^)]+)\)/);
    const unitSuffix = unitMatch ? ` ${unitMatch[1]}` : "";

    return buildBaseEchartsOption({
      title: mainTitle,
      subtitle,
      legend: false,
      grid: { top: 92, right: 34, bottom: 34, left: 120 },
      tooltipFormatter: params => {
        const point = Array.isArray(params) ? params[0] : params;
        return `<strong>${point.name}</strong><br>${xAxisName}: ${formatNumber(point.value)}${unitSuffix}`;
      },
      xAxis: {
        type: "value",
        name: xAxisName,
        nameLocation: "middle",
        nameGap: 32,
        max: value => value.max * 1.08
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: categories,
        name: "Depth Zone",
        nameGap: 54,
        axisLabel: { color: "#dbeafe", fontSize: 13 },
        splitArea: {
          show: true,
          areaStyle: {
            color: [
              "rgba(245,158,11,0.05)",
              "rgba(59,130,246,0.05)",
              "rgba(139,92,246,0.05)",
              "rgba(30,41,59,0.11)"
            ]
          }
        }
      },
      series: [{
        type: "line",
        data: scatterTrace.x.map(Number),
        smooth: 0.2,
        symbol: "circle",
        symbolSize: 15,
        lineStyle: { width: 4, color: "#38bdf8" },
        itemStyle: {
          color: params => ["#f59e0b", "#3b82f6", "#8b5cf6", "#475569"][params.dataIndex] || "#38bdf8",
          borderColor: "#e0f2fe",
          borderWidth: 2
        },
        areaStyle: {
          color: {
            type: "linear",
            x: 0,
            y: 0,
            x2: 1,
            y2: 0,
            colorStops: [
              { offset: 0, color: "rgba(14,165,233,0.08)" },
              { offset: 1, color: "rgba(56,189,248,0.22)" }
            ]
          }
        },
        label: {
          show: true,
          position: "right",
          color: "#e0f2fe",
          formatter: params => `${formatNumber(params.value)}${unitSuffix}`,
          textBorderColor: "rgba(15,23,42,0.85)",
          textBorderWidth: 3
        }
      }]
    });
  }

  function buildBaseEchartsOption({ title, subtitle = "", xAxis, yAxis, series, legend = true, grid, tooltipFormatter, visualMap }) {
    return {
      backgroundColor: "transparent",
      animationDuration: 500,
      textStyle: { fontFamily: "DM Sans, sans-serif" },
      title: {
        text: title,
        top: 18,
        left: 18,
        subtext: subtitle,
        itemGap: 6,
        textStyle: { color: "#0ea5e9", fontSize: 17, fontWeight: 700 },
        subtextStyle: { color: "#94a3b8", fontSize: 12, fontWeight: 500 }
      },
      grid: grid || { top: 78, right: 28, bottom: 52, left: 72, containLabel: true },
      legend: legend ? {
        top: 18,
        right: 18,
        textStyle: { color: "#cbd5e1" }
      } : undefined,
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15,23,42,0.95)",
        borderColor: "rgba(56,189,248,0.35)",
        textStyle: { color: "#e2e8f0" },
        formatter: tooltipFormatter
      },
      visualMap,
      xAxis: {
        ...xAxis,
        nameTextStyle: { color: "#cbd5e1", padding: [10, 0, 0, 0] },
        axisLine: { lineStyle: { color: "rgba(148,163,184,0.35)" } },
        axisTick: { show: false },
        axisLabel: { color: "#dbeafe", hideOverlap: true, ...(xAxis?.axisLabel || {}) },
        splitLine: xAxis?.splitLine || { show: true, lineStyle: { color: "rgba(148,163,184,0.14)" } }
      },
      yAxis: {
        ...yAxis,
        nameTextStyle: { color: "#cbd5e1", padding: [0, 0, 10, 0], align: "left" },
        axisLine: { lineStyle: { color: "rgba(148,163,184,0.35)" } },
        axisTick: { show: false },
        axisLabel: { color: "#dbeafe", ...(yAxis?.axisLabel || {}) },
        splitLine: yAxis?.splitLine || { show: true, lineStyle: { color: "rgba(148,163,184,0.1)" } }
      },
      series
    };
  }

  function determineChartHeight(option, figure) {
    const heatmapTrace = figure?.data?.find(trace => trace.type === "heatmap");
    if (heatmapTrace) {
      const rows = Array.isArray(heatmapTrace.y) ? heatmapTrace.y.length : 0;
      const cols = Array.isArray(heatmapTrace.x) ? heatmapTrace.x.length : 0;
      const rotatedLabels = cols > 6;
      const baseHeight = 250 + (rows * 58);
      return Math.min(560, Math.max(rotatedLabels ? 420 : 390, baseHeight));
    }

    const seriesCount = Array.isArray(option?.series) ? option.series.length : 0;
    if (seriesCount > 3) return 420;
    return 360;
  }

  function buildCategorySeriesData(trace, categories) {
    const buckets = new Map();
    (trace.x || []).forEach((category, index) => {
      const numericValue = Number(trace.y?.[index]);
      if (!Number.isFinite(numericValue)) return;
      if (!buckets.has(category)) buckets.set(category, []);
      buckets.get(category).push(numericValue);
    });
    return categories.map(category => {
      const values = buckets.get(category) || [];
      if (!values.length) return null;
      const avg = values.reduce((sum, value) => sum + value, 0) / values.length;
      return avg;
    });
  }

  function stripHtml(value) {
    return String(value || "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
  }

  function normalizePlotlyFigure(figure) {
    return {
      ...figure,
      data: (figure.data || []).map(trace => ({
        ...trace,
        x: decodePlotlyArray(trace.x),
        y: decodePlotlyArray(trace.y),
        z: decodePlotlyArray(trace.z)
      }))
    };
  }

  function decodePlotlyArray(value) {
    if (Array.isArray(value) || value == null) return value;
    if (!value.dtype || !value.bdata) return value;

    try {
      const bytes = base64ToUint8Array(value.bdata);
      const view = createTypedArray(value.dtype, bytes.buffer);
      if (value.shape) {
        const shape = String(value.shape).split(",").map(part => Number(part.trim()));
        if (shape.length === 2) {
          const [rows, cols] = shape;
          const matrix = [];
          for (let row = 0; row < rows; row++) {
            matrix.push(Array.from(view.slice(row * cols, (row + 1) * cols)));
          }
          return matrix;
        }
      }
      return Array.from(view);
    } catch (error) {
      console.warn("Failed to decode Plotly typed array", error);
      return value;
    }
  }

  function deriveChartTitle(title) {
    return title.split("•")[0].trim() || title;
  }

  function deriveChartSubtitle(title) {
    const parts = title.split("•").map(part => part.trim()).filter(Boolean);
    return parts.length > 1 ? parts.slice(1).join(" • ") : "";
  }

  function prettifyAxisName(label) {
    const clean = String(label || "").trim();
    if (!clean) return "";
    const mapping = {
      month_label: "Month",
      depth_zone: "Depth Zone",
      region_name: "Region",
      x_label: "Time"
    };
    if (mapping[clean]) return mapping[clean];
    return clean.replace(/_/g, " ").replace(/\b\w/g, char => char.toUpperCase());
  }

  function base64ToUint8Array(base64) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  function createTypedArray(dtype, buffer) {
    switch (dtype) {
      case "f8": return new Float64Array(buffer);
      case "f4": return new Float32Array(buffer);
      case "i4": return new Int32Array(buffer);
      case "i2": return new Int16Array(buffer);
      case "i1": return new Int8Array(buffer);
      case "u4": return new Uint32Array(buffer);
      case "u2": return new Uint16Array(buffer);
      case "u1": return new Uint8Array(buffer);
      default: throw new Error(`Unsupported dtype: ${dtype}`);
    }
  }

  function formatNumber(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return String(value);
    return Math.abs(num) >= 100 ? num.toFixed(1) : num.toFixed(2);
  }

  function chartPalette(index) {
    return ["#38bdf8", "#10b981", "#f59e0b", "#8b5cf6"][index % 4];
  }

  /* ════════════════════════════════════════════════════════════
     OCEAN MAP
     ════════════════════════════════════════════════════════════ */

  async function loadMap(variable) {
    if (variable === currentMapVar) return;
    currentMapVar = variable;

    /* Update info panel label */
    const varLabel = document.getElementById("info-var-label");
    if (varLabel) varLabel.textContent = VAR_META[variable]?.label || variable;

    /* If we have cached data, update cards immediately */
    if (mapDataCache[variable]) {
      updateInfoCards(variable, mapDataCache[variable]);
    } else {
      resetInfoCards();
    }

    const loadingEl = document.getElementById("map-loading");
    const plotEl    = document.getElementById("map-plot");
    if (!loadingEl || !plotEl) return;

    loadingEl.classList.remove("hidden");

    try {
      const res  = await fetch(`${API}/map/${variable}`);
      const data = await res.json();
      loadingEl.classList.add("hidden");

      if (data.figure) {
        const parsed = JSON.parse(data.figure);

        /* Update date label from figure title */
        const dateLabel = document.getElementById("map-date-label");
        if (dateLabel && parsed.layout?.title?.text) {
          const match = parsed.layout.title.text.match(/Latest:\s*(.+?)</);
          if (match) dateLabel.textContent = "Latest: " + match[1].trim();
        }

        Plotly.react(
          "map-plot",
          parsed.data,
          {
            ...parsed.layout,
            paper_bgcolor: "transparent",
            plot_bgcolor:  "transparent",
            title:         undefined,   /* title handled by our header */
            margin:        { t: 10, b: 10, l: 10, r: 10 },
            height:        undefined,
          },
          { responsive: true, displayModeBar: false }
        );

        /* Fix: fetch actual DB values for side cards */
        fetchMapValues(variable);
      }
    } catch(err) {
      loadingEl.classList.add("hidden");
      plotEl.innerHTML = `<div style="padding:40px;color:#94a3b8;text-align:center">Map unavailable — check API connection on port 8000</div>`;
    }
  }

  async function fetchMapValues(variable) {
    const col  = VAR_META[variable]?.col;
    const unit = VAR_META[variable]?.unit || "";
    if (!col) return;

    try {
      /* Ask the chat API for a quick data lookup */
      const res = await fetch(`${API}/map-values?variable=${encodeURIComponent(variable)}`);
      if (!res.ok) return;
      const data = await res.json();
      mapDataCache[variable] = { ...data, unit };
      updateInfoCards(variable, mapDataCache[variable]);
    } catch(_) {}
  }

  function updateInfoCards(variable, data) {
    const unit = data.unit || VAR_META[variable]?.unit || "";
    const depths = ["surface","epi","meso","bathy"];
    const depthNames = ["Surface","Epipelagic","Mesopelagic","Bathypelagic"];

    depthNames.forEach((_, i) => {
      const arEl  = document.getElementById(`ar-${depths[i]}`);
      const bobEl = document.getElementById(`bob-${depths[i]}`);
      if (arEl  && data.arabian?.[depthNames[i]] != null) arEl.textContent  = data.arabian[depthNames[i]].toFixed(3) + unit;
      if (bobEl && data.bob?.[depthNames[i]] != null)     bobEl.textContent = data.bob[depthNames[i]].toFixed(3)     + unit;
    });
  }

  function resetInfoCards() {
    ["ar","bob"].forEach(prefix => {
      ["surface","epi","meso","bathy"].forEach(d => {
        const el = document.getElementById(`${prefix}-${d}`);
        if (el) el.textContent = "—";
      });
    });
  }

})();
