/* ==========================================================================
   Airscope · Dashboard client script
   ========================================================================== */

const dashboardSession = document.body.dataset.dashboardSession;

/* ---------- Helpers ---------- */

const $ = (id) => document.getElementById(id);

const esc = (v) =>
    String(v ?? "—").replace(
        /[&<>"']/g,
        (c) =>
            ({
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;",
            })[c]
    );

const fmt = (v, d = 1) =>
    v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d);

function animateOnce(element, className) {
    element.classList.remove(className);
    void element.offsetWidth;
    element.classList.add(className);
}

function setMetric(id, value) {
    const element = $(id);
    const text = String(value);
    if (element.textContent !== text) {
        element.textContent = text;
        animateOnce(element, "metric-change");
    }
}

function measurement(value) {
    if (value == null || value === "" || !Number.isFinite(Number(value))) {
        return ' <span class="unavailable">N/A</span>';
    }
    return esc(value);
}

async function api(url, options) {
    const response = await fetch(url, {
        ...options,
        headers: {
            ...(options?.headers || {}),
            "X-Dashboard-Session": dashboardSession,
        },
        cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok || data.success === false) {
        throw Error(data.message || data.error || "Request failed");
    }
    return data;
}

/* ---------- Prediction form setup ---------- */

const fields = [
    ["PM2_5", "PM2.5", "PM2.5"],
    ["PM10", "PM10", "PM10"],
    ["O3", "O₃", "O3"],
    ["SO2", "SO₂", "SO2"],
    ["CO", "CO", "CO"],
    ["NO2", "NO₂", "NO2"],
    ["Wind Speed", "Wind speed (km/h)", "Wind Speed"],
    ["Humidity", "Humidity (%)", "Humidity"],
    ["Temp", "Temperature (°C)", "Temperature"],
];

$("fields").innerHTML = fields
    .map(
        ([key, label]) =>
            "<label>" +
            label +
            '<input name="' +
            key +
            '" required type="number" step="any" min="' +
            (key === "Temp" ? -50 : 0) +
            '" ' +
            (key === "Humidity" ? 'max="100"' : "") +
            "></label>"
    )
    .join("");

/* ---------- Application state ---------- */

let cached = [];
let live = [];
let collectionRows = [];
let collectionStarted = false;
let models = {};
let importance = [];
let events = [];
let busy = false;
let modelAvailable = false;
let lastBusy = false;
let first = true;
let lastPhase = "idle";
let cacheTimestamp = null;
let datasetSource = null;
let bestModelName = null;
let availableModels = [];
let selectedCompare = [];
let compareInitialized = false;
let stateSpotlightSignature = "";

function resetDatasetViews({ clearSearch = true, clearPrediction = true } = {}) {
    selectedCompare = [];
    compareInitialized = false;
    cityTableSignature = "";
    knownCityRows = new Set();
    stateSpotlightSignature = "";
    edaData = null;
    edaKey = "";
    diagnosticData = { evaluation: {}, models: {} };
    diagnosticKey = "";
    analysisSignature = "";
    models = {};
    importance = [];
    mapInstances.dataset.signature = "";
    mapInstances.pipeline.signature = "";
    if (clearSearch) {
        $("search").value = "";
    }
    if (clearPrediction) {
        $("predict-error").textContent = "";
        $("result").innerHTML =
            '<div class="muted">Your prediction will appear here.</div>';
    }
}

/* ---------- India AQI scale demo ---------- */

const aqiBands = [
    [50, "Good", "#31904c"],
    [100, "Satisfactory", "#89ae38"],
    [200, "Moderate", "#e0b92b"],
    [300, "Poor", "#e48a30"],
    [400, "Very Poor", "#c54636"],
    [500, "Severe", "#862b46"],
];

function updateAqiDemo() {
    const value = Number($("aqi-demo").value);
    const band = aqiBands.find((b) => value <= b[0]);

    $("aqi-demo-number").textContent = value;
    $("aqi-demo-label").textContent = band[1];
    $("aqi-demo-label").style.backgroundColor = band[2] + "35";
    $("aqi-demo-marker").style.left = (value / 500) * 100 + "%";
    $("aqi-demo").setAttribute("aria-valuetext", value + ", " + band[1]);

    document.querySelectorAll("[data-aqi]").forEach((btn, i) => {
        btn.classList.toggle("active", aqiBands[i] === band);
        btn.setAttribute("aria-pressed", String(aqiBands[i] === band));
    });
}

$("aqi-demo").addEventListener("input", updateAqiDemo);
document.querySelectorAll("[data-aqi]").forEach((btn) => {
    btn.onclick = () => {
        $("aqi-demo").value = btn.dataset.aqi;
        updateAqiDemo();
    };
});
updateAqiDemo();

/* ---------- View navigation ---------- */

const views = ["overview", "pipeline", "dataset", "models", "predict"];

function showView() {
    let view = location.hash.slice(1);
    if (!views.includes(view)) {
        view =
            {
                "/prediction": "predict",
                "/results": "models",
                "/loading": "pipeline",
            }[location.pathname] || "overview";
    }

    views.forEach((id) => {
        $(id).hidden = id !== view;
    });

    document.querySelectorAll("nav a").forEach((a) => {
        if (a.hash === "#" + view) {
            a.setAttribute("aria-current", "page");
        } else {
            a.removeAttribute("aria-current");
        }
    });

    animateOnce($(view), "view-enter");
    window.scrollTo(0, 0);

    if (view === "dataset" || view === "pipeline") {
        setTimeout(renderMap, 50);
    }
    if (view === "models") {
        setTimeout(renderAnalysis, 50);
    }
}

window.addEventListener("hashchange", showView);
showView();

/* ---------- Activity events ---------- */

function renderEvents() {
    const log = $("log");
    const open = new Set(
        [...log.querySelectorAll("details[open]")].map((x) => x.dataset.id)
    );
    const q = $("event-search").value.toLowerCase();
    const stage = $("stage-filter").value;
    const level = $("level-filter").value;

    const filtered = events.filter(
        (x) =>
            (!stage || x.stage === stage) &&
            (!level || x.severity === level) &&
            (!q || JSON.stringify(x).toLowerCase().includes(q))
    );

    $("event-count").textContent = filtered.length + " of " + events.length + " events";
    const top = log.scrollTop;

    log.innerHTML = filtered.length
        ? filtered
              .map(
                  (x) =>
                      '<details class="event" data-id="' +
                      esc(x.id) +
                      '" ' +
                      (open.has(String(x.id)) ? "open" : "") +
                      ">" +
                      "<summary>" +
                      "<time>" +
                      esc(x.timestamp.split("T")[1]) +
                      "</time>" +
                      '<span class="event-tag event-stage">' +
                      esc(x.stage.replaceAll("_", " ")) +
                      "</span>" +
                      '<span class="event-tag ' +
                      esc(x.severity) +
                      '">' +
                      esc(x.severity) +
                      "</span>" +
                      "<span>" +
                      esc(x.message) +
                      "</span>" +
                      "</summary>" +
                      '<div class="event-detail">' +
                      (x.city
                          ? "City: " +
                            esc(x.city) +
                            " · " +
                            esc(x.state) +
                            " · AQI " +
                            esc(x.aqi) +
                            "<br>Missing measurements: " +
                            (x.missing.length ? esc(x.missing.join(", ")) : "None")
                          : esc(x.message)) +
                      (x.dataset_timestamp
                          ? "<br>Dataset timestamp: " + esc(x.dataset_timestamp)
                          : "") +
                      "<br>" +
                      esc(x.timestamp.replace("T", " ")) +
                      "</div>" +
                      "</details>"
              )
              .join("")
        : '<div class="empty">' +
          (events.length ? "No matching events." : "Run a pipeline to see activity here.") +
          "</div>";

    log.scrollTop = $("follow").checked ? log.scrollHeight : top;
}

["event-search", "stage-filter", "level-filter", "follow"].forEach((id) => {
    $(id).addEventListener("input", renderEvents);
});

/* ---------- Cache & model status ---------- */

async function loadCache() {
    try {
        const data = await api("/api/dataset_cities");
        const prevSource = datasetSource;
        const prevTimestamp = cacheTimestamp;
        const prevCount = cached.length;
        cached = data.cities;
        cacheTimestamp = data.dataset_timestamp;
        datasetSource = data.data_source || datasetSource;
        if (
            prevSource !== null &&
            (prevSource !== datasetSource ||
                prevTimestamp !== cacheTimestamp ||
                prevCount !== cached.length)
        ) {
            resetDatasetViews({ clearSearch: prevSource !== datasetSource, clearPrediction: true });
        }
        renderCities();
    } catch (e) {
        $("notice").textContent = e.message;
    }

    try {
        const m = await api("/api/model_status");
        modelAvailable = true;
        bestModelName = m.best_model || m.model_name;
        availableModels = Array.isArray(m.available_models) && m.available_models.length
            ? m.available_models
            : [m.model_name];
        const modelSelect = $("predict-model");
        const previousModel = modelSelect.value;
        modelSelect.innerHTML = availableModels
            .map(
                (name) =>
                    '<option value="' +
                    esc(name) +
                    '">' +
                    esc(name) +
                    (name === bestModelName ? " · Best" : "") +
                    "</option>"
            )
            .join("");
        modelSelect.value = availableModels.includes(previousModel)
            ? previousModel
            : bestModelName;
        modelSelect.disabled = false;
        $("model-ready").textContent = modelSelect.value + " · ready";
        $("predict-model-hint").textContent =
            availableModels.length > 1
                ? availableModels.length +
                  " trained models available. Switch anytime to compare estimates on the same inputs."
                : "Using the trained session model.";
        fields.forEach(([key, _, col]) => {
            const input = document.forms.prediction.elements[key];
            input.required = (m.features || []).includes(col);
            input.placeholder = input.required ? "Required" : "Not used by model";
        });
    } catch {
        modelAvailable = false;
        bestModelName = null;
        availableModels = [];
        const modelSelect = $("predict-model");
        modelSelect.innerHTML = '<option value="">Train models first</option>';
        modelSelect.disabled = true;
        $("predict-model-hint").textContent =
            "Train models in the Pipeline tab to unlock model selection.";
        $("model-ready").textContent = "Model unavailable";
    }

    $("predict-button").disabled = !modelAvailable;
}

/* ---------- Geographic maps (Pipeline & City data) ---------- */

const mapInstances = {
    dataset: { prefix: "", mapId: "city-map", signature: "", initialized: false },
    pipeline: {
        prefix: "pipeline-",
        mapId: "pipeline-city-map",
        signature: "",
        initialized: false,
    },
};

function currentCityRows() {
    const rows = live.length ? live : cached;
    const q = $("search").value.toLowerCase();
    return rows.filter((x) =>
        (String(x.City) + " " + String(x.State)).toLowerCase().includes(q)
    );
}

function renderMap() {
    Object.entries(mapInstances).forEach(([view, instance]) =>
        renderMapInstance(view, instance)
    );
}

function renderMapInstance(view, instance) {
    const element = (id) => $(instance.prefix + id);
    const rows =
        view === "dataset"
            ? currentCityRows()
            : collectionStarted
              ? collectionRows
              : cached;
    const metric = element("map-metric").value;

    const located = rows.filter(
        (x) =>
            x.Latitude != null &&
            x.Longitude != null &&
            Number.isFinite(+x.Latitude) &&
            Number.isFinite(+x.Longitude)
    );
    const observed = located.filter(
        (x) => x[metric] != null && Number.isFinite(+x[metric])
    );
    const missing = located.filter(
        (x) => x[metric] == null || !Number.isFinite(+x[metric])
    );

    setMetric(instance.prefix + "map-total", rows.length);
    setMetric(instance.prefix + "map-located", located.length + " / " + rows.length);
    setMetric(
        instance.prefix + "map-observed",
        observed.length + " / " + located.length
    );

    const empty = element("map-empty");
    const map = $(instance.mapId);
    empty.hidden = located.length > 0;
    map.hidden = !located.length;

    if (!located.length) {
        empty.innerHTML =
            "<div><strong>" +
            (rows.length
                ? "No matching records have verified coordinates"
                : "No city locations yet") +
            '</strong><p class="muted">' +
            (rows.length
                ? "Wait for additional records or change your search."
                : "Fetch Latest AQI Data or use the default dataset to view the map.") +
            "</p></div>";
        instance.signature = "";
        return;
    }

    if ($(view).hidden || !window.Plotly) return;

    const signature = JSON.stringify([metric, located]);
    if (signature === instance.signature) {
        if (instance.initialized) {
            Plotly.Plots.resize(map);
        }
        return;
    }

    instance.signature = signature;
    animateOnce(map, "map-updated");

    const hover = (row) =>
        "<b>" +
        esc(row.City) +
        "</b> · " +
        esc(row.State) +
        "<br>AQI: " +
        esc(row.AQI ?? "N/A") +
        "<br>" +
        ["PM2.5", "PM10", "O3", "SO2", "CO", "NO2"]
            .map((k) => esc(k) + ": " + esc(row[k] ?? "N/A"))
            .join("<br>") +
        "<br>Wind: " +
        esc(row["Wind Speed"] ?? "N/A") +
        " km/h · Humidity: " +
        esc(row.Humidity ?? "N/A") +
        "%<br>Temperature: " +
        esc(row.Temperature ?? "N/A") +
        "°C<br>" +
        esc(row["Coordinate Source"] ?? "GeoNames");

    const values = observed.map((x) => +x[metric]);
    const max = metric === "AQI" ? Math.max(500, ...values) : Math.max(1, ...values);
    const colors =
        metric === "AQI"
            ? [
                  [0, "#2e8655"],
                  [Math.min(50 / max, 1), "#68a94e"],
                  [Math.min(100 / max, 1), "#d9c34e"],
                  [Math.min(200 / max, 1), "#e89b36"],
                  [Math.min(300 / max, 1), "#cc5036"],
                  [Math.min(400 / max, 1), "#9c3047"],
                  [1, "#751d3a"],
              ]
            : [
                  [0, "#2e8655"],
                  [0.33, "#d7c746"],
                  [0.67, "#e7873e"],
                  [1, "#9c3047"],
              ];

    const trace = (items, marker, name) => ({
        type: "scattermap",
        lat: items.map((x) => +x.Latitude),
        lon: items.map((x) => +x.Longitude),
        mode: "markers",
        marker,
        name,
        text: items.map(hover),
        hovertemplate: "%{text}<extra></extra>",
    });

    const traces = [];
    if (missing.length) {
        traces.push(
            trace(missing, { size: 9, color: "#8a8071", opacity: 0.75 }, "Unavailable")
        );
    }
    if (observed.length) {
        traces.push(
            trace(
                observed,
                {
                    size: 12,
                    color: values,
                    cmin: 0,
                    cmax: max,
                    colorscale: colors,
                    showscale: true,
                    colorbar: { title: { text: metric }, thickness: 12, len: 0.65 },
                    opacity: 0.86,
                },
                metric
            )
        );
    }

    element("map-scale").innerHTML = observed.length
        ? 'Low 0 <span class="map-key"></span> High ' +
          fmt(max, 1) +
          " · Gray markers indicate unavailable readings."
        : "No mapped locations have a reading for " +
          esc(metric) +
          ". Gray markers indicate unavailable readings.";

    Plotly.react(
        map,
        traces,
        {
            map: {
                style: "open-street-map",
                center: { lat: 22.5, lon: 79 },
                zoom: 3.7,
            },
            margin: { t: 0, b: 0, l: 0, r: 0 },
            showlegend: false,
            uirevision: view + "-city-map",
            paper_bgcolor: "#f5f2ea",
        },
        { responsive: true, displaylogo: false }
    )
        .then(() => {
            instance.initialized = true;
        })
        .catch(() => {
            instance.signature = "";
            empty.hidden = false;
            empty.textContent =
                "Map rendering is unavailable. The city table remains available.";
        });
}

Object.values(mapInstances).forEach((instance) => {
    $(instance.prefix + "map-metric").addEventListener("change", renderMap);
});

window.addEventListener("load", () => {
    renderMap();
    renderAnalysis();
});

/* ---------- City data table & comparison ---------- */

let cityTableSignature = "";
let knownCityRows = new Set();

function aqiCategoryColor(value) {
    const v = Number(value);
    if (!Number.isFinite(v)) return "#8a8071";
    const band = aqiBands.find((b) => v <= b[0]);
    return band ? band[2] : "#862b46";
}

function aqiTextColor(value) {
    const v = Number(value);
    return v > 100 && v <= 200 ? "#1a1815" : "#ffffff";
}

function compareKey(row) {
    return [row.State, row.City].join("|");
}

function prefillPredict(row) {
    fields.forEach(([key, _, col]) => {
        document.forms.prediction.elements[key].value = row[col] ?? "";
    });
    location.hash = "predict";
}

function ensureDefaultCompare(rows) {
    if (compareInitialized || !rows.length) return;
    const valid = rows
        .filter((x) => x.AQI != null && Number.isFinite(+x.AQI))
        .sort((a, b) => +b.AQI - +a.AQI);
    if (!valid.length) return;
    const picks = [valid[0]];
    if (valid.length >= 3) {
        picks.push(valid[Math.floor(valid.length / 2)]);
        picks.push(valid[valid.length - 1]);
    } else if (valid.length === 2) {
        picks.push(valid[1]);
    }
    selectedCompare = [...new Set(picks.map(compareKey))].slice(0, 3);
    compareInitialized = true;
}

function renderCompare(allRows) {
    const rows = allRows || (live.length ? live : cached);
    const byKey = new Map();
    rows.forEach((r) => {
        const k = compareKey(r);
        if (!byKey.has(k)) byKey.set(k, r);
    });
    selectedCompare = selectedCompare.filter((k) => byKey.has(k));
    const items = selectedCompare.map((k) => byKey.get(k));

    $("compare-count").textContent = items.length + " / 3 selected";
    $("compare-clear").disabled = items.length === 0;
    const grid = $("compare-grid");

    if (!items.length) {
        grid.innerHTML =
            '<div class="compare-empty">Check up to 3 cities in the table below to compare AQI and pollutant levels side by side.</div>';
        return;
    }

    const metrics = ["AQI", "PM2.5", "PM10", "O3", "SO2", "CO", "NO2"].filter(
        (m) =>
            m === "AQI" ||
            items.some((r) => r[m] != null && Number.isFinite(+r[m]))
    );
    const maxByMetric = Object.fromEntries(
        metrics.map((m) => {
            const vals = items
                .map((r) => (r[m] != null && Number.isFinite(+r[m]) ? +r[m] : 0));
            return [m, Math.max(m === "AQI" ? 100 : 1, ...vals)];
        })
    );

    grid.innerHTML = items
        .map((r) => {
            const key = compareKey(r);
            const pillBg = aqiCategoryColor(r.AQI);
            const pillFg = aqiTextColor(r.AQI);
            const barsHtml = metrics
                .map((m) => {
                    const val = r[m];
                    const has = val != null && Number.isFinite(+val);
                    const pct = has ? Math.min(100, (+val / maxByMetric[m]) * 100) : 0;
                    const fill = m === "AQI" ? pillBg : "#c76a1c";
                    return (
                        '<div class="compare-bar-row">' +
                        "<span>" +
                        esc(m) +
                        "</span>" +
                        '<div class="compare-track"><b style="width:' +
                        pct +
                        "%; background:" +
                        fill +
                        '"></b></div>' +
                        "<span>" +
                        (has ? fmt(val, 1) : "N/A") +
                        "</span>" +
                        "</div>"
                    );
                })
                .join("");

            return (
                '<div class="compare-item">' +
                '<div class="compare-item-head">' +
                "<div><strong>" +
                esc(r.City) +
                "</strong><small>" +
                esc(r.State) +
                "</small></div>" +
                '<div class="compare-pill-wrap">' +
                '<span class="compare-aqi-pill" style="background:' +
                pillBg +
                "; color:" +
                pillFg +
                '">' +
                fmt(r.AQI, 0) +
                "</span>" +
                '<button class="compare-remove" type="button" data-remove-compare="' +
                esc(key) +
                '" aria-label="Remove ' +
                esc(r.City) +
                ' from comparison">×</button>' +
                "</div>" +
                "</div>" +
                '<div class="compare-bars">' +
                barsHtml +
                "</div>" +
                '<div class="compare-meta">' +
                "<span>Wind " +
                (r["Wind Speed"] != null && Number.isFinite(+r["Wind Speed"])
                    ? fmt(r["Wind Speed"], 0) + " km/h"
                    : "N/A") +
                " · " +
                (r.Temperature != null && Number.isFinite(+r.Temperature)
                    ? fmt(r.Temperature, 0) + "°C"
                    : "N/A") +
                "</span>" +
                '<button type="button" data-prefill-compare="' +
                esc(key) +
                '">Predict ↗</button>' +
                "</div>" +
                "</div>"
            );
        })
        .join("");

    grid.querySelectorAll("[data-remove-compare]").forEach((btn) => {
        btn.onclick = () => {
            const k = btn.dataset.removeCompare;
            selectedCompare = selectedCompare.filter((x) => x !== k);
            cityTableSignature = "";
            renderCities();
        };
    });

    grid.querySelectorAll("[data-prefill-compare]").forEach((btn) => {
        btn.onclick = () => {
            const row = byKey.get(btn.dataset.prefillCompare);
            if (row) prefillPredict(row);
        };
    });
}

function renderCities() {
    const rows = live.length ? live : cached;
    ensureDefaultCompare(rows);
    const q = $("search").value.toLowerCase();
    const shown = rows.filter((x) =>
        (String(x.City) + " " + String(x.State)).toLowerCase().includes(q)
    );

    $("dataset-label").textContent =
        (live.length
            ? "Incoming records · "
            : datasetSource === "default"
              ? "Default dataset (AQI_Data.csv) · "
              : datasetSource === "fresh"
                ? "Latest fetched dataset · "
                : "Session dataset · ") +
        rows.length +
        " cities";

    $("city-empty").classList.toggle("hidden", shown.length > 0);

    const columns = [
        "PM2.5",
        "PM10",
        "O3",
        "SO2",
        "CO",
        "NO2",
        "Wind Speed",
        "Humidity",
        "Temperature",
    ];
    const signature = JSON.stringify([
        datasetSource,
        live.length > 0,
        selectedCompare,
        shown,
    ]);

    if (signature === cityTableSignature) {
        renderMap();
        return;
    }

    cityTableSignature = signature;
    const rowKey = (x) => [x.State, x.City, x.AQI].join("|");

    $("cities").innerHTML = shown
        .map((x) => {
            const cKey = compareKey(x);
            const checked = selectedCompare.includes(cKey) ? "checked" : "";
            return (
                '<tr class="' +
                (knownCityRows.has(rowKey(x)) ? "" : "row-new") +
                '">' +
                '<td class="compare-col"><input type="checkbox" ' +
                checked +
                ' data-compare="' +
                esc(cKey) +
                '" aria-label="Compare ' +
                esc(x.City) +
                '"/></td>' +
                "<td>" +
                esc(x.City) +
                '<br><small class="muted">' +
                esc(x.State) +
                "</small></td>" +
                '<td><span class="pill">' +
                measurement(x.AQI) +
                "</span></td>" +
                columns.map((col) => "<td>" + measurement(x[col]) + "</td>").join("") +
                "<td>" +
                esc(x["AQI Type"] ?? "N/A") +
                "</td>" +
                '<td><button data-index="' +
                rows.indexOf(x) +
                '">Use city ↗</button></td>' +
                "</tr>"
            );
        })
        .join("");

    $("cities")
        .querySelectorAll("input[data-compare]")
        .forEach((cb) => {
            cb.onchange = () => {
                const k = cb.dataset.compare;
                if (cb.checked) {
                    if (!selectedCompare.includes(k)) {
                        if (selectedCompare.length >= 3) {
                            selectedCompare.shift();
                        }
                        selectedCompare.push(k);
                    }
                } else {
                    selectedCompare = selectedCompare.filter((x) => x !== k);
                }
                cityTableSignature = "";
                renderCities();
            };
        });

    $("cities")
        .querySelectorAll("button")
        .forEach((b) => {
            b.onclick = () => {
                const row = rows[Number(b.dataset.index)];
                if (row) prefillPredict(row);
            };
        });

    rows.forEach((x) => knownCityRows.add(rowKey(x)));
    renderCompare(rows);
    renderStateSpotlight(rows);
    renderMap();
}

function renderStateSpotlight(allRows) {
    const rows = allRows || (live.length ? live : cached);
    const groups = new Map();
    rows.forEach((r) => {
        const state = String(r.State ?? "").trim();
        const aqi = Number(r.AQI);
        if (!state || state.toLowerCase() === "unknown" || !Number.isFinite(aqi)) return;
        const entry = groups.get(state) || { state, sum: 0, count: 0 };
        entry.sum += aqi;
        entry.count += 1;
        groups.set(state, entry);
    });

    const stats = [...groups.values()].map((g) => ({
        state: g.state,
        avg: g.sum / g.count,
        count: g.count,
    }));
    const sig = JSON.stringify(stats);
    if (sig === stateSpotlightSignature) return;
    stateSpotlightSignature = sig;

    $("state-spotlight-count").textContent =
        stats.length + " region" + (stats.length === 1 ? "" : "s");

    const highBox = $("states-high");
    const lowBox = $("states-low");
    if (!stats.length) {
        highBox.innerHTML = '<div class="empty">No state data available yet.</div>';
        lowBox.innerHTML = '<div class="empty">No state data available yet.</div>';
        return;
    }

    const sortedHigh = [...stats].sort((a, b) => b.avg - a.avg).slice(0, 5);
    const sortedLow = [...stats].sort((a, b) => a.avg - b.avg).slice(0, 5);
    const scaleMax = Math.max(100, ...stats.map((s) => s.avg));

    const drawList = (items) =>
        items
            .map((item) => {
                const color = aqiCategoryColor(item.avg);
                const pct = Math.min(100, (item.avg / scaleMax) * 100);
                return (
                    '<button type="button" class="spotlight-row" data-filter-state="' +
                    esc(item.state) +
                    '">' +
                    '<span class="spotlight-name"><strong>' +
                    esc(item.state) +
                    "</strong><small>" +
                    item.count +
                    " cit" +
                    (item.count === 1 ? "y" : "ies") +
                    "</small></span>" +
                    '<span class="spotlight-track"><b style="width:' +
                    pct +
                    "%; background:" +
                    color +
                    '"></b></span>' +
                    '<span class="spotlight-val" style="color:' +
                    color +
                    '">' +
                    fmt(item.avg, 1) +
                    "</span>" +
                    "</button>"
                );
            })
            .join("");

    highBox.innerHTML = drawList(sortedHigh);
    lowBox.innerHTML = drawList(sortedLow);

    document.querySelectorAll("[data-filter-state]").forEach((btn) => {
        btn.onclick = () => {
            $("search").value = btn.dataset.filterState;
            cityTableSignature = "";
            renderCities();
            $("cities").closest(".card").scrollIntoView({ behavior: "smooth", block: "start" });
        };
    });
}

$("compare-clear").onclick = () => {
    selectedCompare = [];
    cityTableSignature = "";
    renderCities();
};

/* ---------- Analysis, EDA & model diagnostics ---------- */

function bars(el, items) {
    el.classList.toggle("empty", !items.length);
    if (!items.length) {
        el.textContent = "No data available.";
        return;
    }
    const max = Math.max(...items.map((x) => Math.abs(x[1])), 1e-9);
    el.innerHTML = items
        .map(
            ([n, v]) =>
                '<div class="bar-row">' +
                "<span>" +
                esc(n) +
                "</span>" +
                '<div class="track"><b style="width:' +
                (Math.abs(v) / max) * 100 +
                '%"></b></div>' +
                "<span>" +
                fmt(v, 3) +
                "</span>" +
                "</div>"
        )
        .join("");
}

let analysisView = "eda";
let edaData = null;
let diagnosticData = { evaluation: {}, models: {} };
let edaKey = "";
let diagnosticKey = "";
let analysisSignature = "";

const numericFields = [
    "AQI",
    "PM2.5",
    "PM10",
    "O3",
    "SO2",
    "CO",
    "NO2",
    "Wind Speed",
    "Humidity",
    "Temperature",
];

const plotLayout = {
    paper_bgcolor: "#f5f2ea",
    plot_bgcolor: "#f5f2ea",
    font: { family: "Segoe UI, sans-serif", color: "#1a1815", size: 11 },
    margin: { l: 52, r: 18, t: 18, b: 50 },
};

function plot(id, traces, layout = {}) {
    const target = $(id);
    if (!window.Plotly) return;
    const firstRender = !target.data;
    target.classList.remove("empty");
    if (firstRender) {
        animateOnce(target, "plot-appear");
    }
    Plotly.react(
        target,
        traces,
        { ...plotLayout, ...layout },
        { responsive: true, displaylogo: false, displayModeBar: false }
    );
}

function plotEmpty(id, message) {
    const target = $(id);
    if (window.Plotly && target.data) {
        Plotly.purge(target);
    }
    target.classList.add("empty");
    target.textContent = message;
}

function showAnalysis(view) {
    analysisView = view;
    document.querySelectorAll("[data-analysis]").forEach((b) => {
        b.setAttribute("aria-selected", b.dataset.analysis === view);
    });
    ["eda", "performance", "features"].forEach((x) => {
        $("analysis-" + x).hidden = x !== view;
    });
    analysisSignature = "";
    animateOnce($("analysis-" + view), "analysis-enter");
    renderAnalysis();
}

document.querySelectorAll("[data-analysis]").forEach((b) => {
    b.onclick = () => showAnalysis(b.dataset.analysis);
});

$("distribution-select").innerHTML = numericFields
    .map((x) => "<option>" + esc(x) + "</option>")
    .join("");
$("relationship-select").innerHTML = numericFields
    .slice(1)
    .map((x) => "<option>" + esc(x) + "</option>")
    .join("");

function rankRows(items) {
    return items
        .map(
            (x) =>
                "<tr><td>" +
                esc(x.City) +
                "</td><td>" +
                esc(x.State) +
                "</td><td>" +
                fmt(x.AQI, 1) +
                "</td></tr>"
        )
        .join("");
}

function renderEDA() {
    if (!edaData || !edaData.count) {
        $("eda-count").textContent = "0";
        $("eda-fields").textContent = "—";
        $("eda-date").textContent = "—";
        $("eda-empty").hidden = false;
        $("eda-content").hidden = true;
        [
            "coverage-plot",
            "category-plot",
            "distribution-plot",
            "relationship-plot",
            "pm25-aqi-plot",
            "correlation-plot",
        ].forEach((id) => plotEmpty(id, "No dataset available."));
        return;
    }

    $("eda-empty").hidden = true;
    $("eda-content").hidden = false;
    $("eda-count").textContent = edaData.count;
    $("eda-fields").textContent = edaData.stats.length;
    $("eda-date").textContent = edaData.dataset_timestamp || "—";

    $("eda-stats").innerHTML = edaData.stats
        .map(
            (x) =>
                "<tr><td>" +
                esc(x.field) +
                "</td><td>" +
                x.count +
                "</td><td>" +
                x.missing +
                "</td><td>" +
                fmt(x.coverage, 1) +
                "%</td>" +
                ["mean", "std", "min", "q1", "median", "q3", "max"]
                    .map((k) => "<td>" + fmt(x[k], 2) + "</td>")
                    .join("") +
                "</tr>"
        )
        .join("");

    $("highest").innerHTML = rankRows(edaData.highest);
    $("lowest").innerHTML = rankRows(edaData.lowest);

    if ($("models").hidden || analysisView !== "eda") return;

    const stats = edaData.stats;
    const statFields = stats.map((x) => x.field);
    const cats = Object.entries(edaData.categories);

    plot(
        "coverage-plot",
        [
            {
                type: "bar",
                name: "Observed",
                x: statFields,
                y: stats.map((x) => x.count),
                marker: { color: "#9a4f0d" },
            },
            {
                type: "bar",
                name: "Missing",
                x: statFields,
                y: stats.map((x) => x.missing),
                marker: { color: "#ddd7c8" },
            },
        ],
        {
            barmode: "stack",
            legend: { orientation: "h", y: 1.12 },
            xaxis: { tickangle: -35 },
            yaxis: { title: "Records" },
        }
    );

    plot(
        "category-plot",
        [
            {
                type: "bar",
                x: cats.map((x) => x[0]),
                y: cats.map((x) => x[1]),
                marker: { color: "#c76a1c" },
            },
        ],
        { xaxis: { tickangle: -25 }, yaxis: { title: "Records" } }
    );

    const distribution = $("distribution-select").value;
    const values = cached
        .filter((x) => x[distribution] != null && Number.isFinite(+x[distribution]))
        .map((x) => +x[distribution]);

    if (values.length >= 2) {
        plot(
            "distribution-plot",
            [
                {
                    type: "histogram",
                    x: values,
                    marker: { color: "#c76a1c" },
                    name: distribution,
                    yaxis: "y",
                },
                {
                    type: "box",
                    x: values,
                    marker: { color: "#9a4f0d" },
                    name: distribution,
                    yaxis: "y2",
                    boxpoints: false,
                },
            ],
            {
                showlegend: false,
                xaxis: { title: distribution },
                yaxis: { title: "Count", domain: [0, 0.74] },
                yaxis2: { domain: [0.82, 1], showticklabels: false },
            }
        );
    } else {
        plotEmpty(
            "distribution-plot",
            "Only " + values.length + " observed reading(s) for " + distribution + "."
        );
    }

    const relationship = $("relationship-select").value;
    const pairs = cached.filter(
        (x) =>
            x[relationship] != null &&
            x.AQI != null &&
            Number.isFinite(+x[relationship]) &&
            Number.isFinite(+x.AQI)
    );

    if (pairs.length >= edaData.min_pairs) {
        plot(
            "relationship-plot",
            [
                {
                    type: "scatter",
                    mode: "markers",
                    x: pairs.map((x) => +x[relationship]),
                    y: pairs.map((x) => +x.AQI),
                    text: pairs.map((x) => x.City),
                    marker: { color: "#c76a1c", size: 7, opacity: 0.65 },
                    hovertemplate: "%{text}<br>x: %{x}<br>AQI: %{y}<extra></extra>",
                },
            ],
            { xaxis: { title: relationship }, yaxis: { title: "AQI" } }
        );
    } else {
        plotEmpty(
            "relationship-plot",
            "Only " +
                pairs.length +
                " paired observations; at least " +
                edaData.min_pairs +
                " are required."
        );
    }

    function pm25SubIndex(v) {
        if (v <= 30) return (v * 50) / 30;
        if (v <= 60) return 50 + ((v - 30) * 50) / 30;
        if (v <= 90) return 100 + ((v - 60) * 100) / 30;
        if (v <= 120) return 200 + ((v - 90) * 100) / 30;
        return Math.min(500, 300 + ((v - 120) * 100) / 130);
    }

    const pm25Pairs = cached.filter(
        (x) =>
            x["PM2.5"] != null &&
            x.AQI != null &&
            Number.isFinite(+x["PM2.5"]) &&
            Number.isFinite(+x.AQI)
    );
    if (pm25Pairs.length >= 2) {
        const outliers = [];
        const regular = [];
        pm25Pairs.forEach((x) => {
            const diff = +x.AQI - pm25SubIndex(+x["PM2.5"]);
            if (diff >= 60) {
                outliers.push(x);
            } else {
                regular.push(x);
            }
        });
        const hoverInfo = (x) =>
            "<b>" +
            esc(x.City) +
            "</b> · " +
            esc(x.State) +
            "<br>AQI: " +
            esc(x.AQI) +
            " (" +
            esc(x["AQI Type"] ?? "N/A") +
            ")<br>PM2.5: " +
            esc(x["PM2.5"]) +
            " · PM10: " +
            esc(x.PM10 ?? "N/A") +
            "<br>CO: " +
            esc(x.CO ?? "N/A") +
            " · O₃: " +
            esc(x.O3 ?? "N/A") +
            " · SO₂: " +
            esc(x.SO2 ?? "N/A");

        const pm25Traces = [
            {
                type: "scatter",
                mode: "markers",
                name: "Cities",
                x: regular.map((x) => +x["PM2.5"]),
                y: regular.map((x) => +x.AQI),
                text: regular.map(hoverInfo),
                hovertemplate: "%{text}<extra></extra>",
                marker: {
                    size: 8,
                    color: regular.map((x) => aqiCategoryColor(x.AQI)),
                    opacity: 0.78,
                    line: { color: "#f5f2ea", width: 0.8 },
                },
            },
        ];

        if (outliers.length) {
            pm25Traces.push({
                type: "scatter",
                mode: "markers+text",
                name: "Non-PM2.5 driven",
                x: outliers.map((x) => +x["PM2.5"]),
                y: outliers.map((x) => +x.AQI),
                text: outliers.map((x) => x.City),
                textposition: "top center",
                textfont: { size: 11, color: "#1a1815" },
                customdata: outliers.map(hoverInfo),
                hovertemplate: "%{customdata}<extra></extra>",
                marker: {
                    size: 12,
                    color: outliers.map((x) => aqiCategoryColor(x.AQI)),
                    line: { color: "#1a1815", width: 2 },
                },
            });
        }

        plot("pm25-aqi-plot", pm25Traces, {
            showlegend: outliers.length > 0,
            legend: { orientation: "h", y: 1.12 },
            margin: { l: 55, r: 24, t: 24, b: 52 },
            xaxis: { title: "PM2.5 (µg/m³)" },
            yaxis: { title: "Observed AQI" },
        });

        $("pm25-outlier-badge").textContent = outliers.length
            ? outliers.length + " outlier" + (outliers.length === 1 ? "" : "s") + " flagged"
            : "No outliers";
        $("pm25-outlier-note").textContent = outliers.length
            ? "Cities ringed in dark outline (" +
              [...new Set(outliers.map((x) => x.City))].slice(0, 4).join(", ") +
              ") show AQI far above PM2.5 alone — often driven by elevated CO, O₃, or PM10."
            : "All " +
              pm25Pairs.length +
              " cities track PM2.5 closely, colored by Indian NAQI category.";
    } else {
        plotEmpty("pm25-aqi-plot", "Not enough paired PM2.5 and AQI observations.");
    }

    $("correlation-note").textContent =
        "Pearson correlation uses observed pairs only. Minimum " +
        edaData.min_pairs +
        " paired observations; blank cells are sparse or undefined. Correlation does not establish causation.";

    plot(
        "correlation-plot",
        [
            {
                type: "heatmap",
                x: edaData.fields,
                y: edaData.fields,
                z: edaData.correlations,
                customdata: edaData.paired_counts,
                zmin: -1,
                zmax: 1,
                colorscale: [
                    [0, "#436b91"],
                    [0.5, "#f7f5ef"],
                    [1, "#9a4f0d"],
                ],
                hoverongaps: false,
                hovertemplate:
                    "%{x} × %{y}<br>r: %{z:.2f}<br>Paired n: %{customdata}<extra></extra>",
            },
        ],
        {
            margin: { l: 95, r: 15, t: 15, b: 85 },
            xaxis: { tickangle: -35 },
            yaxis: { autorange: "reversed" },
        }
    );
}

function renderDiagnostics() {
    const evaluation = diagnosticData.evaluation || {};
    const list = diagnosticData.models || {};

    $("winning-model").textContent = evaluation.best_model || "—";
    $("train-test-count").textContent = evaluation.train_count
        ? evaluation.train_count + " / " + evaluation.test_count
        : "—";
    $("winning-scaler").textContent = evaluation.scaler || "—";
    $("evaluation-note").textContent = evaluation.train_count
        ? "80/20 seeded split. CV uses five folds on the preprocessed training partition; scaler fit is performed inside each fold. Model ranking is based on the held-out set and is exploratory. Data timestamp: " +
          (evaluation.dataset_timestamp || "unavailable") +
          "."
        : "Train the current session data to compare models.";

    const names = Object.keys(list);
    const select = $("diagnostic-select");
    const previous = select.value;

    if (names.join("|") !== [...select.options].map((x) => x.value).join("|")) {
        select.innerHTML = names.map((n) => "<option>" + esc(n) + "</option>").join("");
        select.value = names.includes(previous)
            ? previous
            : evaluation.best_model || names[0] || "";
    }
    select.disabled = !names.length;

    const selected = list[select.value];
    if (!selected) {
        $("residual-summary").classList.add("empty");
        $("residual-summary").textContent =
            "Train models to inspect held-out residuals.";
        plotEmpty("prediction-plot", "No test predictions available.");
        plotEmpty("residual-plot", "No test residuals available.");
        plotEmpty("residual-dist", "No test residuals available.");
        return;
    }

    const residual = selected.residuals;
    const n = residual.length;
    const mean = residual.reduce((a, b) => a + b, 0) / n;
    const abs = residual.reduce((a, b) => a + Math.abs(b), 0) / n;
    const rmse = Math.sqrt(residual.reduce((a, b) => a + b * b, 0) / n);

    $("residual-summary").classList.remove("empty");
    $("residual-summary").innerHTML =
        '<div class="residual-kpis">' +
        [
            ["Held-out points", n],
            ["Mean residual", fmt(mean, 3)],
            ["MAE", fmt(abs, 3)],
            ["RMSE", fmt(rmse, 3)],
        ]
            .map(([label, val]) => "<div><small>" + label + "</small><b>" + val + "</b></div>")
            .join("") +
        "</div>";

    if ($("models").hidden || analysisView !== "performance") return;

    const actual = selected.actual;
    const pred = selected.predicted;
    const lo = Math.min(...actual, ...pred);
    const hi = Math.max(...actual, ...pred);

    plot(
        "prediction-plot",
        [
            {
                type: "scatter",
                mode: "markers",
                x: actual,
                y: pred,
                text: selected.cities,
                marker: { color: "#c76a1c", opacity: 0.7 },
                hovertemplate:
                    "%{text}<br>Actual %{x:.2f}<br>Predicted %{y:.2f}<extra></extra>",
            },
            {
                type: "scatter",
                mode: "lines",
                x: [lo, hi],
                y: [lo, hi],
                line: { dash: "dash", color: "#c9bda3" },
                hoverinfo: "skip",
            },
        ],
        {
            showlegend: false,
            xaxis: { title: "Actual AQI" },
            yaxis: { title: "Predicted AQI" },
        }
    );

    plot(
        "residual-plot",
        [
            {
                type: "scatter",
                mode: "markers",
                x: pred,
                y: residual,
                text: selected.cities,
                marker: { color: "#9a4f0d", opacity: 0.7 },
                hovertemplate:
                    "%{text}<br>Prediction %{x:.2f}<br>Residual %{y:.2f}<extra></extra>",
            },
            {
                type: "scatter",
                mode: "lines",
                x: [Math.min(...pred), Math.max(...pred)],
                y: [0, 0],
                line: { dash: "dash", color: "#c9bda3" },
                hoverinfo: "skip",
            },
        ],
        {
            showlegend: false,
            xaxis: { title: "Predicted AQI" },
            yaxis: { title: "Actual − predicted" },
        }
    );

    plot(
        "residual-dist",
        [{ type: "histogram", x: residual, marker: { color: "#c76a1c" } }],
        { xaxis: { title: "Residual" }, yaxis: { title: "Count" } }
    );
}

function renderModels() {
    const items = Object.entries(models).sort((a, b) => a[1].mse - b[1].mse);
    $("model-empty").classList.toggle("hidden", items.length > 0);

    $("metrics").innerHTML = items
        .map(
            ([n, m], i) =>
                "<tr><td>" +
                (i + 1) +
                "</td><td>" +
                esc(n) +
                "</td>" +
                ["mse", "rmse", "mae", "r2", "cv_mse", "cv_std"]
                    .map((k) => "<td>" + fmt(m[k], 3) + "</td>")
                    .join("") +
                "</tr>"
        )
        .join("");

    if (items.length) {
        const metric = $("metric-select").value;
        if (metric === "r2") {
            if (!$("models").hidden && analysisView === "performance") {
                if (!$("chart").data) {
                    $("chart").textContent = "";
                }
                plot(
                    "chart",
                    [
                        {
                            type: "bar",
                            orientation: "h",
                            y: items.map((x) => x[0]).reverse(),
                            x: items.map((x) => x[1].r2).reverse(),
                            marker: { color: "#c76a1c" },
                        },
                    ],
                    {
                        margin: { l: 135, r: 10, t: 10, b: 35 },
                        height: 360,
                        xaxis: { title: "R²" },
                    }
                );
            }
        } else {
            if ($("chart").data && window.Plotly) {
                Plotly.purge($("chart"));
            }
            bars(
                $("chart"),
                items.map(([n, m]) => [n, m[metric]])
            );
        }
    } else {
        plotEmpty("chart", "No metrics available.");
    }

    bars(
        $("importance"),
        importance.map((x) => [x.feature, x.importance])
    );

    const ev = diagnosticData.evaluation || {};
    const usedFeatures = ev.features || [];
    $("feature-list").classList.toggle("empty", !usedFeatures.length);
    $("feature-list").innerHTML = usedFeatures.length
        ? '<div class="feature-chips">' +
          usedFeatures.map((x) => "<span>" + esc(x) + "</span>").join("") +
          "</div>"
        : "No trained model available.";

    bars($("scaler-chart"), Object.entries(ev.scaler_scores || {}));
}

function renderAnalysis() {
    if ($("models").hidden) return;
    renderModels();
    if (analysisView === "eda") {
        renderEDA();
    } else if (analysisView === "performance") {
        renderDiagnostics();
    }
}

$("distribution-select").onchange = renderEDA;
$("relationship-select").onchange = renderEDA;
$("diagnostic-select").onchange = renderDiagnostics;

async function updateAnalysis(s) {
    const nextEda =
        String(datasetSource || "") +
        "|" +
        String(cacheTimestamp || "") +
        "|" +
        cached.length;
    if (nextEda !== edaKey) {
        try {
            edaData = await api("/api/eda");
            edaKey = nextEda;
        } catch (e) {
            $("notice").textContent = e.message;
        }
    }

    const nextDiagnostic =
        String(s.best_model || "") + "|" + JSON.stringify(s.all_models_data || {});
    if (nextDiagnostic !== diagnosticKey && !s.busy) {
        try {
            diagnosticData = await api("/api/model_diagnostics");
            diagnosticKey = nextDiagnostic;
        } catch (e) {
            $("notice").textContent = e.message;
        }
    }

    const signature = [
        nextEda,
        nextDiagnostic,
        JSON.stringify(s.live_models || {}),
        analysisView,
    ].join("|");
    if (signature !== analysisSignature) {
        analysisSignature = signature;
        renderAnalysis();
    }
}

/* ---------- Pipeline actions & polling ---------- */

async function start(kind) {
    location.hash = "pipeline";
    $("notice").textContent = "";
    document.querySelectorAll(".job").forEach((b) => (b.disabled = true));
    try {
        await api(kind === "fetch" ? "/api/refresh_data" : "/api/start_phase", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ phase: kind }),
        });
        await poll();
    } catch (e) {
        $("notice").textContent = e.message;
        await poll();
    }
}

async function useDefaultDataset() {
    $("notice").textContent = "";
    document.querySelectorAll(".job").forEach((b) => (b.disabled = true));
    try {
        await api("/api/use_default_dataset", { method: "POST" });
        collectionStarted = false;
        collectionRows = [];
        live = [];
        datasetSource = "default";
        cacheTimestamp = null;
        resetDatasetViews({ clearSearch: true, clearPrediction: true });
        await loadCache();
        await poll();
    } catch (e) {
        $("notice").textContent = e.message;
        await poll();
    }
}

async function poll() {
    try {
        const s = await api("/api/training_status");
        busy = s.busy;

        $("badge").classList.toggle("working", busy);
        $("badge").textContent =
            "● " +
            (busy
                ? "Working"
                : s.current_step.startsWith("Error")
                  ? "Needs attention"
                  : "Ready");
        $("activity").textContent = s.current_step;
        $("phase").textContent = s.current_phase.replaceAll("_", " ");
        setMetric("percent", s.progress + "%");
        $("progress").style.width = s.progress + "%";
        $("counts").textContent = s.discovered
            ? s.attempted + " / " + s.discovered + " cities processed"
            : "No active extraction";
        $("extract-state").textContent = s.discovered
            ? s.cities.length + " records collected"
            : "Collect pollutant and weather values.";

        document.querySelectorAll(".stage").forEach((e) => {
            e.classList.toggle("active", busy && e.id === "stage-" + s.current_phase);
        });

        $("progress").parentElement.setAttribute("aria-valuenow", s.progress);
        setMetric("state-count", s.states_done + " / " + s.states_total);
        setMetric("received", s.cities.length);
        setMetric("partial", s.partial);
        setMetric("failed", s.failed + s.states_failed);

        $("pipeline-source").textContent =
            (s.data_source === "default"
                ? "Using default dataset (AQI_Data.csv)"
                : s.data_source === "saved"
                  ? "Using session dataset"
                  : s.data_source === "fresh"
                    ? "Latest fetched dataset"
                    : "Dataset") +
            " · " +
            (s.dataset_timestamp ||
                cacheTimestamp ||
                (s.data_source === "default"
                    ? "Bundled snapshot"
                    : "Timestamp unavailable"));

        if (JSON.stringify(events) !== JSON.stringify(s.events)) {
            events = s.events || [];
            renderEvents();
        }

        models =
            busy && Object.keys(s.live_models).length
                ? s.live_models
                : s.all_models_data;
        importance = s.feature_importances;
        live = busy ? s.cities : [];

        if (s.data_source === "fresh") {
            collectionStarted = true;
            collectionRows = s.cities || [];
        } else if (s.data_source === "saved" || s.data_source === "default") {
            collectionStarted = false;
            collectionRows = [];
        }

        if (
            first ||
            (lastBusy && !busy) ||
            (s.dataset_timestamp &&
                s.dataset_timestamp !== cacheTimestamp &&
                s.current_phase !== "gathering")
        ) {
            const newDatasetArrived =
                (lastBusy &&
                    !busy &&
                    s.data_source === "fresh" &&
                    (lastPhase === "gathering" || !s.training_complete)) ||
                (s.dataset_timestamp &&
                    cacheTimestamp &&
                    s.dataset_timestamp !== cacheTimestamp &&
                    s.current_phase !== "gathering");
            if (newDatasetArrived) {
                resetDatasetViews({ clearSearch: true, clearPrediction: true });
            }
            await loadCache();
            first = false;
        }

        renderCities();
        renderStateSpotlight();
        await updateAnalysis(s);

        document.querySelectorAll(".job").forEach((b) => (b.disabled = busy));
        $("train").disabled = busy || !cached.length;
        lastBusy = busy;
        lastPhase = s.current_phase;
    } catch (e) {
        $("notice").textContent = "Connection issue: " + e.message;
    } finally {
        clearTimeout(window.pollTimer);
        window.pollTimer = setTimeout(poll, 1000);
    }
}

/* ---------- Event bindings & prediction submission ---------- */

$("search").oninput = renderCities;
$("metric-select").onchange = renderModels;
$("predict-model").onchange = () => {
    if (modelAvailable && $("predict-model").value) {
        $("model-ready").textContent = $("predict-model").value + " · ready";
    }
};

$("prediction").onsubmit = async (e) => {
    e.preventDefault();
    $("predict-error").textContent = "";
    $("predict-button").disabled = true;
    $("predict-button").textContent = "Calculating";
    $("predict-button").classList.add("loading-label");

    try {
        const data = Object.fromEntries(
            [...new FormData(e.target)]
                .filter(([k]) => k !== "model_name")
                .map(([k, v]) => [k, v === "" ? null : Number(v)])
        );
        const chosenModel = $("predict-model").value;
        if (chosenModel) {
            data.model_name = chosenModel;
        }
        const r = await api("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
        });
        $("result").innerHTML =
            '<div class="muted">Estimated AQI</div>' +
            '<strong style="color:' +
            esc(r.color) +
            '">' +
            fmt(r.prediction, 1) +
            "</strong>" +
            "<h3>" +
            esc(r.aqi_type) +
            "</h3>" +
            "<p>" +
            esc(r.advice.advice) +
            "</p>" +
            '<p class="muted">' +
            esc(r.advice.cautionary_statement) +
            "</p>" +
            "<small>" +
            esc(r.model_name) +
            "</small>";
        animateOnce($("result"), "revealed");
    } catch (e) {
        $("predict-error").textContent = e.message;
    } finally {
        $("predict-button").disabled = !modelAvailable;
        $("predict-button").textContent = "Calculate AQI →";
        $("predict-button").classList.remove("loading-label");
    }
};

/* ---------- Initial boot ---------- */

poll();
