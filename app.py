import re
import json
import time
import threading
import secrets
import csv
import gzip
import unicodedata
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
from contextvars import ContextVar
from copy import deepcopy
import numpy as np
import pandas as pd
import requests
from datetime import datetime
from flask import Flask, render_template, request, jsonify, g, send_file
from werkzeug.local import LocalProxy
from flask_cors import CORS
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlsplit, urlunsplit, parse_qsl, urlencode
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed

# Data processing
from sklearn.impute import KNNImputer
from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    PowerTransformer,
    LabelEncoder,
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

# Machine Learning Models (CPU-compatible)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor

# Advanced Models (CPU-compatible)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

# Utilities
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Initialize Flask app
app = Flask(__name__, template_folder="static/html")
CORS(app)

# Global variables for training status
INITIAL_STATUS = {
    "current_phase": "idle",
    "current_step": "Ready to start",
    "progress": 0,
    "logs": [],
    "events": [],
    "data_source": None,
    "dataset_timestamp": None,
    "training_complete": False,
    "best_model": None,
    "model_metrics": {},
    "all_models_data": {},
    "feature_importances": [],
}
INITIAL_STATUS.update({"busy": False, "cities": [], "attempted": 0, "discovered": 0, "live_models": {}, "states_total": 0, "states_done": 0, "states_failed": 0, "failed": 0, "partial": 0, "cached_retained": 0})

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "AQI_Data.csv"
GEONAMES_PATH = Path(__file__).parent / "data" / "geonames-india.csv.gz"

def _file_mtime(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None

@lru_cache(maxsize=2)
def _load_default_dataset_cached(csv_mtime, geonames_mtime):
    if csv_mtime is None:
        return pd.DataFrame()
    df = pd.read_csv(DEFAULT_DATASET_PATH)
    if "Temp" in df.columns and "Temperature" not in df.columns:
        df = df.rename(columns={"Temp": "Temperature"})
    for column in ("State", "City", *MEASUREMENTS, "AQI", "AQI Type", "Timestamp"):
        if column not in df.columns:
            df[column] = None
    for column in (*MEASUREMENTS, "AQI"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["State"] = df["State"].fillna("Unknown").astype(str)
    df["City"] = df["City"].fillna("Unknown").astype(str)
    df["AQI Type"] = df["AQI Type"].fillna("Unknown").astype(str)
    locations = tuple(zip(df["State"], df["City"]))
    try:
        coordinate_index = lookup_coordinates(locations) if geonames_mtime is not None else {}
    except (OSError, ValueError):
        coordinate_index = {}
    latitudes, longitudes, sources, coord_ids = [], [], [], []
    for state, city in locations:
        coords = coordinate_index.get((normalized_state(state), normalize_location(city)), {})
        latitudes.append(coords.get("Latitude"))
        longitudes.append(coords.get("Longitude"))
        sources.append(coords.get("Coordinate Source"))
        coord_ids.append(coords.get("Coordinate ID"))
    df["Latitude"] = latitudes
    df["Longitude"] = longitudes
    df["Coordinate Source"] = sources
    df["Coordinate ID"] = coord_ids
    return df

def load_default_dataset():
    return _load_default_dataset_cached(_file_mtime(DEFAULT_DATASET_PATH), _file_mtime(GEONAMES_PATH)).copy(deep=True)

class DashboardSession:
    def __init__(self):
        default_df = load_default_dataset()
        self.status = deepcopy(INITIAL_STATUS)
        self.lock = threading.RLock()
        self.job_lock = threading.Lock()
        self.dataset = default_df
        self.dataset_source = "default" if not default_df.empty else None
        self.model = None
        self.trained_models = {}
        self.model_metadata = None
        self.diagnostics = {}
        self.evaluation = {}
        self.eda_cache = None
        self.last_seen = time.monotonic()
        if not default_df.empty:
            self.status.update(
                data_source="default",
                dataset_timestamp=dataset_timestamp(default_df),
                current_step=f"Default dataset ready ({len(default_df)} cities)",
            )

session_context = ContextVar("dashboard_session")
sessions = {}
sessions_lock = threading.Lock()
SESSION_LIMIT = 32
SESSION_TTL = 60 * 60
active_jobs = threading.BoundedSemaphore(2)

def create_session():
    token = secrets.token_urlsafe(32)
    with sessions_lock:
        now = time.monotonic()
        for key, session in list(sessions.items()):
            if not session.status["busy"] and now - session.last_seen > SESSION_TTL:
                del sessions[key]
        if len(sessions) >= SESSION_LIMIT:
            idle = [(session.last_seen, key) for key, session in sessions.items() if not session.status["busy"]]
            if not idle:
                return None
            del sessions[min(idle)[1]]
        sessions[token] = DashboardSession()
    return token

@app.before_request
def bind_dashboard_session():
    if request.path.startswith("/api/"):
        token = request.headers.get("X-Dashboard-Session", "")
        with sessions_lock:
            session = sessions.get(token)
            if session is None:
                return jsonify(success=False, error="Dashboard session expired. Refresh the page to begin again."), 440
            session.last_seen = time.monotonic()
        g.dashboard_context = session_context.set(session)

@app.teardown_request
def unbind_dashboard_session(error):
    token = getattr(g, "dashboard_context", None)
    if token is not None:
        session_context.reset(token)

def current_session():
    return session_context.get()

training_status = LocalProxy(lambda: current_session().status)
training_lock = LocalProxy(lambda: current_session().lock)
job_lock = LocalProxy(lambda: current_session().job_lock)

def log_event(message, severity="info", **details):
    with training_lock:
        training_status["logs"].append(message)
        training_status["events"].append({
            "id": len(training_status["events"]) + 1,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": training_status["current_phase"],
            "severity": severity,
            "message": message,
            **details,
        })

def dataset_timestamp(df):
    if "Timestamp" in df:
        timestamps = df["Timestamp"].dropna().astype(str)
        if not timestamps.empty:
            return timestamps.max()
    return None

def records(df):
    return json.loads(df.to_json(orient="records"))

def clear_model_state(session):
    """Clear trained models and analytics tied to a previous dataset."""
    session.model = None
    session.trained_models = {}
    session.model_metadata = None
    session.diagnostics = {}
    session.evaluation = {}
    session.eda_cache = None
    session.status.update(
        training_complete=False,
        best_model=None,
        model_metrics={},
        all_models_data={},
        live_models={},
        feature_importances=[],
    )

def cached_data():
    with training_lock:
        return current_session().dataset.copy(deep=True)

def selected_model():
    with training_lock:
        return current_session().model_metadata["model_name"] if current_session().model_metadata else None


# Data extraction functions
scraper_local = threading.local()
POLLUTANTS = ("PM2.5", "PM10", "O3", "SO2", "CO", "NO2")
MEASUREMENTS = POLLUTANTS + ("Wind Speed", "Humidity", "Temperature")

def fetch_page(url):
    session = getattr(scraper_local, "session", None)
    if session is None:
        session = requests.Session()
        retry = Retry(total=2, connect=2, read=1, status=2, backoff_factor=0.5,
                      status_forcelist=(500, 502, 503, 504),
                      allowed_methods=frozenset({"GET"}), respect_retry_after_header=False)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        scraper_local.session = session
    response = session.get(url, timeout=(4, 8))
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")

def source_link(base_url, href, prefix):
    url = urlsplit(urljoin(base_url, href))
    if url.scheme != "https" or url.hostname != "air-quality.com" or not url.path.startswith(prefix):
        return None
    query = dict(parse_qsl(url.query))
    query.update(lang="en", standard="naqi_in")
    return urlunsplit((url.scheme, url.netloc, url.path, urlencode(sorted(query.items())), ""))

def extract_city_data(city_url, state_hint="Unknown", raise_errors=False):
    """Extract current measurements, leaving unavailable readings missing."""
    try:
        city_soup = fetch_page(city_url)

        def number(node):
            match = re.search(r"-?\d+(?:\.\d+)?", node.get_text(strip=True)) if node else None
            return float(match.group()) if match else None

        city_title = city_soup.select_one("#city-name") or city_soup.find("h1")
        if not city_title:
            raise ValueError("City title unavailable")
        city_name = city_title.get_text(strip=True)
        state_line = city_title.find_next_sibling("p")
        state_name = state_line.get_text(" ", strip=True) if state_line else state_hint
        state_name = state_name or state_hint
        aqi_value = number(city_soup.select_one("strong.index-value"))
        if aqi_value is None:
            raise ValueError("AQI unavailable")
        pollutant_data = {}
        for pollutant in city_soup.select(".pollutant-item"):
            name = pollutant.select_one(".name")
            if name:
                key = name.get_text(strip=True).upper().translate(str.maketrans("₂₃", "23"))
                pollutant_data[key] = number(pollutant.select_one("strong, .value"))
        temperature_node = city_soup.select_one(".temperature [data-c], .temperature[data-c]")
        temperature = float(temperature_node["data-c"]) if temperature_node else number(city_soup.select_one(".temperature"))
        humidity = wind_speed = None
        for item in city_soup.select(".weather-item"):
            label = item.get_text(" ", strip=True).lower()
            if "humidity" in label:
                humidity = number(item)
            elif "wind" in label:
                wind_speed = number(item)

        aqi_type = city_soup.find("div", class_="level")
        aqi_type = aqi_type.text.strip() if aqi_type else "Unknown"
        aqi_type = aqi_type.replace("Moderately polluted", "Moderate")

        return {
            "State": state_name,
            "City": city_name,
            "PM2.5": pollutant_data.get("PM2.5"),
            "PM10": pollutant_data.get("PM10"),
            "O3": pollutant_data.get("O3"),
            "SO2": pollutant_data.get("SO2"),
            "CO": pollutant_data.get("CO"),
            "NO2": pollutant_data.get("NO2"),
            "Wind Speed": wind_speed,
            "Humidity": humidity,
            "Temperature": temperature,
            "AQI": aqi_value,
            "AQI Type": aqi_type,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:
        if raise_errors:
            raise
        print(f"Error extracting data from {city_url}: {exc}")
        return None


def normalize_location(value):
    text = unicodedata.normalize("NFKD", str(value)).casefold()
    return "".join(c for c in text if c.isalnum() and not unicodedata.combining(c))

STATE_ALIASES = {
    "nationalcapitalterritoryofdelhi": "delhi",
    "andamanandnicobarislands": "andamanandnicobar",
    "odisha": "odisha",
    "orissa": "odisha",
    "jammuandkashmir": "jammuandkashmir",
    "uttarakhand": "uttarakhand",
    "uttaranchal": "uttarakhand",
    "pondicherry": "puducherry",
    "dādraandnagarhavelianddamānanddiu": "dadraandnagarhavelianddamananddiu",
}
def normalized_state(value):
    key = normalize_location(value)
    return STATE_ALIASES.get(key, key)

def lookup_coordinates(locations):
    """Match exact city/alias and state without repeating identical searches."""
    return _lookup_coordinates(tuple(sorted(set(locations))))

@lru_cache(maxsize=16)
def _lookup_coordinates(locations):
    """Match exact city/alias and state against the local GeoNames gazetteer."""
    requested = defaultdict(set)
    for state, city in locations:
        requested[normalize_location(city)].add(normalized_state(state))
    if "delhi" in requested.get("delhidivision", set()):
        requested["delhi"].add("delhi")
    states_needed = set().union(*requested.values()) if requested else set()
    candidates = defaultdict(list)
    path = GEONAMES_PATH
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            state = normalized_state(row["state"])
            if state not in states_needed:
                continue
            names = {normalize_location(row["name"]), normalize_location(row["ascii"])}
            names.update(normalize_location(alias) for alias in row["aliases"].split(",") if alias)
            for name in names.intersection(requested):
                if state in requested[name]:
                    candidates[(state, name)].append(row)
    result = {}
    if "delhi" in requested.get("delhidivision", set()):
        region = next((row for row in candidates.get(("delhi", "delhi"), []) if row["feature"] == "ADM1"), None)
        if region:
            result[("delhi", "delhidivision")] = {"Latitude": float(region["latitude"]), "Longitude": float(region["longitude"]), "Coordinate Source": "GeoNames – ADM1 regional centroid", "Coordinate ID": region["id"]}
    for key, matches in candidates.items():
        # Prefer a populated place, then a district centroid if no city match.
        matches = [row for row in matches if row["feature"] != "ADM1"]
        if not matches:
            continue
        exact = [row for row in matches if normalize_location(row["name"]) == key[1] or normalize_location(row["ascii"]) == key[1]]
        matches = exact or matches
        populated = [row for row in matches if row["feature"].startswith("P") and row["feature"] != "PPLX"]
        matches = populated or matches
        ranked = sorted(matches, key=lambda row: int(row["population"] or 0), reverse=True)
        if len(ranked) > 1 and int(ranked[0]["population"] or 0) <= int(ranked[1]["population"] or 0):
            continue
        row = ranked[0]
        result[key] = {"Latitude": float(row["latitude"]), "Longitude": float(row["longitude"]),
                       "Coordinate Source": "GeoNames – " + row["feature"], "Coordinate ID": row["id"]}
    return result

def discover_cities(state_url):
    soup = fetch_page(state_url)
    title = soup.select_one("#city-name") or soup.find("h1")
    state = title.get_text(" ", strip=True) if title else "Unknown"
    links = {}
    for link in soup.select("a.site-item[href]"):
        url = source_link(state_url, link["href"], "/place/india/")
        name = link.select_one(".title")
        if url and name:
            links[url] = (state, name.get_text(" ", strip=True))
    if not links:
        raise ValueError("No city links found")
    return links


def scrape_all_cities(base_url, max_workers=8, state_limit=None, city_limit=None):
    """Discover states concurrently, then stream completed city requests."""
    start = time.monotonic()
    with training_lock:
        training_status["current_step"] = "Discovering states..."
        log_event("Starting Air Matters data extraction.")
    try:
        soup = fetch_page(base_url)
        state_urls = {}
        for link in soup.select("a.site-item[href]"):
            url = source_link(base_url, link["href"], "/place/india/")
            if url:
                state_urls[url] = link.get_text(" ", strip=True)
        # Country pages may use the /country/india/ route for state links.
        for link in soup.select("a.site-item[href]"):
            url = source_link(base_url, link["href"], "/country/india/")
            if url and url != source_link(base_url, base_url, "/country/india/"):
                state_urls[url] = link.get_text(" ", strip=True)
        state_urls = dict(list(state_urls.items())[:state_limit])
        if not state_urls:
            raise ValueError("No state links found on country page")
        with training_lock:
            training_status["states_total"] = len(state_urls)
        urls = {}
        data = {}
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 8))) as executor:
            state_futures = {executor.submit(discover_cities, url): url for url in state_urls}
            for done, future in enumerate(as_completed(state_futures), 1):
                with training_lock:
                    training_status["states_done"] = done
                    try:
                        found = future.result()
                        urls.update(found)
                    except Exception as exc:
                        training_status["states_failed"] += 1
                        log_event(f"State {state_urls[state_futures[future]]}: {exc}", "error")
                    training_status["discovered"] = len(urls)
                    training_status["progress"] = int(5 * done / len(state_futures))
                    training_status["current_step"] = f"Discovered {len(urls)} cities across {done}/{len(state_futures)} state pages"
            urls = dict(list(urls.items())[:city_limit])
            with training_lock:
                training_status["discovered"] = len(urls)
            with training_lock:
                training_status["current_step"] = "Matching city locations against GeoNames..."
            try:
                coordinate_index = lookup_coordinates(urls.values())
            except (OSError, ValueError) as exc:
                coordinate_index = {}
                log_event(f"Coordinate lookup unavailable: {exc}", "warning")
            city_futures = {executor.submit(extract_city_data, url, state_city[0], True): url for url, state_city in urls.items()}
            for attempted, future in enumerate(as_completed(city_futures), 1):
                with training_lock:
                    training_status["attempted"] = attempted
                    training_status["progress"] = 5 + int(20 * attempted / len(city_futures))
                    try:
                        row = future.result()
                        coordinate_key = (normalized_state(row["State"]), normalize_location(row["City"]))
                        coordinates = coordinate_index.get(coordinate_key, {})
                        row.update({"Latitude": coordinates.get("Latitude"), "Longitude": coordinates.get("Longitude"),
                                    "Coordinate Source": coordinates.get("Coordinate Source"), "Coordinate ID": coordinates.get("Coordinate ID")})
                        key = (row["State"].casefold(), row["City"].casefold())
                        if key in data:
                            continue
                        data[key] = row
                        missing = [field for field in MEASUREMENTS if row[field] is None]
                        training_status["partial"] += bool(missing)
                        training_status["cities"].append(row)
                        detail = f"{row['City']} · AQI {row['AQI']:g}"
                        if missing:
                            detail += f" · {len(missing)} unavailable"
                        training_status["current_step"] = detail
                        log_event(detail, "warning" if missing else "success", city=row["City"], state=row["State"], aqi=row["AQI"], missing=missing)
                    except Exception as exc:
                        training_status["failed"] += 1
                        log_event(f"City request failed: {city_futures[future]} · {exc}", "error")
                        training_status["current_step"] = f"Processed {attempted}/{len(city_futures)} city requests"
        with training_lock:
            training_status["progress"] = 25
            summary = f"Extracted {len(data)} unique cities in {time.monotonic()-start:.1f}s; {training_status['partial']} partial, {training_status['failed']} failed city requests, {training_status['states_failed']} failed states."
            training_status["current_step"] = summary
            log_event(summary)
        return pd.DataFrame(data.values())
    except Exception as exc:
        with training_lock:
            training_status["current_step"] = f"Error in scraping: {exc}"
            log_event(training_status["current_step"], "error")
        return pd.DataFrame()


# Data processing functions
def handle_missing_values(df, reference=None):
    """Handle missing values using advanced imputation techniques"""
    with training_lock:
        training_status["current_step"] = "Handling missing values..."
        log_event("Handling missing values...")

    # Separate numerical and categorical columns
    for column in ("PM2.5", "PM10", "O3", "SO2", "CO", "NO2", "Temperature", "Humidity", "Wind Speed", "AQI"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["AQI"]).copy()
    if df.empty:
        raise ValueError("No records contain a valid AQI.")
    reference = df if reference is None else reference
    missing_columns = [column for column in MEASUREMENTS if pd.to_numeric(reference[column], errors="coerce").notna().mean() < 0.5]
    if missing_columns:
        with training_lock:
            log_event("Measurements with under 50% observed coverage: " + ", ".join(missing_columns) + ". Excluded from training.", "warning")
    numerical_cols = [column for column in df.select_dtypes(include=[np.number]).columns if column not in missing_columns and column not in ("AQI", "Latitude", "Longitude", "Coordinate ID")]
    categorical_cols = df.select_dtypes(include=["object"]).columns

    # For numerical columns, use KNN imputation
    imputer = KNNImputer(n_neighbors=5, weights="distance", keep_empty_features=True)
    reference_numeric = reference[numerical_cols].apply(pd.to_numeric, errors="coerce")
    imputer.fit(reference_numeric)
    df[numerical_cols] = imputer.transform(df[numerical_cols])
    df[missing_columns] = np.nan

    # For categorical columns, use mode imputation
    for col in categorical_cols:
        if col not in ("Timestamp", "Coordinate Source", "Coordinate ID"):  # Skip timestamp column
            modes = df[col].mode()
            df[col] = df[col].fillna(modes.iloc[0] if not modes.empty else "Unknown")

    with training_lock:
        training_status["progress"] = 35
        log_event("Missing values handled successfully")

    return df


def create_features(df):
    """Create additional features for better model performance"""
    with training_lock:
        training_status["current_step"] = "Creating additional features..."
        log_event("Creating additional features...")

    # Create AQI categories based on ranges
    def get_aqi_category(aqi):
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Satisfactory"
        elif aqi <= 200:
            return "Moderate"
        elif aqi <= 300:
            return "Poor"
        elif aqi <= 400:
            return "Very Poor"
        else:
            return "Severe"

    df["AQI Category"] = df["AQI"].apply(get_aqi_category)

    # Create pollutant ratios
    df["PM2.5_PM10_Ratio"] = df["PM2.5"] / (df["PM10"] + 1e-6)
    df["SO2_NO2_Ratio"] = df["SO2"] / (df["NO2"] + 1e-6)

    # Create composite pollution index
    df["Composite_Pollution_Index"] = (
        df["PM2.5"] * 0.3
        + df["PM10"] * 0.2
        + df["SO2"] * 0.15
        + df["NO2"] * 0.15
        + df["CO"] * 0.1
        + df["O3"] * 0.1
    )

    # Create weather impact score
    df["Weather_Impact"] = (
        df["Temperature"] * 0.3 + df["Humidity"] * 0.4 + df["Wind Speed"] * 0.3
    )

    # Encode categorical variables
    le_state = LabelEncoder()
    le_city = LabelEncoder()
    le_aqi_type = LabelEncoder()
    le_aqi_category = LabelEncoder()

    df["State_Encoded"] = le_state.fit_transform(df["State"])
    df["City_Encoded"] = le_city.fit_transform(df["City"])
    df["AQI_Type_Encoded"] = le_aqi_type.fit_transform(df["AQI Type"])
    df["AQI_Category_Encoded"] = le_aqi_category.fit_transform(df["AQI Category"])

    with training_lock:
        training_status["progress"] = 50
        log_event("Feature engineering completed")

    return df, le_state, le_city, le_aqi_type, le_aqi_category


def prepare_features(df):
    """Prepare features for modeling"""
    # Select numerical features
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()

    # Remove target variable and non-predictive features
    features_to_remove = ["AQI", "Timestamp", "AQI_Type_Encoded", "AQI_Category_Encoded", "State_Encoded", "City_Encoded", "Latitude", "Longitude", "Coordinate ID"]
    numerical_features = [f for f in numerical_features if f not in features_to_remove and df[f].notna().all()]

    X = df[numerical_features]
    y = df["AQI"]

    return X, y, numerical_features


# Model training functions


def evaluate_models(models, X_train, X_test, y_train, y_test, scaler=None):
    """Evaluate multiple models and return results"""
    results = {}
    total_models = len(models)
    completed_models = 0

    for name, model in models.items():
        with training_lock:
            training_status["current_step"] = f"Training {name}..."
            log_event(f"Training {name}...")

        # Train model
        scaled_train = scaler.transform(X_train) if scaler else X_train
        scaled_test = scaler.transform(X_test) if scaler else X_test
        model.fit(scaled_train, y_train)

        # Make predictions
        y_pred = model.predict(scaled_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(
            make_pipeline(clone(scaler), clone(model)) if scaler else model, X_train, y_train, cv=5, scoring="neg_mean_squared_error"
        )
        cv_mse = -cv_scores.mean()

        results[name] = {
            "MSE": mse,
            "MAE": mae,
            "R2": r2,
            "CV_MSE": cv_mse,
            "CV_STD": float(cv_scores.std()),
            "PREDICTIONS": [float(x) for x in y_pred],
            "model": model,
            "model_type": type(model).__name__,
        }

        completed_models += 1
        progress = 50 + int((completed_models / total_models) * 40)

        with training_lock:
            training_status["progress"] = progress
            training_status["live_models"][name] = {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": mae, "r2": r2, "cv_mse": cv_mse, "cv_std": float(cv_scores.std()), "test_count": len(y_test)}
            log_event(
                f"{name} - MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, CV MSE: {cv_mse:.4f}"
            )

    return results


def get_feature_importance(model, feature_names):
    """Get feature importance from model"""
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_df = pd.DataFrame(
            {"Feature": feature_names, "Importance": importance}
        ).sort_values("Importance", ascending=False)
        return importance_df
    else:
        return None


def save_model(model, model_name, scaler, feature_names, encoders, all_models=None, ranked_names=None):
    with training_lock:
        session = current_session()
        session.model = (model, scaler, feature_names, encoders)
        session.trained_models = dict(all_models) if all_models else {model_name: model}
        available = list(ranked_names) if ranked_names else list(session.trained_models.keys())
        session.model_metadata = {
            "model_name": model_name,
            "best_model": model_name,
            "available_models": available,
            "file_modified": datetime.now().isoformat(),
            "features": feature_names,
            "scaler": type(scaler).__name__,
        }

def load_model(model_name):
    with training_lock:
        session = current_session()
        if session.model is None:
            raise ValueError("Train a model in this session first.")
        _, scaler, feature_names, encoders = session.model
        if model_name in session.trained_models:
            return session.trained_models[model_name], scaler, feature_names, encoders
        if not model_name:
            return session.model
        raise ValueError(f"Unknown model: {model_name}")


def predict_aqi(input_data, model, scaler, feature_names, encoders):
    """
    Predict AQI for new data
    """
    # Create DataFrame from input
    input_df = pd.DataFrame([input_data])

    # For categorical features, use the most common value from training if 'Unknown' is passed
    if input_data["State"] == "Unknown":
        input_df["State"] = encoders["state"].classes_[
            0
        ]  # Use first state from training
    if input_data["City"] == "Unknown":
        input_df["City"] = encoders["city"].classes_[0]  # Use first city from training
    if input_data["AQI Type"] == "Unknown":
        input_df["AQI Type"] = encoders["aqi_type"].classes_[
            0
        ]  # Use first AQI type from training

    # Encode categorical variables
    try:
        input_df["State_Encoded"] = encoders["state"].transform([input_df["State"]])[0]
    except:
        input_df["State_Encoded"] = 0

    try:
        input_df["City_Encoded"] = encoders["city"].transform([input_df["City"]])[0]
    except:
        input_df["City_Encoded"] = 0

    try:
        input_df["AQI_Type_Encoded"] = encoders["aqi_type"].transform(
            [input_df["AQI Type"]]
        )[0]
    except:
        input_df["AQI_Type_Encoded"] = 0

    # Calculate AQI category
    aqi = input_data.get("AQI", 0)
    if aqi <= 50:
        category = "Good"
    elif aqi <= 100:
        category = "Satisfactory"
    elif aqi <= 200:
        category = "Moderate"
    elif aqi <= 300:
        category = "Poor"
    elif aqi <= 400:
        category = "Very Poor"
    else:
        category = "Severe"

    try:
        input_df["AQI_Category_Encoded"] = encoders["aqi_category"].transform(
            [category]
        )[0]
    except:
        input_df["AQI_Category_Encoded"] = 0

    # Create engineered features
    input_df["PM2.5_PM10_Ratio"] = input_df["PM2.5"] / (input_df["PM10"] + 1e-6)
    input_df["SO2_NO2_Ratio"] = input_df["SO2"] / (input_df["NO2"] + 1e-6)
    input_df["Composite_Pollution_Index"] = (
        input_df["PM2.5"] * 0.3
        + input_df["PM10"] * 0.2
        + input_df["SO2"] * 0.15
        + input_df["NO2"] * 0.15
        + input_df["CO"] * 0.1
        + input_df["O3"] * 0.1
    )
    input_df["Weather_Impact"] = (
        input_df["Temperature"] * 0.3
        + input_df["Humidity"] * 0.4
        + input_df["Wind Speed"] * 0.3
    )

    # Select features
    X = input_df[feature_names]

    # Scale features
    X_scaled = scaler.transform(X)

    # Make prediction
    prediction = model.predict(X_scaled)

    return prediction[0]


def get_aqi_type(aqi):
    """Get AQI type from AQI value"""
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"


def get_aqi_color(aqi):
    return {"Good": "#31904c", "Satisfactory": "#89ae38", "Moderate": "#e0b92b",
            "Poor": "#e48a30", "Very Poor": "#c54636", "Severe": "#862b46"}[get_aqi_type(aqi)]


def get_aqi_advice(aqi):
    """Get health advice based on AQI value"""
    if aqi <= 50:
        return {
            "level": "Good",
            "color": "#00e400",
            "advice": "Air quality is satisfactory, and air pollution poses little or no risk.",
            "health_implications": "None",
            "cautionary_statement": "None",
        }
    elif aqi <= 100:
        return {
            "level": "Moderate",
            "color": "#ffff00",
            "advice": "Air quality is acceptable. However, there may be a risk for some people.",
            "health_implications": "Sensitive individuals may experience minor symptoms.",
            "cautionary_statement": "Sensitive people should consider reducing prolonged outdoor exertion.",
        }
    elif aqi <= 200:
        return {
            "level": "Unhealthy for Sensitive Groups",
            "color": "#ff7e00",
            "advice": "Members of sensitive groups may experience health effects.",
            "health_implications": "Increased likelihood of respiratory symptoms in sensitive individuals.",
            "cautionary_statement": "Sensitive groups should reduce outdoor activities.",
        }
    elif aqi <= 300:
        return {
            "level": "Unhealthy",
            "color": "#ff0000",
            "advice": "Everyone may begin to experience health effects.",
            "health_implications": "Increased aggravation of heart or lung disease.",
            "cautionary_statement": "Everyone should reduce prolonged outdoor exertion.",
        }
    elif aqi <= 400:
        return {
            "level": "Very Unhealthy",
            "color": "#8f3f97",
            "advice": "Health alert: everyone may experience serious health effects.",
            "health_implications": "Increased aggravation of heart or lung disease and premature mortality.",
            "cautionary_statement": "Avoid outdoor activities. Keep windows closed.",
        }
    else:
        return {
            "level": "Hazardous",
            "color": "#7e0023",
            "advice": "Health warnings of emergency conditions.",
            "health_implications": "Everyone is likely to be affected.",
            "cautionary_statement": "Remain indoors with windows closed. Avoid physical exertion.",
        }


# Training thread function
def training_thread(scrape=True, fetch_only=False):
    """Thread function for running the training process"""
    try:
        if scrape:
            base_url = "https://air-quality.com/country/india/3ffd900b?lang=en&standard=naqi_in"
            df = scrape_all_cities(base_url)
            if df.empty:
                raise ValueError("No data scraped. Check the source or network and retry.")
            previous = cached_data()
            with training_lock:
                retain_previous = not previous.empty and current_session().dataset_source != "default"
            if retain_previous:
                # Keep the last observed row for cities missing in this refresh.
                existing = len(df)
                df = pd.concat([df, previous], ignore_index=True)
                keys = df[["State", "City"]].astype(str).apply(lambda col: col.str.casefold())
                df = df.loc[~keys.duplicated()].reset_index(drop=True)
                with training_lock:
                    training_status["cached_retained"] = len(df) - existing
                    log_event(f"Retained {len(df) - existing} older city observations; timestamps identify them.")
            with training_lock:
                session = current_session()
                clear_model_state(session)
                session.dataset = df.copy(deep=True)
                session.dataset_source = "fresh"
                training_status["dataset_timestamp"] = dataset_timestamp(df)
                log_event("Fresh session data acquired.", "success", dataset_timestamp=training_status["dataset_timestamp"])
            df_clean = df.copy()

        else:
            df_clean = cached_data()
            if df_clean.empty:
                raise ValueError("Fetch latest AQI data or load the default dataset first.")
            with training_lock:
                training_status["dataset_timestamp"] = dataset_timestamp(df_clean)
                log_event(f"Reusing session dataset: {len(df_clean)} cities.", "success", dataset_timestamp=training_status["dataset_timestamp"])

        if fetch_only:
            with training_lock:
                training_status.update(current_phase="complete", current_step="Data ready for training", progress=100)
                log_event("Data extraction complete. Dataset ready for exploratory analysis and training.")
            return

        # Feature engineering
        with training_lock:
            training_status["current_phase"] = "feature_selection"
            training_status["current_step"] = "Creating additional features..."
            log_event("Creating additional features...")

        df_clean["AQI"] = pd.to_numeric(df_clean["AQI"], errors="coerce")
        df_clean = df_clean.dropna(subset=["AQI"])
        if len(df_clean) < 10:
            raise ValueError("At least 10 valid city records are required for model training.")
        raw_train, raw_test = train_test_split(df_clean, test_size=0.2, random_state=42)
        train_clean = handle_missing_values(raw_train.copy(), reference=raw_train)
        test_clean = handle_missing_values(raw_test.copy(), reference=raw_train)
        train_features, le_state, le_city, le_aqi_type, le_aqi_category = create_features(train_clean)
        test_features, *_ = create_features(test_clean)
        X_train, y_train, feature_names = prepare_features(train_features)
        X_test, y_test = test_features[feature_names], test_features["AQI"]
        if not feature_names:
            raise ValueError("No sufficiently available predictor measurements.")
        with training_lock:
            log_event(f"Features prepared: {len(feature_names)}; {len(X_train)} training / {len(X_test)} test observations.")
        scalers = {
            "StandardScaler": StandardScaler(),
            "MinMaxScaler": MinMaxScaler(),
            "RobustScaler": RobustScaler(),
            "PowerTransformer": PowerTransformer(method="yeo-johnson"),
        }
        scaler_results = {}
        for scaler_name, scaler in scalers.items():
            try:
                scores = cross_val_score(make_pipeline(clone(scaler), LinearRegression()), X_train,
                                         y_train, cv=5, scoring="neg_mean_squared_error", error_score="raise")
                scaler_results[scaler_name] = float(-scores.mean())
            except ValueError as exc:
                log_event(f"Scaler {scaler_name} skipped: {exc}", "warning")
        if not scaler_results:
            raise ValueError("No scaler could be evaluated.")
        best_scaler_name = min(scaler_results, key=scaler_results.get)
        best_scaler = scalers[best_scaler_name].fit(X_train)
        with training_lock:
            log_event(f"Best scaler selected by training-set cross-validation: {best_scaler_name}")

        # Define models to compare (CPU-compatible only)
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Lasso Regression": Lasso(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(random_state=42, n_jobs=2),
            "Extra Trees": ExtraTreesRegressor(random_state=42, n_jobs=2),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "AdaBoost": AdaBoostRegressor(random_state=42),
            "XGBoost": xgb.XGBRegressor(random_state=42, n_jobs=2),
            "LightGBM": lgb.LGBMRegressor(random_state=42, n_jobs=2, verbose=-1),
            "CatBoost": CatBoostRegressor(
                random_state=42, verbose=False, thread_count=2, allow_writing_files=False
            ),
            "KNN": KNeighborsRegressor(n_jobs=2),
        }

        # Model training
        with training_lock:
            training_status["current_phase"] = "training"
            training_status["progress"] = 50

        model_results = evaluate_models(
            models, X_train, X_test, y_train, y_test, best_scaler
        )

        # DNN model and stacked models removed as they're not CPU-friendly for this application

        # Create results DataFrame
        results_df = pd.DataFrame(
            {
                name: {
                    "MSE": result["MSE"],
                    "MAE": result["MAE"],
                    "R2": result["R2"],
                    "CV_MSE": result["CV_MSE"],
                }
                for name, result in model_results.items()
            }
        ).T

        # Sort by MSE
        results_df = results_df.sort_values("MSE")

        # Get best model
        best_model_name = results_df.index[0]
        best_model = model_results[best_model_name]["model"]
        best_mse = results_df.loc[best_model_name, "MSE"]
        best_mae = results_df.loc[best_model_name, "MAE"]
        best_r2 = results_df.loc[best_model_name, "R2"]

        with training_lock:
            training_status["feature_importances"] = []

        # Get feature importance for tree-based models
        if hasattr(best_model, "feature_importances_"):
            importance_df = get_feature_importance(best_model, feature_names)
            if importance_df is not None:
                feature_importances = []
                for _, row in importance_df.head(10).iterrows():
                    feature_importances.append(
                        {
                            "feature": row["Feature"],
                            "importance": float(row["Importance"]),
                        }
                    )
                with training_lock:
                    training_status["feature_importances"] = feature_importances

        # Save the best model
        encoders = {
            "state": le_state,
            "city": le_city,
            "aqi_type": le_aqi_type,
            "aqi_category": le_aqi_category,
        }
        trained_models = {name: result["model"] for name, result in model_results.items()}
        save_model(
            best_model,
            best_model_name,
            best_scaler,
            feature_names,
            encoders,
            all_models=trained_models,
            ranked_names=list(results_df.index),
        )

        # Update training status
        with training_lock:
            training_status["current_phase"] = "complete"
            training_status["progress"] = 100
            training_status["current_step"] = "Training complete!"
            training_status["training_complete"] = True
            training_status["best_model"] = best_model_name
            training_status["model_metrics"] = {
                "mse": best_mse,
                "mae": best_mae,
                "r2": best_r2,
            }
            current_session().evaluation = {
                "train_count": len(X_train), "test_count": len(X_test), "cv_folds": 5,
                "scaler": best_scaler_name, "scaler_scores": scaler_results,
                "features": feature_names, "dataset_timestamp": dataset_timestamp(df_clean),
                "best_model": best_model_name,
            }
            actual = [float(x) for x in y_test]
            cities = raw_test.loc[y_test.index, "City"].astype(str).tolist()
            current_session().diagnostics = {
                name: {"actual": actual, "predicted": result["PREDICTIONS"], "cities": cities,
                       "residuals": [a-p for a,p in zip(actual,result["PREDICTIONS"])]}
                for name, result in model_results.items()
            }
            training_status["all_models_data"] = {}
            # Store all models data for results page
            for name, result in model_results.items():
                training_status["all_models_data"][name] = {
                    "mse": result["MSE"],
                    "mae": result["MAE"],
                    "rmse": float(np.sqrt(result["MSE"])),
                    "cv_std": result["CV_STD"],
                    "test_count": len(y_test),
                    "r2": result["R2"],
                    "model_type": result["model_type"],
                    "cv_mse": result["CV_MSE"],
                }
            log_event("Training complete!")
            log_event(f"Best model: {best_model_name}")
            log_event(f"MSE: {best_mse:.4f}")
            log_event(f"MAE: {best_mae:.4f}")
            log_event(f"R2: {best_r2:.4f}")

    except Exception as e:
        with training_lock:
            training_status["current_phase"] = "idle"
            training_status["current_step"] = f"Error: {str(e)}"
            log_event(f"Error: {str(e)}", "error")


@app.route("/assets/plotly.js")
def plotly_js():
    return send_file(Path(go.__file__).parents[1] / "package_data" / "plotly.min.js", mimetype="application/javascript", max_age=86400)

@app.route("/")
@app.route("/prediction")
@app.route("/loading")
@app.route("/results")
def index():
    token = create_session()
    if token is None:
        return "Dashboard capacity reached. Please try again shortly.", 503
    return render_template("dashboard.html", dashboard_session=token), 200, {"Cache-Control": "no-store"}

@app.route("/api/model_status")
@app.route("/api/model_info")
def model_status():
    name = selected_model()
    if not name:
        return jsonify(success=False, message="No trained model available.")
    with training_lock:
        return jsonify(success=True, **current_session().model_metadata, training_complete=True)

@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict AQI based on input data"""
    try:
        # Get input data
        input_data = request.get_json(silent=True) or {}

        best_model_name = selected_model()
        if not best_model_name:
            return jsonify(success=False, error="Train a model first.")
        requested_model = input_data.get("model_name")
        model_name = str(requested_model).strip() if requested_model else best_model_name
        try:
            model, scaler, feature_names, encoders = load_model(model_name)
        except ValueError as exc:
            return jsonify(success=False, error=str(exc)), 400
        mapping = {"PM2.5": "PM2_5", "PM10": "PM10", "O3": "O3", "SO2": "SO2",
                   "CO": "CO", "NO2": "NO2", "Wind Speed": "Wind Speed", "Humidity": "Humidity",
                   "Temperature": "Temp"}
        prepared_input = {"State": "Unknown", "City": "Unknown", "AQI Type": "Unknown", "AQI": 0}
        for field, key in mapping.items():
            value = input_data.get(key)
            if value is None:
                if field in feature_names:
                    return jsonify(success=False, error=f"Missing required field: {key}"), 400
                prepared_input[field] = np.nan
            else:
                value = float(value)
                if not np.isfinite(value):
                    return jsonify(success=False, error=f"Invalid value for {key}"), 400
                prepared_input[field] = value

        # Make prediction
        prediction = predict_aqi(prepared_input, model, scaler, feature_names, encoders)

        # Get AQI type and color
        aqi_type = get_aqi_type(prediction)
        aqi_color = get_aqi_color(prediction)

        # Get AQI advice
        aqi_advice = get_aqi_advice(prediction)
        aqi_advice["level"] = aqi_type
        aqi_advice["color"] = aqi_color

        return jsonify(
            {
                "success": True,
                "prediction": round(float(prediction), 2),
                "aqi_type": aqi_type,
                "color": aqi_color,
                "model_name": model_name,
                "advice": aqi_advice,
            }
        )
    except Exception as e:
        return jsonify(
            {"success": False, "error": f"Error making prediction: {str(e)}"}
        )


@app.route("/api/eda")
def dataset_eda():
    with training_lock:
        session = current_session()
        if session.eda_cache is not None:
            return jsonify(session.eda_cache)
        source_dataset = session.dataset
        df = source_dataset.copy(deep=True)
    metrics = ["AQI", *MEASUREMENTS]
    if df.empty:
        return jsonify(success=True, count=0, stats=[], correlations=[], paired_counts=[])
    numeric = df.reindex(columns=metrics).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    n = len(df)
    def finite(value):
        return float(value) if pd.notna(value) and np.isfinite(value) else None
    stats = []
    for name in metrics:
        values = numeric[name].dropna()
        count = len(values)
        stats.append({"field": name, "count": count, "missing": n-count,
                      "coverage": 100*count/n, "mean": finite(values.mean()), "std": finite(values.std()),
                      "min": finite(values.min()), "q1": finite(values.quantile(.25)),
                      "median": finite(values.median()), "q3": finite(values.quantile(.75)), "max": finite(values.max())})
    minimum_pairs = max(10, int(np.ceil(.10*n)))
    corr = numeric.corr(min_periods=minimum_pairs)
    pairs = numeric.notna().astype(int).T.dot(numeric.notna().astype(int))
    valid = df.assign(AQI=numeric["AQI"]).dropna(subset=["AQI"])
    payload = {"success": True, "count": n, "stats": stats, "fields": metrics,
               "correlations": json.loads(corr.to_json(orient="values")), "paired_counts": pairs.values.tolist(),
               "min_pairs": minimum_pairs, "categories": valid["AQI Type"].fillna("Unknown").value_counts().to_dict(),
               "highest": records(valid.nlargest(10, "AQI")[["City", "State", "AQI"]]),
               "lowest": records(valid.nsmallest(10, "AQI")[["City", "State", "AQI"]]),
               "dataset_timestamp": dataset_timestamp(df)}
    with training_lock:
        if current_session().dataset is source_dataset:
            current_session().eda_cache = payload
    return jsonify(payload)

@app.route("/api/model_diagnostics")
def model_diagnostics():
    with training_lock:
        session = current_session()
        return jsonify(success=True, evaluation=session.evaluation, models=session.diagnostics)

@app.route("/api/dataset_cities")
def dataset_cities():
    with training_lock:
        session = current_session()
        df = session.dataset.copy(deep=True)
        source = session.dataset_source
    return jsonify(success=True, cities=records(df), dataset_timestamp=dataset_timestamp(df), data_source=source)

@app.route("/api/use_default_dataset", methods=["POST"])
def use_default_dataset():
    session = current_session()
    if not session.job_lock.acquire(blocking=False):
        return jsonify(success=False, message="A job is already running."), 409
    try:
        df = load_default_dataset()
        if df.empty:
            return jsonify(success=False, message="Default dataset (data/AQI_Data.csv) is unavailable."), 404
        with training_lock:
            clear_model_state(session)
            session.dataset = df.copy(deep=True)
            session.dataset_source = "default"
            training_status.update(
                current_phase="idle",
                current_step=f"Default dataset ready ({len(df)} cities)",
                progress=0,
                attempted=0,
                discovered=0,
                cities=[],
                states_total=0,
                states_done=0,
                states_failed=0,
                failed=0,
                partial=0,
                cached_retained=0,
                data_source="default",
                dataset_timestamp=dataset_timestamp(df),
            )
            log_event(f"Loaded default dataset (data/AQI_Data.csv): {len(df)} cities.", "info")
        return jsonify(success=True, count=len(df), data_source="default", dataset_timestamp=dataset_timestamp(df))
    finally:
        session.job_lock.release()

@app.route("/api/city_data/<city_name>")
def get_city_data(city_name):
    df = cached_data()
    if not df.empty:
        match = df[df["City"].str.contains(city_name, case=False, na=False, regex=False)]
        if not match.empty:
            return jsonify(success=True, data=records(match.head(1))[0])
    return jsonify(success=False, error="City not found.")

def launch_job(scrape, fetch_only):
    session = current_session()
    if not session.job_lock.acquire(blocking=False):
        return jsonify(success=False, message="A job is already running."), 409
    if not active_jobs.acquire(blocking=False):
        session.job_lock.release()
        return jsonify(success=False, message="Server is at job capacity. Try again shortly."), 429
    try:
        df = cached_data()
        valid_cache = not df.empty and "AQI" in df and pd.to_numeric(df["AQI"], errors="coerce").notna().any()
        if scrape is None:
            scrape = not valid_cache
        if not scrape and not valid_cache:
            active_jobs.release()
            session.job_lock.release()
            return jsonify(success=False, message="Fetch latest AQI data or load the default dataset first."), 400
        with training_lock:
            data_source = "fresh" if scrape else (session.dataset_source or "saved")
            training_status.update(busy=True, current_phase="gathering" if scrape else "feature_selection",
                                   current_step="Starting..." if scrape else "Reusing session dataset...",
                                   progress=0, logs=[], events=[], attempted=0, discovered=0, cities=[], live_models={},
                                   states_total=0, states_done=0, states_failed=0, failed=0, partial=0,
                                   cached_retained=0, data_source=data_source,
                                   dataset_timestamp=dataset_timestamp(df))
        def worker():
            context = session_context.set(session)
            try:
                training_thread(scrape, fetch_only)
            finally:
                with session.lock:
                    session.status["busy"] = False
                    session.last_seen = time.monotonic()
                session.job_lock.release()
                active_jobs.release()
                session_context.reset(context)
        threading.Thread(target=worker, daemon=True).start()
        return jsonify(success=True, message="Job started.", data_source=data_source), 202
    except Exception:
        session.job_lock.release()
        active_jobs.release()
        raise

@app.route("/api/start_phase", methods=["POST"])
def start_phase():
    options = request.get_json(silent=True) or {}
    return launch_job(False if options.get("phase") == "train" else None, False)

@app.route("/api/reset_training", methods=["POST"])
def reset_training():
    return launch_job(None, False)

@app.route("/api/refresh_data", methods=["POST"])
def refresh_data():
    return launch_job(True, True)

@app.route("/api/training_status")
def training_status_api():
    with training_lock:
        return jsonify(dict(training_status))

@app.route("/api/model_comparison_chart")
def model_comparison_chart():
    """Generate and return a model comparison chart"""
    try:
        # Check if we have model results
        if not training_status["all_models_data"]:
            return jsonify(
                {
                    "success": False,
                    "error": "No model results available. Please train models first.",
                }
            )

        # Create a comparison chart
        models_data = training_status["all_models_data"]
        model_names = list(models_data.keys())
        mse_values = [models_data[name]["mse"] for name in model_names]
        mae_values = [models_data[name]["mae"] for name in model_names]
        r2_values = [models_data[name]["r2"] for name in model_names]

        # Create figure
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "MSE Comparison",
                "MAE Comparison",
                "R² Comparison",
                "Model Overview",
            ),
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"type": "table"}],
            ],
        )

        # MSE
        fig.add_trace(
            go.Bar(x=model_names, y=mse_values, marker_color="lightblue", name="MSE"),
            row=1,
            col=1,
        )

        # MAE
        fig.add_trace(
            go.Bar(x=model_names, y=mae_values, marker_color="lightgreen", name="MAE"),
            row=1,
            col=2,
        )

        # R2
        fig.add_trace(
            go.Bar(x=model_names, y=r2_values, marker_color="lightcoral", name="R²"),
            row=2,
            col=1,
        )

        # Table
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["Model", "MSE", "MAE", "R²"],
                    fill_color="lightgrey",
                    align="left",
                ),
                cells=dict(
                    values=[
                        model_names,
                        [f"{val:.4f}" for val in mse_values],
                        [f"{val:.4f}" for val in mae_values],
                        [f"{val:.4f}" for val in r2_values],
                    ],
                    fill_color="white",
                    align="left",
                ),
            ),
            row=2,
            col=2,
        )

        fig.update_layout(
            height=800, showlegend=False, title_text="Model Performance Comparison"
        )

        return jsonify(success=True, chart_data=json.loads(fig.to_json()), format="plotly")
    except Exception as e:
        return jsonify({"success": False, "error": f"Error generating chart: {str(e)}"})


# Main entry point
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
