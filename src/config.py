"""Project configuration and constants for Hanoi Air Quality Forecast."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Hanoi center coordinates (Hoan Kiem District)
HANOI_LAT = 21.0285
HANOI_LON = 105.8542
TIMEZONE = "Asia/Ho_Chi_Minh"

# Open-Meteo free APIs (no API key required)
OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

AIR_QUALITY_VARS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",  # May be unavailable on archive endpoint; handled safely
]

TARGET_COL = "pm2_5"
FORECAST_HORIZON_DAYS = 7

# Default file paths
RAW_DATA_PATH = DATA_RAW_DIR / "hanoi_air_weather_hourly.csv"
DAILY_FEATURES_PATH = DATA_PROCESSED_DIR / "hanoi_daily_features.csv"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.csv"
FORECAST_PATH = OUTPUTS_DIR / "forecast_7days.csv"
REPORT_PATH = OUTPUTS_DIR / "evaluation_report.json"

RANDOM_STATE = 42
