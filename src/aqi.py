"""US EPA PM2.5 -> AQI conversion utilities (updated 2024 EPA breakpoints)."""

from typing import Tuple

# (C_low, C_high, I_low, I_high, category, color_hex)
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good", "#00E400"),
    (9.1, 35.4, 51, 100, "Moderate", "#FFFF00"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups", "#FF7E00"),
    (55.5, 125.4, 151, 200, "Unhealthy", "#FF0000"),
    (125.5, 225.4, 201, 300, "Very Unhealthy", "#8F3F97"),
    (225.5, 500.4, 301, 500, "Hazardous", "#7E0023"),
]


def pm25_to_aqi(pm25: float) -> Tuple[int, str, str]:
    """Convert 24-hour average PM2.5 (µg/m³) to (AQI, category, color_hex)."""
    if pm25 is None or pm25 < 0:
        return 0, "Unknown", "#808080"

    c = round(float(pm25), 1)
    for c_low, c_high, i_low, i_high, category, color in PM25_BREAKPOINTS:
        if c_low <= c <= c_high:
            aqi = ((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low
            return int(round(aqi)), category, color

    return 500, "Hazardous", "#7E0023"
