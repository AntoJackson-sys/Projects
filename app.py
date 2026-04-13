import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from datetime import date, timedelta
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PRED_PATH = BASE_DIR / "prediction_real.npy"
ZARR_PATH = Path(r"D:\FINALYR PROJECT\indibench_raw.zarr")


st.set_page_config(
    page_title="Weather Forecast Prediction Using Machine Learning",
    layout="wide"
)


st.title("Weather Forecast Prediction System")
st.subheader("Machine Learning–Based Short-Term Weather Forecast (India Region)")

st.markdown("""
This application combines:

- CNN-based spatial weather forecasting  
- Location-based temperature extraction using latitude and longitude  

Designed for academic and research demonstration.
""")

st.divider()

LOCATIONS = {
    "New Delhi": (28.6139, 77.2090),
    "Tamil Nadu (Chennai)": (13.0827, 80.2707),
    "Mumbai, Maharashtra": (19.0760, 72.8777),
    "Bengaluru, Karnataka": (12.9716, 77.5946),
    "Hyderabad, Telangana": (17.3850, 78.4867),
    "Kolkata, West Bengal": (22.5726, 88.3639),
    "Kerala (Thiruvananthapuram)": (8.5241, 76.9366),
}

@st.cache_data
def load_climate_data():
    return xr.open_zarr(ZARR_PATH)


st.subheader("Location-Based Temperature (Historical)")

location_option = st.selectbox(
    "Select a Location",
    ["Custom Coordinates"] + list(LOCATIONS.keys())
)

lat, lon = 28.6, 77.2
if location_option != "Custom Coordinates":
    lat, lon = LOCATIONS[location_option]

lat = st.number_input("Latitude (°N)", 6.0, 37.0, float(lat), 0.1)
lon = st.number_input("Longitude (°E)", 66.0, 97.5, float(lon), 0.1)



if st.button("Get Temperature"):

    if not ZARR_PATH.exists():
        st.error("Climate dataset not found.")
    else:
        ds = load_climate_data()

        hist_temp_c = (
            ds.TMP
            .sel(latitude=lat, longitude=lon, method="nearest")
            .mean()
            - 273.15
        )

        hist_temp_c = float(hist_temp_c.values)

        st.success(
            f"Location: {location_option}\n\n"
            f"Coordinates:\n"
            f"Latitude: {lat}\n"
            f"Longitude: {lon}\n\n"
            f"Historical Average Temperature:\n"
            f"{hist_temp_c:.2f} °C"
        )

        if hist_temp_c >= 30:
            st.warning("Climate Classification: Hot Region")
        elif hist_temp_c >= 20:
            st.info("Climate Classification: Moderate Region")
        else:
            st.info("Climate Classification: Cool Region")

st.divider()


lead_days = st.selectbox(
    "Select Forecast Horizon (Days Ahead)",
    options=[1, 2, 3],
    index=0
)

forecast_date = date.today() + timedelta(days=lead_days)
st.info(f"Forecasting weather for {forecast_date} (Day + {lead_days})")

if st.button("Run Weather Prediction Maps"):

    if not PRED_PATH.exists():
        st.error("Prediction file not found.")
    else:
        pred = np.load(PRED_PATH)

        variables = [
            ("APCP (Precipitation)", "Estimated rainfall intensity."),
            ("LAND (Land Fraction)", "Land vs ocean reference."),
            ("PRMSL (Pressure)", "Mean sea-level pressure."),
            ("TMP (Temperature)", "Spatial temperature pattern."),
            ("UGRD (Zonal Wind)", "East–west wind component."),
            ("VGRD (Meridional Wind)", "North–south wind component."),
            ("RH (Relative Humidity)", "Moisture content in air."),
        ]

        st.subheader("Predicted Weather Maps")

        cols = st.columns(3)
        for i, (var, desc) in enumerate(variables):
            with cols[i % 3]:
                fig, ax = plt.subplots()
                im = ax.imshow(pred[i], cmap="coolwarm")
                ax.axis("off")
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                st.pyplot(fig)
                st.caption(f"{var} – {desc}")

        st.warning("""
Disclaimer:
- Research-oriented ML demonstration
- Reliable for short-term spatial trends
- Not a substitute for IMD or ECMWF
""")

        st.success("Forecast visualization complete.")
# streamlit run "C:\Users\Anto Jackson\PycharmProjects\FINALYRP\src\app.py"