import xarray as xr

# Load dataset
ds = xr.open_zarr("D:/FINALYR PROJECT/indibench_raw.zarr")

# Kelvin to Celsius
K_TO_C = 273.15

def get_temperature_by_location(lat, lon):
    """
    Finds average temperature (°C)
    for the nearest grid point of given latitude & longitude
    """
    temp_c = (
        ds.TMP
        .sel(latitude=lat, longitude=lon, method="nearest")
        .mean()
        - K_TO_C
    )
    return float(temp_c.values)

# -------- USER INPUT --------
lat = float(input("Enter Latitude: "))
lon = float(input("Enter Longitude: "))

temperature = get_temperature_by_location(lat, lon)

print(f"\nAverage Temperature at ({lat}, {lon}) is: {temperature:.2f} °C")
