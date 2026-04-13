import xarray as xr
import os

# =========================
# CONFIG
# =========================
DATA_DIR = "D:/FINALYR PROJECT"

ZARR_PATH = f"{DATA_DIR}/india_surface_10y_coarse.zarr"
MEAN_PATH = f"{DATA_DIR}/stats_mean.nc"
STD_PATH  = f"{DATA_DIR}/stats_std.nc"

# =========================
# LOAD DATA
# =========================
print("Opening coarsened dataset...")
ds = xr.open_zarr(ZARR_PATH, consolidated=False)

print("Dataset loaded:")
print(ds)

# =========================
# COMPUTE STATS
# =========================
print("\nComputing mean (over time, lat, lon)...")
mean_ds = ds.mean(dim=("time", "latitude", "longitude"))

print("Computing std (over time, lat, lon)...")
std_ds = ds.std(dim=("time", "latitude", "longitude"))

# =========================
# SAVE STATS
# =========================
print("\nSaving statistics...")

if os.path.exists(MEAN_PATH):
    os.remove(MEAN_PATH)

if os.path.exists(STD_PATH):
    os.remove(STD_PATH)

mean_ds.to_netcdf(MEAN_PATH)
std_ds.to_netcdf(STD_PATH)

print("\n✅ STATS COMPUTED SUCCESSFULLY")
print(f"Mean saved to: {MEAN_PATH}")
print(f"Std  saved to: {STD_PATH}")
