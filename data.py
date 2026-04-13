import xarray as xr
import os
import shutil

# =========================
# CONFIG
# =========================
DATA_DIR = "D:/FINALYR PROJECT"

IN_ZARR  = f"{DATA_DIR}/indibench_raw.zarr"
OUT_ZARR = f"{DATA_DIR}/india_surface_10y_coarse.zarr"

START_DATE = "2008-01-01"
END_DATE   = "2017-12-31"

COARSEN_FACTOR = 4
PRESSURE_LEVEL = 850.0

# =========================
# LOAD DATA
# =========================
print("Opening dataset...")
ds = xr.open_zarr(IN_ZARR, consolidated=False)

print("Original dataset loaded")

# =========================
# TIME SLICE
# =========================
print("Selecting 10 years (2008–2017)...")
ds = ds.sel(time=slice(START_DATE, END_DATE))

# =========================
# SELECT VARIABLES
# =========================
print("Selecting surface variables and RH at 850 hPa...")

ds = xr.Dataset(
    {
        "APCP": ds["APCP"],
        "LAND": ds["LAND"],
        "PRMSL": ds["PRMSL"],
        "TMP": ds["TMP"],
        "UGRD": ds["UGRD"],
        "VGRD": ds["VGRD"],
        "RH": ds["RH"].sel(isobaricInhPa=PRESSURE_LEVEL),
    }
)

# =========================
# SPATIAL COARSENING
# =========================
print("Applying spatial coarsening (4x4)...")
ds = ds.coarsen(
    latitude=COARSEN_FACTOR,
    longitude=COARSEN_FACTOR,
    boundary="trim"
).mean()

# =========================
# RECHUNK
# =========================
print("Rechunking safely...")
ds = ds.chunk(
    {
        "time": 24,
        "latitude": 16,
        "longitude": 16
    }
)

print("Final dataset:")
print(ds)

# =========================
# 🔥 CLEAR ALL ENCODINGS 🔥
# =========================
for var in ds.variables:
    ds[var].encoding = {}

# =========================
# REMOVE OLD OUTPUT
# =========================
if os.path.exists(OUT_ZARR):
    print("Removing existing output...")
    shutil.rmtree(OUT_ZARR)

# =========================
# SAVE (THIS WILL WORK)
# =========================
print("Saving clean Zarr dataset...")
ds.to_zarr(
    OUT_ZARR,
    mode="w",
    consolidated=False,
    safe_chunks=False,   # 🔑 required
    compute=True
)

print("\n✅ SUCCESS")
print(f"Saved to: {OUT_ZARR}")
