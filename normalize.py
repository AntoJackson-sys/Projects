import xarray as xr

# ===============================
# 1. Open ML-ready dataset
# ===============================
ds = xr.open_zarr(
    "D:/FINALYR PROJECT/india_surface_20y.zarr",
    consolidated=False
)

print("Opened ML-ready dataset")
print(ds)

# ===============================
# 2. Compute mean & std (LAZY, SAFE)
# ===============================
mean = ds.mean(dim=("time", "latitude", "longitude"))
std = ds.std(dim=("time", "latitude", "longitude"))

print("\nComputed mean & std (lazy)")

# ===============================
# 3. Save stats (IMPORTANT)
# ===============================
mean.to_netcdf("D:/FINALYR PROJECT/stats_mean.nc")
std.to_netcdf("D:/FINALYR PROJECT/stats_std.nc")

print("Saved stats_mean.nc and stats_std.nc")

# ===============================
# 4. Normalize (do NOT save yet)
# ===============================
ds_norm = (ds - mean) / std

print("\nNormalized dataset (in memory)")
print(ds_norm)
