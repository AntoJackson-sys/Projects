import xarray as xr

# ===============================
# 1. Load normalized dataset
# ===============================
ds = xr.open_zarr(
    "D:/FINALYR PROJECT/india_surface_20y.zarr",
    consolidated=False
)

# Load stats
mean = xr.open_dataset("D:/FINALYR PROJECT/stats_mean.nc")
std = xr.open_dataset("D:/FINALYR PROJECT/stats_std.nc")

# Normalize on the fly (safe)
ds = (ds - mean) / std

print("Dataset loaded & normalized")

# ===============================
# 2. Time-based splits
# ===============================
train_ds = ds.sel(time=slice("2000-01-01", "2015-12-31"))
val_ds   = ds.sel(time=slice("2016-01-01", "2017-12-31"))
test_ds  = ds.sel(time=slice("2018-01-01", "2019-12-31"))

print("\nTrain:", train_ds.sizes)
print("Val:  ", val_ds.sizes)
print("Test: ", test_ds.sizes)
