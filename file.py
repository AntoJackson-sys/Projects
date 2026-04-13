import xarray as xr
ds = xr.open_zarr(r"D:\FINALYR PROJECT\indibench_raw.zarr")
print(ds.latitude.values, ds.longitude.values)

