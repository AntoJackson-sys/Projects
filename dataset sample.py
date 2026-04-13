import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
ds = xr.open_zarr(r"D:\FINALYR PROJECT\indibench_raw.zarr")

# Select small sample (1 time step + small grid)
sample = ds.isel(time=0, latitude=slice(0,2), longitude=slice(0,2))

# Convert to dataframe
df = sample.to_dataframe().reset_index()

# Select meteorological variables
columns = ['APCP','LAND','PRMSL','TMP','UGRD','VGRD','RH']
df_sample = df[columns].head(5)

print("\nDataset Sample:\n")
print(df_sample)

# Save CSV
df_sample.to_csv("dataset_sample.csv", index=False)

# Create table image
fig, ax = plt.subplots(figsize=(8,3))
ax.axis('off')

table = ax.table(
    cellText=df_sample.values,
    colLabels=df_sample.columns,
    loc='center'
)

table.scale(1,1.5)

plt.savefig("dataset_sample.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Dataset sample saved successfully")