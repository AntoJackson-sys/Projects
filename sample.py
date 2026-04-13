import xarray as xr
import pandas as pd
from pathlib import Path

# Path to dataset
ZARR_PATH = Path(r"D:\FINALYR PROJECT\indibench_raw.zarr")

# Output folder
OUTPUT_DIR = Path("excel_samples")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
ds = xr.open_zarr(ZARR_PATH)

# Variables to export (data variables only)
variables = list(ds.data_vars)

# Loop through each variable
for var in variables:
    print(f"Exporting sample for {var}...")

    # Take a small representative sample
    sample = ds[var].isel(time=0).sel(
        latitude=slice(8, 15),
        longitude=slice(75, 82)
    )

    # Convert to DataFrame
    df = sample.to_dataframe().reset_index()

    # Save to Excel
    file_path = OUTPUT_DIR / f"{var}_sample.xlsx"
    df.to_excel(file_path, index=False)

print("All variable samples exported successfully.")
