import torch
from torch.utils.data import Dataset
import xarray as xr
import numpy as np
from typing import Optional


class WeatherDataset(Dataset):
    """
    Efficient PyTorch Dataset for Weather Forecasting (Python 3.9 compatible)

    - Lazy Zarr loading (no RAM explosion)
    - On-the-fly normalization
    - Sliding temporal windows
    """

    def __init__(
        self,
        zarr_path: str,
        mean_path: str,
        std_path: str,
        input_steps: int = 4,
        lead_steps: int = 1,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
    ):
        super().__init__()

        # Open dataset lazily
        self.ds = xr.open_zarr(zarr_path, consolidated=False)

        # Load normalization stats (small, in-memory)
        self.mean = xr.open_dataset(mean_path)
        self.std = xr.open_dataset(std_path)

        self.vars = list(self.ds.data_vars.keys())

        self.input_steps = input_steps
        self.lead_steps = lead_steps

        self.start_idx = start_idx
        max_t = len(self.ds.time) - input_steps - lead_steps
        self.end_idx = end_idx if end_idx is not None else max_t

        assert self.end_idx > self.start_idx, "Invalid dataset index range"

    def __len__(self):
        return self.end_idx - self.start_idx

    def __getitem__(self, idx):
        t0 = self.start_idx + idx


        x_seq = []

        for t in range(self.input_steps):
            channels = []
            for v in self.vars:
                arr = self.ds[v].isel(time=t0 + t).values
                arr = (arr - self.mean[v].values) / (self.std[v].values + 1e-6)
                channels.append(arr)
            x_seq.append(np.stack(channels, axis=0))

        x = torch.from_numpy(np.stack(x_seq, axis=0)).float()


        target_t = t0 + self.input_steps + self.lead_steps - 1
        y_channels = []

        for v in self.vars:
            arr = self.ds[v].isel(time=target_t).values
            arr = (arr - self.mean[v].values) / (self.std[v].values + 1e-6)
            y_channels.append(arr)

        y = torch.from_numpy(np.stack(y_channels, axis=0)).float()

        return x, y



if __name__ == "__main__":
    ds = WeatherDataset(
        zarr_path="D:/FINALYR PROJECT/india_surface_10y_coarse.zarr",
        mean_path="D:/FINALYR PROJECT/stats_mean.nc",
        std_path="D:/FINALYR PROJECT/stats_std.nc",
        input_steps=4,
        lead_steps=1,
    )

    x, y = ds[0]
    print("X shape:", x.shape)  # (4, 7, 64, 64)
    print("Y shape:", y.shape)  # (7, 64, 64)
