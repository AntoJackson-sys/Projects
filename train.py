import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from dataset import WeatherDataset
from model import WeatherCNN


# -----------------------------
# CONFIG
# -----------------------------
DATA_ZARR = "D:/FINALYR PROJECT/india_surface_10y_coarse.zarr"
MEAN_PATH = "D:/FINALYR PROJECT/stats_mean.nc"
STD_PATH  = "D:/FINALYR PROJECT/stats_std.nc"

BATCH_SIZE = 8          # safe + fast on RTX 4050
EPOCHS = 10
LR = 1e-4
INPUT_STEPS = 4
LEAD_STEPS = 1
NUM_WORKERS = 4         # Windows-safe
PIN_MEMORY = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("Using device:", DEVICE)

    # -----------------------------
    # DATASET
    # -----------------------------
    dataset = WeatherDataset(
        zarr_path=DATA_ZARR,
        mean_path=MEAN_PATH,
        std_path=STD_PATH,
        input_steps=INPUT_STEPS,
        lead_steps=LEAD_STEPS,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=True,
    )

    print("Dataset size:", len(dataset))
    print("Batches per epoch:", len(loader))

    # -----------------------------
    # MODEL
    # -----------------------------
    model = WeatherCNN(input_steps=INPUT_STEPS, num_vars=7).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler()

    # -----------------------------
    # TRAIN LOOP
    # -----------------------------
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}", ncols=100)

        for x, y in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                preds = model(x)
                loss = criterion(preds, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch} finished | Avg loss: {avg_loss:.6f}")

        torch.save(model.state_dict(), f"weather_cnn_epoch_{epoch}.pth")

    print(" Training complete")


# -----------------------------
# WINDOWS ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
