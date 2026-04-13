import torch
from model import WeatherCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = WeatherCNN(input_steps=4, num_vars=7).to(DEVICE)

checkpoint = torch.load(
    "weather_cnn_epoch_10.pth",  # last epoch you already saved
    map_location=DEVICE
)

model.load_state_dict(checkpoint)
model.eval()

torch.save(model.state_dict(), "D:/FINALYR PROJECT/weather_cnn_final.pt")
print("✅ Model saved safely (no training)")
