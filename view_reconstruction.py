
import csv
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn

IMAGE_SIZE = 64
DEVICE = torch.device("cpu")

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

with open("baseline_manifest.csv", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

test_images = [
    row for row in rows
    if row["split"] == "test" and row["label"] == "ai"
]

sample = random.choice(test_images)

image = Image.open(sample["path"]).convert("RGB")
image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

original = np.asarray(image, dtype=np.float32) / 255.0
tensor = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0)

model = Autoencoder().to(DEVICE)
model.load_state_dict(torch.load("baseline_autoencoder.pth", map_location=DEVICE))
model.eval()

with torch.no_grad():
    reconstructed = model(tensor).squeeze(0)
    error = ((tensor.squeeze(0) - reconstructed) ** 2).mean().item()

reconstructed = reconstructed.permute(1, 2, 0).numpy()
threshold = float(np.load("baseline_threshold.npy"))

print("Category:", sample["category"])
print("Style:", sample["style"])
print("Reconstruction error:", error)
print("Human validation threshold:", threshold)
print("Flagged as anomaly:", error > threshold)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original AI Test Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(reconstructed)
plt.title("Autoencoder Reconstruction")
plt.axis("off")

plt.tight_layout()
plt.show()
