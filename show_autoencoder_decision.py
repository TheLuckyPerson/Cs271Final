
import csv
import random
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "baseline_manifest.csv"
AE_MODEL_PATH = ROOT / "baseline_autoencoder.pth"
CNN_MODEL_PATH = ROOT / "baseline_cnn.pth"
THRESHOLD_PATH = ROOT / "baseline_threshold.npy"

IMAGE_SIZE = 64
NUM_IMAGES = 12

device = torch.device("cpu")

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class VanillaCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

with MANIFEST.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

test_rows = [row for row in rows if row["split"] == "test"]
selected = random.sample(test_rows, min(NUM_IMAGES, len(test_rows)))

autoencoder = Autoencoder().to(device)
autoencoder.load_state_dict(
    torch.load(AE_MODEL_PATH, map_location=device)
)
autoencoder.eval()

cnn = VanillaCNN().to(device)
cnn.load_state_dict(
    torch.load(CNN_MODEL_PATH, map_location=device)
)
cnn.eval()

threshold = float(np.load(THRESHOLD_PATH))


fig, axes = plt.subplots(2, 2, figsize=(16, 16))
axes = axes.flatten()

ae_correct = 0
cnn_correct = 0

for ax, row in zip(axes, selected[:4]):
    image = Image.open(row["path"]).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        reconstruction = autoencoder(tensor)
        reconstruction_error = torch.mean(
            (tensor - reconstruction) ** 2
        ).item()

        cnn_outputs = cnn(tensor)
        cnn_probabilities = torch.softmax(cnn_outputs, dim=1)
        cnn_prediction = cnn_outputs.argmax(dim=1).item()
        ai_probability = cnn_probabilities[0, 1].item()

    ae_prediction = "AI" if reconstruction_error > threshold else "Human"
    cnn_prediction = "AI" if cnn_prediction == 1 else "Human"
    actual = "Human" if row["label"].lower() in ("human", "real") else "AI"

    ae_match = ae_prediction == actual
    cnn_match = cnn_prediction == actual

    ae_correct += ae_match
    cnn_correct += cnn_match

    ax.imshow(image)
    ax.axis("off")

    details = (
        f"Actual: {actual}\n"
        f"Autoencoder: {ae_prediction} | "
        f"{'Correct' if ae_match else 'Wrong'}\n"
        f"Reconstruction error: {reconstruction_error:.5f}\n"
        f"CNN: {cnn_prediction} | "
        f"{'Correct' if cnn_match else 'Wrong'}\n"
        f"CNN AI probability: {ai_probability:.1%}"
    )

    ax.text(
        0.5, -0.08, details,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9)
    )

plt.suptitle(
    f"Model Comparison | Autoencoder: {ae_correct}/{4} correct | "
    f"CNN: {cnn_correct}/{4} correct",
    fontsize=16,
    y=0.98
)

plt.subplots_adjust(
    left=0.05,
    right=0.95,
    top=0.90,
    bottom=0.08,
    hspace=0.65,
    wspace=0.25
)

plt.show()
