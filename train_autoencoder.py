
import csv
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cpu")
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 5

class ArtDataset(Dataset):
    def __init__(self, split):
        with open("baseline_manifest.csv", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        self.paths = [
            row["path"] for row in rows
            if row["split"] == split and row["label"] == "human"
        ]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        return image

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

train_data = ArtDataset("train")
validation_data = ArtDataset("validation")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = Autoencoder().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

print("Training images:", len(train_data))
print("Validation images:", len(validation_data))

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images in train_loader:
        images = images.to(DEVICE)

        optimizer.zero_grad()
        reconstructed = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(train_data)
    print(f"Epoch {epoch + 1}/{EPOCHS}, Loss: {average_loss:.6f}")

model.eval()
validation_errors = []

with torch.no_grad():
    for images in validation_loader:
        images = images.to(DEVICE)
        reconstructed = model(images)

        errors = ((images - reconstructed) ** 2).mean(dim=(1, 2, 3))
        validation_errors.extend(errors.cpu().numpy())

threshold = float(np.percentile(validation_errors, 95))

torch.save(model.state_dict(), "baseline_autoencoder.pth")
np.save("baseline_threshold.npy", threshold)

print("\nValidation reconstruction error:")
print("Mean:", np.mean(validation_errors))
print("95th percentile threshold:", threshold)
print("Saved baseline_autoencoder.pth")
print("Saved baseline_threshold.npy")
