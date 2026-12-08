
import csv
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

IMAGE_SIZE = 64
BATCH_SIZE = 32
DEVICE = torch.device("cpu")

class ArtDataset(Dataset):
    def __init__(self):
        with open("baseline_manifest.csv", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        self.rows = [row for row in rows if row["split"] == "test"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(row["path"]).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        label = 1 if row["label"] == "ai" else 0
        return image, label, row["category"]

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

dataset = ArtDataset()
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

model = Autoencoder().to(DEVICE)
model.load_state_dict(torch.load("baseline_autoencoder.pth", map_location=DEVICE))
model.eval()

threshold = float(np.load("baseline_threshold.npy"))

true_labels = []
predicted_labels = []
errors = []
categories = []

with torch.no_grad():
    for images, labels, batch_categories in loader:
        reconstructed = model(images.to(DEVICE))
        batch_errors = ((images.to(DEVICE) - reconstructed) ** 2).mean(dim=(1, 2, 3))

        errors.extend(batch_errors.numpy())
        true_labels.extend(labels.numpy())
        categories.extend(batch_categories)

predicted_labels = [1 if error > threshold else 0 for error in errors]

print("Threshold:", threshold)
print("\nOverall results")
print("Accuracy:", accuracy_score(true_labels, predicted_labels))
print("Precision:", precision_score(true_labels, predicted_labels, zero_division=0))
print("Recall:", recall_score(true_labels, predicted_labels, zero_division=0))
print("F1:", f1_score(true_labels, predicted_labels, zero_division=0))
print("ROC-AUC:", roc_auc_score(true_labels, errors))
print("\nConfusion matrix:")
print(confusion_matrix(true_labels, predicted_labels))
print("\nClassification report:")
print(classification_report(
    true_labels,
    predicted_labels,
    target_names=["Human", "AI"],
    zero_division=0
))

print("\nResults by category:")
for category in sorted(set(categories)):
    indices = [i for i, c in enumerate(categories) if c == category]
    category_labels = [true_labels[i] for i in indices]
    category_predictions = [predicted_labels[i] for i in indices]

    print(
        category,
        "Accuracy:", round(accuracy_score(category_labels, category_predictions), 4),
        "Recall:", round(recall_score(category_labels, category_predictions, zero_division=0), 4)
    )
