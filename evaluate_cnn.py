
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "cnn_ai_ld_manifest.csv"

MODEL_PATHS = {
    "CNN trained on AI_LD": ROOT / "cnn_ai_ld.pth",
    "CNN trained on AI_SD": ROOT / "cnn_ai_sd.pth"
}

IMAGE_SIZE = 64
BATCH_SIZE = 32
device = torch.device("cpu")


class ArtDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(row["path"]).convert("RGB")
        image = self.transform(image)
        label = 0 if row["label"] == "human" else 1
        return image, label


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


with MANIFEST.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

test_rows = [r for r in rows if r["split"] == "test"]

test_loader = DataLoader(
    ArtDataset(test_rows),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


def evaluate_model(model_name, model_path):
    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    model = VanillaCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    actual = []
    predicted = []
    ai_scores = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())
            ai_scores.extend(probabilities[:, 1].tolist())

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)
    auc = roc_auc_score(actual, ai_scores)

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    human_recognition = matrix[0, 0] / matrix[0].sum()
    false_positive_rate = matrix[0, 1] / matrix[0].sum()

    print("\nOverall test results")
    print(f"Accuracy:             {accuracy:.4f}")
    print(f"Precision:            {precision:.4f}")
    print(f"AI Recall:            {recall:.4f}")
    print(f"F1:                   {f1:.4f}")
    print(f"ROC-AUC:              {auc:.4f}")
    print(f"Human Recognition:    {human_recognition:.4f}")
    print(f"False Positive Rate:  {false_positive_rate:.4f}")

    print("\nConfusion matrix:")
    print(matrix)

    print("\nClassification report:")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Human", "AI"],
        zero_division=0
    ))

    results = defaultdict(lambda: {"actual": [], "predicted": []})

    for row, true_label, pred_label in zip(
            test_rows, actual, predicted
    ):
        category = row["category"]

        if category in ("AI_LD", "AI_SD"):
            group = category
        else:
            group = row["style"]

        results[group]["actual"].append(true_label)
        results[group]["predicted"].append(pred_label)

    print("\nResults by category:")

    for category, values in sorted(results.items()):
        if category in ("AI_LD", "AI_SD"):
            category_recall = recall_score(
                values["actual"],
                values["predicted"],
                zero_division=0
            )

            print(
                f"{category}: AI Recall: {category_recall:.4f} "
                f"({sum(values['predicted'])}/{len(values['actual'])})"
            )
        else:
            acceptance = sum(
                pred == 0 for pred in values["predicted"]
            ) / len(values["predicted"])

            print(
                f"{category}: Human Acceptance: {acceptance:.4f}"
            )


for model_name, model_path in MODEL_PATHS.items():
    if not model_path.exists():
        print(f"\nSkipping {model_name}: missing {model_path.name}")
        continue

    evaluate_model(model_name, model_path)
