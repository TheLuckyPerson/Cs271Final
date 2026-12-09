
import csv
import random
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "AI-Art-dataset-main" / "data" / "raw" / "AI-ArtBench"
BASELINE_MANIFEST = ROOT / "baseline_manifest.csv"

STYLES = [
    "art_nouveau",
    "baroque",
    "expressionism",
    "impressionism",
    "post_impressionism",
    "realism",
    "renaissance",
    "romanticism",
    "surrealism",
    "ukiyo_e"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42
AI_CATEGORIES = ["AI_LD", "AI_SD"]

with BASELINE_MANIFEST.open("r", newline="", encoding="utf-8") as f:
    baseline_rows = list(csv.DictReader(f))

human_rows = []
test_rows = []

for row in baseline_rows:
    split = row["split"].lower()
    label = row["label"].lower()

    if split in ("train", "validation") and label in ("human", "real"):
        human_rows.append({
            "split": split,
            "label": "human",
            "category": "human",
            "style": row["style"],
            "path": row["path"]
        })

    elif split == "test":
        test_rows.append({
            "split": "test",
            "label": "human" if label in ("human", "real") else "AI",
            "category": row["category"],
            "style": row["style"],
            "path": row["path"]
        })

for ai_category in AI_CATEGORIES:
    rows = list(human_rows) + list(test_rows)

    for style in STYLES:
        folder_style = "ukiyo-e" if style == "ukiyo_e" else style
        folder = DATA_DIR / "train" / f"{ai_category}_{folder_style}"

        if not folder.exists():
            raise FileNotFoundError(f"Missing dataset folder: {folder}")

        images = [
            str(path.resolve())
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        rng = random.Random(f"{SEED}_{ai_category}_{style}")
        rng.shuffle(images)

        if len(images) < 600:
            raise ValueError(
                f"Not enough images in {folder}: found {len(images)}, need 600"
            )

        for path in images[:500]:
            rows.append({
                "split": "train",
                "label": "AI",
                "category": f"{ai_category}_{folder_style}",
                "style": style,
                "path": path
            })

        for path in images[500:600]:
            rows.append({
                "split": "validation",
                "label": "AI",
                "category": f"{ai_category}_{folder_style}",
                "style": style,
                "path": path
            })

    output = ROOT / f"cnn_{ai_category.lower()}_manifest.csv"

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "label", "category", "style", "path"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {output.name}")

    counts = Counter((row["split"], row["label"]) for row in rows)

    print("Counts by split and label:")
    for split in ("train", "validation", "test"):
        for label in ("human", "AI"):
            print(f"{split:10} {label:6} {counts[(split, label)]}")

    print("\nTest categories:")
    for category, count in sorted(
            Counter(
                row["category"] for row in rows if row["split"] == "test"
            ).items()
    ):
        print(f"{category}: {count}")
