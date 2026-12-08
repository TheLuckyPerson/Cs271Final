
import os
import csv
import random

ROOT = "AI-Art-dataset-main/data/raw/AI-ArtBench"
OUTPUT = "baseline_manifest.csv"
SEED = 42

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

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
rng = random.Random(SEED)
rows = []

def get_images(split, category):
    folder = os.path.join(ROOT, split, category)
    return sorted(
        os.path.abspath(os.path.join(folder, f))
        for f in os.listdir(folder)
        if f.lower().endswith(EXTENSIONS)
    )

for style in STYLES:
    images = get_images("train", style)
    rng.shuffle(images)

    rows.extend(
        {"split": "train", "label": "human", "category": style,
         "style": style, "path": path}
        for path in images[:500]
    )

    rows.extend(
        {"split": "validation", "label": "human", "category": style,
         "style": style, "path": path}
        for path in images[500:600]
    )

    test_images = get_images("test", style)
    rng.shuffle(test_images)

    rows.extend(
        {"split": "test", "label": "human", "category": style,
         "style": style, "path": path}
        for path in test_images[:100]
    )

    for ai_type in ["AI_LD", "AI_SD"]:
        ai_style = "ukiyo-e" if style == "ukiyo_e" else style
        category = f"{ai_type}_{ai_style}"
        ai_images = get_images("test", category)
        rng.shuffle(ai_images)

        rows.extend(
            {"split": "test", "label": "ai", "category": ai_type,
             "style": style, "path": path}
            for path in ai_images[:200]
        )

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["split", "label", "category", "style", "path"]
    )
    writer.writeheader()
    writer.writerows(rows)

for split in ["train", "validation", "test"]:
    selected = [r for r in rows if r["split"] == split]
    human = sum(r["label"] == "human" for r in selected)
    ai = sum(r["label"] == "ai" for r in selected)
    print(f"{split}: {len(selected)} total | {human} human | {ai} AI")

print(f"\nSaved {OUTPUT}")
