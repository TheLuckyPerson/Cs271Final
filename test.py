
import os

ROOT = "AI-Art-dataset-main/data/raw/AI-ArtBench"

for split in ["train", "test"]:
    print(f"\n{split.upper()}")

    split_path = os.path.join(ROOT, split)

    for category in sorted(os.listdir(split_path)):
        folder = os.path.join(split_path, category)

        if os.path.isdir(folder):
            count = sum(
                1 for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            )
            print(f"{category}: {count}")
