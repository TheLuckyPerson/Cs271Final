
import pandas as pd
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent

MANIFESTS = {
    "baseline": ROOT / "baseline_manifest.csv",
    "cnn_ai_ld": ROOT / "cnn_ai_ld_manifest.csv",
    "cnn_ai_sd": ROOT / "cnn_ai_sd_manifest.csv"
}

def get_hash(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

for name, manifest_path in MANIFESTS.items():
    df = pd.read_csv(manifest_path)
    hashes_by_split = defaultdict(list)

    for _, row in df.iterrows():
        image_path = Path(row["path"])

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            print(f"Missing file: {image_path}")
            continue

        image_hash = get_hash(image_path)
        hashes_by_split[image_hash].append(row["split"])

    cross_split_duplicates = {
        image_hash: splits
        for image_hash, splits in hashes_by_split.items()
        if len(set(splits)) > 1
    }

    print(f"\n{name}")
    print(f"Unique images: {len(hashes_by_split)}")
    print(f"Cross-split duplicate groups: {len(cross_split_duplicates)}")

    for image_hash, splits in list(cross_split_duplicates.items())[:10]:
        print(f"Duplicate hash: {image_hash}, splits: {splits}")
