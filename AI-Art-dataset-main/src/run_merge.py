"""
Simple runner for architecture family merge
Processes images to 512×512 PNG RGB (matches Community Forensics)
"""

from merge_architecture_families import ArchitectureFamilyMerger

if __name__ == "__main__":
    # Configuration
    AIARTBENCH_PATH = "data/raw/AI-ArtBench"
    ARIA_PATH = "data/raw/ARIA"
    OUTPUT_PATH = "data/art_dataset"

    # Image processing settings
    TARGET_SIZE = (512, 512)  # Match Community Forensics dataset
    MIN_SIZE = 100  # Skip images smaller than this

    print("Starting Architecture Family Merge with Image Processing...")
    print(f"AI-ArtBench: {AIARTBENCH_PATH}")
    print(f"ARIA: {ARIA_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Target: {TARGET_SIZE[0]}×{TARGET_SIZE[1]} PNG RGB\n")

    merger = ArchitectureFamilyMerger(
        AIARTBENCH_PATH,
        ARIA_PATH,
        OUTPUT_PATH,
        target_size=TARGET_SIZE,
        min_size=MIN_SIZE
    )

    # Analyze datasets first
    print("Step 1: Analyzing datasets...")
    merger.analyze_datasets()

    # Perform merge with image processing
    print("\nStep 2: Merging datasets with image processing...")
    merger.merge()

    print("\n✓ Merge complete!")
    print(f"All images are 512×512 PNG RGB")
    print(f"Check the output at: {OUTPUT_PATH}")
