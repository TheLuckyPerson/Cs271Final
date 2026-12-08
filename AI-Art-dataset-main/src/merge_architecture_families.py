"""
Merge AI-ArtBench and ARIA datasets by architecture family
Organizes datasets based on generative model architectures
Standardizes all images to 512×512 PNG RGB (matches Community Forensics dataset)
"""

import os
import sys
from pathlib import Path
from tqdm import tqdm
import json
import csv
from collections import defaultdict
from PIL import Image

# Enable Windows long path support
if sys.platform == 'win32':
    import ctypes
    try:
        # Try to enable long path support
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    except:
        pass  # If it fails, we'll rely on resolve() to handle paths


class ArchitectureFamilyMerger:
    def __init__(self, aiartbench_path, aria_path, output_path, target_size=(512, 512), min_size=100):
        """
        Args:
            aiartbench_path: Path to AI-ArtBench dataset
            aria_path: Path to ARIA dataset (already filtered)
            output_path: Path for merged dataset
            target_size: Resize all images to this size (default: 512×512)
            min_size: Skip images smaller than this (default: 100px)
        """
        self.aiartbench_path = Path(aiartbench_path)
        self.aria_path = Path(aria_path)
        self.output_path = Path(output_path)
        self.target_size = target_size
        self.min_size = min_size
        self.stats = defaultdict(lambda: {'real': 0, 'fake': 0, 'failed': 0, 'skipped': 0})
        self.metadata_records = []  # Store metadata for all images
        self.real_counter = 0  # Counter for real/human images (0_000001, 0_000002, etc.)
        self.fake_counter = 0  # Counter for fake/AI images (1_000001, 1_000002, etc.)

        # Architecture mapping for AI-ArtBench
        self.aiartbench_mapping = {
            'AI_LD': 'fake/latent_diffusion/original_ldm',
            'AI_SD': 'fake/latent_diffusion/stable_diffusion'
        }

        # Architecture mapping for ARIA
        self.aria_mapping = {
            'DreamStudio': 'fake/latent_diffusion/dreamstudio',
            'StarryAI': 'fake/latent_diffusion/starryai',
            'DALL-E': 'fake/dalle',
            'Midjourney': 'fake/midjourney'
        }

    def analyze_datasets(self):
        """Analyze both datasets before merging"""
        print("=" * 80)
        print("ANALYZING DATASETS")
        print("=" * 80)

        # Analyze AI-ArtBench
        print("\n[AI-ArtBench Structure]")
        print(f"Path: {self.aiartbench_path}")

        for split in ['train', 'test']:
            split_path = self.aiartbench_path / split
            if split_path.exists():
                print(f"\n{split.upper()}:")

                # Count real images
                real_path = split_path / 'real'
                if real_path.exists():
                    real_dirs = [d for d in real_path.iterdir() if d.is_dir()]
                    real_count = sum(len(list(d.glob('*.png')) + list(d.glob('*.jpg')))
                                   for d in real_dirs)
                    print(f"  Real (classical art): {real_count:,} images across {len(real_dirs)} styles")

                # Count fake images by model
                fake_path = split_path / 'fake'
                if fake_path.exists():
                    for model_prefix in ['AI_LD', 'AI_SD']:
                        model_dirs = [d for d in fake_path.iterdir()
                                    if d.is_dir() and d.name.startswith(model_prefix)]
                        model_count = sum(len(list(d.glob('*.png')) + list(d.glob('*.jpg')))
                                        for d in model_dirs)
                        model_name = 'Original LDM' if model_prefix == 'AI_LD' else 'Stable Diffusion'
                        if model_count > 0:
                            print(f"  Fake ({model_name}): {model_count:,} images across {len(model_dirs)} styles")

        # Analyze ARIA
        print("\n" + "-" * 80)
        print("\n[ARIA Structure]")
        print(f"Path: {self.aria_path}")

        # Count real images
        real_path = self.aria_path / 'REAL'
        if real_path.exists():
            for category_dir in real_path.iterdir():
                if category_dir.is_dir():
                    count = len(list(category_dir.glob('*.png')) + list(category_dir.glob('*.jpg')))
                    if count > 0:
                        print(f"  Real ({category_dir.name}): {count:,} images")

        # Count fake images by model
        fake_path = self.aria_path / 'FAKE'
        if fake_path.exists():
            for model_dir in fake_path.iterdir():
                if model_dir.is_dir():
                    count = len(list(model_dir.glob('*.png')) + list(model_dir.glob('*.jpg')))
                    if count > 0:
                        print(f"  Fake ({model_dir.name}): {count:,} images")

        print("\n" + "=" * 80)

    def merge(self):
        """
        Merge datasets into architecture family structure
        All images are resized to 512×512 PNG RGB
        """
        print("\n" + "=" * 80)
        print("MERGING DATASETS BY ARCHITECTURE FAMILY")
        print("=" * 80)
        print(f"Output: {self.output_path}")
        print(f"Target: {self.target_size[0]}×{self.target_size[1]} PNG RGB")
        print(f"Min size: {self.min_size}px\n")

        # Create output structure
        self.create_output_structure()

        # Merge AI-ArtBench
        print("\n[1/2] Processing AI-ArtBench...")
        self.merge_aiartbench()

        # Merge ARIA
        print("\n[2/2] Processing ARIA...")
        self.merge_aria()

        # Save outputs
        self.save_statistics()
        self.save_metadata()

        # Print summary
        self.print_summary()

    def create_output_structure(self):
        """Create the merged dataset directory structure"""
        # Simplified structure: real and fake folders directly in art_dataset
        directories = [
            'real/classical_art',
            'real/general_art',
            'real/illustrations',
            'fake/latent_diffusion/original_ldm',
            'fake/latent_diffusion/stable_diffusion',
            'fake/latent_diffusion/dreamstudio',
            'fake/latent_diffusion/starryai',
            'fake/dalle',
            'fake/midjourney'
        ]

        for dir_path in directories:
            (self.output_path / dir_path).mkdir(parents=True, exist_ok=True)

    def merge_aiartbench(self):
        """Merge AI-ArtBench dataset with image processing"""
        for split in ['train', 'test']:
            split_path = self.aiartbench_path / split
            if not split_path.exists():
                continue

            print(f"\nProcessing {split} split...")

            # Process real (human) images
            real_path = split_path / 'real'
            if real_path.exists():
                style_dirs = [d for d in real_path.iterdir() if d.is_dir()]
                for style_dir in tqdm(style_dirs, desc="  Classical art styles"):
                    images = list(style_dir.glob('*.png')) + list(style_dir.glob('*.jpg'))

                    for img_path in images:
                        # Save to real/classical_art
                        dest_dir = self.output_path / 'real' / 'classical_art'
                        # Use real counter for filename with 0_ prefix
                        self.real_counter += 1
                        new_name = f"0_{self.real_counter:06d}.png"
                        relative_path = f"real/classical_art/{new_name}"

                        # Create metadata entry
                        metadata_entry = {
                            'filename': new_name,
                            'original_filename': img_path.name,
                            'label': 'real',
                            'architecture_family': 'human',
                            'generator': 'classical_art',
                            'source_dataset': 'aiartbench',
                            'source_category': style_dir.name,
                            'relative_path': relative_path
                        }

                        if self.process_and_save_image(img_path, dest_dir / new_name, 'real/classical_art', metadata_entry):
                            self.stats['real/classical_art']['real'] += 1

            # Process fake (AI) images
            fake_path = split_path / 'fake'
            if fake_path.exists():
                model_dirs = [d for d in fake_path.iterdir() if d.is_dir()]

                for model_dir in tqdm(model_dirs, desc="  AI-generated images"):
                    # Determine architecture family
                    if model_dir.name.startswith('AI_LD_'):
                        arch_family = 'fake/latent_diffusion/original_ldm'
                        style_name = model_dir.name.replace('AI_LD_', '')
                    elif model_dir.name.startswith('AI_SD_'):
                        arch_family = 'fake/latent_diffusion/stable_diffusion'
                        style_name = model_dir.name.replace('AI_SD_', '')
                    else:
                        continue

                    images = list(model_dir.glob('*.png')) + list(model_dir.glob('*.jpg'))

                    for img_path in images:
                        dest_dir = self.output_path / arch_family
                        # Use fake counter for filename with 1_ prefix
                        self.fake_counter += 1
                        new_name = f"1_{self.fake_counter:06d}.png"
                        relative_path = f"{arch_family}/{new_name}"

                        # Extract generator from arch_family path
                        arch_parts = arch_family.split('/')
                        generator = arch_parts[-1]  # Get the last part (model name)

                        # Create metadata entry
                        metadata_entry = {
                            'filename': new_name,
                            'original_filename': img_path.name,
                            'label': 'fake',
                            'architecture_family': 'AI-generated',
                            'generator': generator,
                            'source_dataset': 'aiartbench',
                            'source_category': style_name,
                            'relative_path': relative_path
                        }

                        if self.process_and_save_image(img_path, dest_dir / new_name, arch_family, metadata_entry):
                            self.stats[arch_family]['fake'] += 1

    def merge_aria(self):
        """Merge ARIA dataset with image processing"""
        # Process real (human) images
        real_path = self.aria_path / 'REAL'
        if real_path.exists():
            category_dirs = [d for d in real_path.iterdir() if d.is_dir()]

            for category_dir in tqdm(category_dirs, desc="  Human-created art"):
                images = list(category_dir.glob('*.png')) + list(category_dir.glob('*.jpg'))

                for img_path in images:
                    # Determine destination folder based on category
                    # 'art' -> general_art, 'pixiv' -> illustrations
                    if category_dir.name.lower() == 'art':
                        dest_subfolder = 'general_art'
                        generator = 'general_art'
                    elif category_dir.name.lower() == 'pixiv':
                        dest_subfolder = 'illustrations'
                        generator = 'illustrations'
                    else:
                        # Default to general_art if unknown category
                        dest_subfolder = 'general_art'
                        generator = 'general_art'

                    dest_dir = self.output_path / 'real' / dest_subfolder
                    # Use real counter for filename with 0_ prefix
                    self.real_counter += 1
                    new_name = f"0_{self.real_counter:06d}.png"
                    relative_path = f"real/{dest_subfolder}/{new_name}"

                    # Create metadata entry
                    metadata_entry = {
                        'filename': new_name,
                        'original_filename': img_path.name,
                        'label': 'real',
                        'architecture_family': 'human',
                        'generator': generator,
                        'source_dataset': 'aria',
                        'source_category': category_dir.name,
                        'relative_path': relative_path
                    }

                    if self.process_and_save_image(img_path, dest_dir / new_name, f'real/{dest_subfolder}', metadata_entry):
                        self.stats[f'real/{dest_subfolder}']['real'] += 1

        # Process fake (AI) images by model
        fake_path = self.aria_path / 'FAKE'
        if fake_path.exists():
            model_dirs = [d for d in fake_path.iterdir() if d.is_dir()]

            for model_dir in tqdm(model_dirs, desc="  AI-generated images"):
                model_name = model_dir.name

                # Determine architecture family
                if model_name in self.aria_mapping:
                    arch_family = self.aria_mapping[model_name]
                else:
                    print(f"    WARNING: Unknown model '{model_name}', skipping...")
                    continue

                # Recursively find all images in model directory and subdirectories (IT2I, T2I, etc.)
                images = []
                for pattern in ['**/*.png', '**/*.jpg']:
                    images.extend(model_dir.glob(pattern))

                for img_path in images:
                    # Skip __MACOSX and other metadata directories
                    if '__MACOSX' in str(img_path):
                        continue

                    dest_dir = self.output_path / arch_family
                    # Use fake counter for filename with 1_ prefix
                    self.fake_counter += 1
                    new_name = f"1_{self.fake_counter:06d}.png"
                    relative_path = f"{arch_family}/{new_name}"

                    # Extract generator from arch_family path
                    arch_parts = arch_family.split('/')
                    generator = arch_parts[-1]  # Get the last part (model name)

                    # Determine source category (art vs pixiv, IT2I vs T2I)
                    path_parts = img_path.parts
                    source_category = model_name
                    if 'art' in path_parts and 'pixiv' not in path_parts:
                        source_category = f"{model_name}_art"
                    elif 'pixiv' in path_parts:
                        source_category = f"{model_name}_pixiv"

                    # Create metadata entry
                    metadata_entry = {
                        'filename': new_name,
                        'original_filename': img_path.name,
                        'label': 'fake',
                        'architecture_family': 'AI-generated',
                        'generator': generator,
                        'source_dataset': 'aria',
                        'source_category': source_category,
                        'relative_path': relative_path
                    }

                    if self.process_and_save_image(img_path, dest_dir / new_name, arch_family, metadata_entry):
                        self.stats[arch_family]['fake'] += 1

    def process_and_save_image(self, src_path, dest_path, category, metadata_entry):
        """
        Process image: resize to 512×512, convert to PNG RGB

        Args:
            src_path: Source image path
            dest_path: Destination path
            category: Category for stats tracking
            metadata_entry: Dict with metadata for this image

        Returns:
            True if successful, False otherwise
        """
        try:
            # Convert paths to absolute to handle Windows long path names
            src_path = Path(src_path).resolve()
            dest_path = Path(dest_path).resolve()

            # On Windows, use \\?\ prefix for long paths
            if sys.platform == 'win32':
                src_path_str = f"\\\\?\\{src_path}"
            else:
                src_path_str = str(src_path)

            # Open image
            img = Image.open(src_path_str)

            # Skip if too small
            if img.width < self.min_size or img.height < self.min_size:
                img.close()
                self.stats[category]['skipped'] += 1
                return False

            # Convert to RGB (handle transparency)
            if img.mode != 'RGB':
                if img.mode in ['RGBA', 'LA']:
                    # Create white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    if img.mode == 'RGBA':
                        background.paste(img, mask=img.split()[3])  # Use alpha channel
                    else:
                        background.paste(img, mask=img.split()[1])  # Use alpha channel
                    img = background
                else:
                    img = img.convert('RGB')

            # Resize to target size
            if img.size != self.target_size:
                img = img.resize(self.target_size, Image.LANCZOS)

            # Ensure destination has .png extension
            if not dest_path.suffix.lower() == '.png':
                dest_path = dest_path.with_suffix('.png')

            # Ensure parent directory exists
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            # On Windows, use \\?\ prefix for long paths when saving
            if sys.platform == 'win32':
                dest_path_str = f"\\\\?\\{dest_path}"
            else:
                dest_path_str = str(dest_path)

            # Save as PNG
            img.save(dest_path_str, 'PNG')
            img.close()

            # Store metadata on success
            self.metadata_records.append(metadata_entry)

            return True

        except Exception as e:
            self.stats[category]['failed'] += 1
            # Show just the filename in error, not full path
            filename = src_path.name if hasattr(src_path, 'name') else str(src_path)
            print(f"\n    ERROR: {filename} - {e}")
            return False

    def save_statistics(self):
        """Save merge statistics to JSON"""
        stats_file = self.output_path / 'merge_statistics.json'

        # Convert defaultdict to regular dict for JSON
        stats_dict = {
            'architecture_families': {},
            'totals': {'real': 0, 'fake': 0, 'failed': 0, 'skipped': 0, 'total': 0},
            'processing_config': {
                'target_size': self.target_size,
                'min_size': self.min_size,
                'format': 'PNG RGB'
            }
        }

        for key, counts in self.stats.items():
            stats_dict['architecture_families'][key] = counts
            stats_dict['totals']['real'] += counts['real']
            stats_dict['totals']['fake'] += counts['fake']
            stats_dict['totals']['failed'] += counts['failed']
            stats_dict['totals']['skipped'] += counts['skipped']

        stats_dict['totals']['total'] = (stats_dict['totals']['real'] +
                                         stats_dict['totals']['fake'])

        with open(stats_file, 'w') as f:
            json.dump(stats_dict, f, indent=2)

        print(f"\nStatistics saved to: {stats_file}")

    def save_metadata(self):
        """Save metadata to CSV"""
        metadata_file = self.output_path / 'metadata.csv'

        if not self.metadata_records:
            print("\nWarning: No metadata records to save")
            return

        # Define column order
        fieldnames = [
            'filename',
            'original_filename',
            'label',
            'architecture_family',
            'generator',
            'source_dataset',
            'source_category',
            'relative_path'
        ]

        # Write CSV
        with open(metadata_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.metadata_records)

        print(f"Metadata saved to: {metadata_file}")
        print(f"Total records: {len(self.metadata_records):,}")

    def print_summary(self):
        """Print merge summary"""
        print("\n" + "=" * 80)
        print("MERGE COMPLETE")
        print("=" * 80)

        print("\n[Dataset Summary]")

        # AI-Generated Images
        print("\n1. AI-Generated Images (Fake):")
        for model in ['original_ldm', 'stable_diffusion', 'dreamstudio', 'starryai']:
            key = f'fake/latent_diffusion/{model}'
            if key in self.stats:
                counts = self.stats[key]
                print(f"   {model:20s}: {counts['fake']:6,} images")

        for model in ['dalle', 'midjourney']:
            key = f'fake/{model}'
            if key in self.stats:
                counts = self.stats[key]
                print(f"   {model:20s}: {counts['fake']:6,} images")

        # Human Art
        print("\n2. Human-Created Images (Real):")
        for category in ['classical_art', 'general_art', 'illustrations']:
            key = f'real/{category}'
            if key in self.stats:
                counts = self.stats[key]
                print(f"   {category:20s}: {counts['real']:6,} images")

        # Overall totals
        total_real = sum(counts['real'] for counts in self.stats.values())
        total_fake = sum(counts['fake'] for counts in self.stats.values())
        total_failed = sum(counts['failed'] for counts in self.stats.values())
        total_skipped = sum(counts['skipped'] for counts in self.stats.values())
        grand_total = total_real + total_fake

        print("\n" + "-" * 80)
        print(f"{'TOTAL':22s}: {total_real:6,} real | {total_fake:6,} fake | {grand_total:6,} total")

        if total_failed > 0 or total_skipped > 0:
            print(f"\nProcessing Issues:")
            if total_skipped > 0:
                print(f"  Skipped (too small): {total_skipped:,}")
            if total_failed > 0:
                print(f"  Failed (errors): {total_failed:,}")

        print("\n" + "=" * 80)
        print(f"Output: {self.output_path}")
        print(f"Format: All images are 512×512 PNG RGB (matches Community Forensics)")
        print(f"\nFiles created:")
        print(f"  - metadata.csv: Complete provenance info for all images")
        print(f"  - merge_statistics.json: Processing statistics")

        # Print directory structure
        print("\n[Directory Structure]")
        print("""
art_dataset/
├── real/
│   ├── classical_art/           (0_000001.png, 0_000002.png, ...)
│   ├── general_art/             (0_000001.png, 0_000002.png, ...)
│   └── illustrations/           (0_000001.png, 0_000002.png, ...)
├── fake/
│   ├── latent_diffusion/
│   │   ├── original_ldm/        (1_000001.png, 1_000002.png, ...)
│   │   ├── stable_diffusion/    (1_000001.png, 1_000002.png, ...)
│   │   ├── dreamstudio/         (1_000001.png, 1_000002.png, ...)
│   │   └── starryai/            (1_000001.png, 1_000002.png, ...)
│   ├── dalle/                   (1_000001.png, 1_000002.png, ...)
│   └── midjourney/              (1_000001.png, 1_000002.png, ...)
├── metadata.csv
└── merge_statistics.json
        """)


if __name__ == "__main__":
    # Configuration
    AIARTBENCH_PATH = "data/raw/AI-ArtBench"
    ARIA_PATH = "data/raw/ARIA"
    OUTPUT_PATH = "data/art_dataset"

    # Image processing settings
    TARGET_SIZE = (512, 512)  # Match Community Forensics dataset
    MIN_SIZE = 100  # Skip images smaller than this

    merger = ArchitectureFamilyMerger(
        AIARTBENCH_PATH,
        ARIA_PATH,
        OUTPUT_PATH,
        target_size=TARGET_SIZE,
        min_size=MIN_SIZE
    )

    # Analyze datasets first
    merger.analyze_datasets()

    # Confirm before proceeding
    print("\n" + "=" * 80)
    response = input("Proceed with merge? (yes/no): ").strip().lower()

    if response == 'yes':
        # Perform merge with image processing
        merger.merge()
    else:
        print("Merge cancelled.")
