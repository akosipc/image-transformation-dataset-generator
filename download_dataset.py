#!/usr/bin/env python3
"""
Product Image Dataset Downloader
=================================

Downloads product images from multiple sources for background removal testing.

Primary source: Amazon Berkeley Objects (ABO) — public S3 bucket, no auth needed.
Secondary source: Kaggle — requires API key at ~/.kaggle/kaggle.json.
Fallback: Local directory import.

Usage:
    # Download from ABO (default, no auth needed)
    python download_dataset.py --source abo --categories electronics,furniture

    # Download from ABO with small images (3GB vs 110GB)
    python download_dataset.py --source abo --abo-resolution small

    # Download from Kaggle (requires API key)
    python download_dataset.py --source kaggle --categories apparel

    # Download from both ABO and Kaggle
    python download_dataset.py --source abo,kaggle --categories all

    # Import from local directory
    python download_dataset.py --source local --source-path /path/to/images --categories all
"""

import os
import sys
import json
import argparse
import logging
import shutil
import gzip
import tempfile
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("download_dataset.log"),
    ],
)
logger = logging.getLogger(__name__)


CATEGORIES = {
    "electronics": {
        "description": "Electronic devices and gadgets",
        "abo_product_types": [
            "CELLULAR_PHONE_CASE",
            "HEADPHONES",
            "ELECTRONIC_ADAPTER",
            "BATTERY",
            "COMPUTER_ADD_ON",
            "COMPUTER_COMPONENT",
            "COMPUTER_INPUT_DEVICE",
            "CHARGING_ADAPTER",
            "FLAT_SCREEN_DISPLAY_MOUNT",
            "LIGHT_BULB",
            "WIRELESS_ACCESSORY",
        ],
        "kaggle_datasets": ["paramaggarwal/fashion-product-images-dataset"],
    },
    "furniture": {
        "description": "Home and office furniture",
        "abo_product_types": [
            "CHAIR",
            "SOFA",
            "TABLE",
            "DESK",
            "BED",
            "CABINET",
            "SHELF",
            "OTTOMAN",
            "DRESSER",
            "HEADBOARD",
            "FURNITURE",
            "FURNITURE_COVER",
            "HOME_FURNITURE_AND_DECOR",
            "BEAN_BAG_CHAIR",
            "BENCH",
        ],
        "kaggle_datasets": ["udaysankarmukherjee/furniture-image-dataset"],
    },
    "collectibles": {
        "description": "Collectible items and memorabilia",
        "abo_product_types": [
            "WALL_ART",
            "CANDLE",
            "FIGURINE",
        ],
        "kaggle_datasets": [],
    },
    "jewelry": {
        "description": "Jewelry and accessories",
        "abo_product_types": [
            "FINERING",
            "FINEEARRING",
            "FINENECKLACEBRACELETANKLET",
            "EARRING",
            "NECKLACE",
            "BRACELET",
            "RING",
            "FASHIONEARRING",
            "FASHIONRING",
        ],
        "kaggle_datasets": ["sapnilpatel/tanishq-jewellery-dataset"],
    },
    "school_supplies": {
        "description": "School and office supplies",
        "abo_product_types": [
            "OFFICE_PRODUCTS",
            "FILE_FOLDER",
            "STORAGE_BINDER",
            "BACKPACK",
        ],
        "kaggle_datasets": [],
    },
    "apparel": {
        "description": "Clothing and fashion items",
        "abo_product_types": [
            "SHOES",
            "BOOT",
            "SANDAL",
            "HAT",
            "HANDBAG",
            "WALLET",
            "SUITCASE",
            "LUGGAGE",
            "CLOTHES_HANGER",
            "COSMETIC_CASE",
            "ACCESSORY",
        ],
        "kaggle_datasets": [
            "paramaggarwal/fashion-product-images-dataset",
            "vikashrajluhaniwal/fashion-images",
        ],
    },
    "sports_equipment": {
        "description": "Sports and exercise equipment",
        "abo_product_types": [
            "SPORTING_GOODS",
            "EXERCISE_BAND",
            "EXERCISE_MAT",
        ],
        "kaggle_datasets": [],
    },
}

ABO_BUCKET = "amazon-berkeley-objects"


@dataclass
class DownloadResult:
    success: bool
    category: str
    filename: str
    source: str
    error_message: Optional[str] = None
    file_path: Optional[str] = None
    file_size: Optional[int] = None


@dataclass
class CategorySummary:
    category: str
    total_attempted: int
    successful: int
    failed: int
    sources_used: List[str]


class ABODownloader:
    """Download images from Amazon Berkeley Objects via public S3 bucket."""

    def __init__(
        self, output_dir: Path, max_images: int = 50, resolution: str = "original"
    ):
        self.output_dir = output_dir
        self.max_images = max_images
        self.resolution = resolution
        self._s3_client = None
        self._image_path_map: Optional[Dict[str, str]] = None

    def _check_dependencies(self):
        try:
            import boto3
            from botocore import UNSIGNED
            from botocore.config import Config
        except ImportError:
            raise ImportError(
                "boto3 and botocore are required for ABO downloads. "
                "Install with: uv pip install boto3 botocore"
            )

    def _get_s3_client(self):
        if self._s3_client is None:
            from botocore import UNSIGNED
            from botocore.config import Config
            import boto3

            self._s3_client = boto3.client(
                "s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED)
            )
        return self._s3_client

    def _download_to_cache(self, s3_key: str, local_path: Path) -> bool:
        """Download a file from ABO S3 bucket to a local path."""
        s3 = self._get_s3_client()
        try:
            s3.download_file(ABO_BUCKET, s3_key, str(local_path))
            return True
        except Exception as e:
            logger.debug(f"Failed to download s3://{ABO_BUCKET}/{s3_key}: {e}")
            return False

    def _get_listings_cache_dir(self) -> Path:
        cache_dir = self.output_dir / ".cache" / "abo"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _download_listings_metadata(self) -> Path:
        """Download ABO listings JSON files (~55MB compressed total)."""
        cache_dir = self._get_listings_cache_dir()
        listings_dir = cache_dir / "listings"
        listings_dir.mkdir(parents=True, exist_ok=True)

        s3 = self._get_s3_client()
        downloaded = 0
        skipped = 0

        for i in range(10):
            s3_key = f"listings/metadata/listings_{i}.json.gz"
            local_path = listings_dir / f"listings_{i}.json.gz"

            if local_path.exists() and local_path.stat().st_size > 0:
                skipped += 1
                continue

            logger.info(f"Downloading listings_{i}.json.gz...")
            try:
                s3.download_file(ABO_BUCKET, s3_key, str(local_path))
                downloaded += 1
            except Exception as e:
                logger.warning(f"Failed to download listings_{i}.json.gz: {e}")

        if downloaded > 0:
            logger.info(f"Downloaded {downloaded} listings files, {skipped} cached")
        else:
            logger.info(f"All {skipped} listings files already cached")

        return listings_dir

    def _download_images_metadata(self) -> Path:
        """Download the images.csv.gz file that maps image IDs to S3 paths."""
        cache_dir = self._get_listings_cache_dir()
        local_path = cache_dir / "images.csv.gz"

        if local_path.exists() and local_path.stat().st_size > 0:
            logger.info("Using cached images metadata")
            return local_path

        logger.info("Downloading images metadata...")
        self._download_to_cache("images/metadata/images.csv.gz", local_path)

        if not local_path.exists() or local_path.stat().st_size == 0:
            raise RuntimeError("Failed to download images.csv.gz")

        logger.info(
            f"Downloaded images metadata ({local_path.stat().st_size / 1024:.0f}KB)"
        )
        return local_path

    def _build_image_path_map(self, images_csv_path: Path) -> Dict[str, str]:
        """Build a map from image_id to S3 path from images.csv.gz."""
        import gzip

        if self._image_path_map is not None:
            return self._image_path_map

        logger.info("Building image path map...")
        path_map = {}

        with gzip.open(
            str(images_csv_path), "rt", encoding="utf-8", errors="ignore"
        ) as f:
            header = f.readline()  # skip header
            for line in f:
                parts = line.strip().split(",", 3)
                if len(parts) >= 4:
                    image_id = parts[0]
                    path = parts[3]
                    path_map[image_id] = path

        self._image_path_map = path_map
        logger.info(f"Image path map: {len(path_map)} images")
        return path_map

    def _find_matching_products(self, category: str, listings_dir: Path) -> List[Dict]:
        """Find products matching a category from ABO listings files."""
        import gzip

        config = CATEGORIES[category]
        product_types = [pt.upper() for pt in config["abo_product_types"]]
        matches = []
        seen_ids = set()

        listing_files = sorted(listings_dir.glob("listings_*.json.gz"))
        logger.info(f"Scanning {len(listing_files)} listing files for {category}...")

        for listing_file in tqdm(
            listing_files, desc=f"Scanning listings for {category}"
        ):
            try:
                with gzip.open(
                    str(listing_file), "rt", encoding="utf-8", errors="ignore"
                ) as f:
                    for line in f:
                        try:
                            obj = json.loads(line.strip())
                        except (json.JSONDecodeError, Exception):
                            continue

                        item_id = obj.get("item_id", "")
                        if item_id in seen_ids:
                            continue

                        product_type_list = obj.get("product_type", [])
                        product_types_values = [
                            t.get("value", "").upper() for t in product_type_list
                        ]

                        matched = False
                        for pt in product_types:
                            for ptv in product_types_values:
                                if pt == ptv or pt in ptv:
                                    matched = True
                                    break
                            if matched:
                                break

                        if not matched:
                            title_list = obj.get("item_name", [])
                            title = ""
                            if isinstance(title_list, list):
                                for t in title_list:
                                    if isinstance(t, dict):
                                        title += " " + t.get("value", "").lower()
                                    elif isinstance(t, str):
                                        title += " " + t.lower()
                            elif isinstance(title_list, str):
                                title = title_list.lower()

                            search_terms = [pt.lower() for pt in product_types]
                            for term in search_terms:
                                if term in title:
                                    matched = True
                                    break

                        if not matched:
                            continue

                        main_image_id = obj.get("main_image_id", "")
                        other_image_ids = obj.get("other_image_id", [])

                        if not main_image_id:
                            continue

                        image_ids = [main_image_id]
                        if isinstance(other_image_ids, list):
                            image_ids.extend([i for i in other_image_ids[:2] if i])

                        seen_ids.add(item_id)
                        matches.append(
                            {
                                "item_id": item_id,
                                "product_type": ", ".join(product_types_values),
                                "image_ids": image_ids,
                            }
                        )

                        if len(matches) >= self.max_images * 3:
                            break
            except Exception as e:
                logger.warning(f"Error reading {listing_file.name}: {e}")
                continue

            if len(matches) >= self.max_images * 3:
                break

        logger.info(f"Found {len(matches)} matching products for {category}")
        return matches

    def _download_images(
        self, products: List[Dict], category: str
    ) -> List[DownloadResult]:
        """Download images for matching products from ABO S3 bucket."""
        cat_dir = self.output_dir / category / "public"
        cat_dir.mkdir(parents=True, exist_ok=True)

        s3 = self._get_s3_client()
        resolution_path = (
            "images/small/" if self.resolution == "small" else "images/original/"
        )
        results = []
        downloaded = 0

        for product in tqdm(products, desc=f"Downloading {category}"):
            if downloaded >= self.max_images:
                break

            for image_id in product["image_ids"]:
                if downloaded >= self.max_images:
                    break

                s3_path = (
                    self._image_path_map.get(image_id) if self._image_path_map else None
                )

                if s3_path:
                    s3_key = f"{resolution_path}{s3_path}"
                    local_filename = Path(s3_path).name
                    local_path = cat_dir / local_filename
                else:
                    hex_prefix = image_id[:2].lower()
                    for ext in [".jpg", ".jpeg", ".png"]:
                        s3_key = f"{resolution_path}{hex_prefix}/{image_id}{ext}"
                        local_filename = f"{image_id}{ext}"
                        local_path = cat_dir / local_filename

                        if local_path.exists():
                            results.append(
                                DownloadResult(
                                    success=True,
                                    category=category,
                                    filename=local_path.name,
                                    source="abo",
                                    file_path=str(local_path),
                                    file_size=local_path.stat().st_size,
                                )
                            )
                            downloaded += 1
                            break

                        try:
                            s3.download_file(ABO_BUCKET, s3_key, str(local_path))
                            results.append(
                                DownloadResult(
                                    success=True,
                                    category=category,
                                    filename=local_path.name,
                                    source="abo",
                                    file_path=str(local_path),
                                    file_size=local_path.stat().st_size,
                                )
                            )
                            downloaded += 1
                            break
                        except Exception:
                            if local_path.exists():
                                local_path.unlink()
                            continue
                    else:
                        results.append(
                            DownloadResult(
                                success=False,
                                category=category,
                                filename=image_id,
                                source="abo",
                                error_message="Image not found in S3",
                            )
                        )
                    continue

                local_filename = Path(s3_path).name
                local_path = cat_dir / local_filename

                if local_path.exists():
                    results.append(
                        DownloadResult(
                            success=True,
                            category=category,
                            filename=local_path.name,
                            source="abo",
                            file_path=str(local_path),
                            file_size=local_path.stat().st_size,
                        )
                    )
                    downloaded += 1
                    continue

                try:
                    s3.download_file(ABO_BUCKET, s3_key, str(local_path))
                    results.append(
                        DownloadResult(
                            success=True,
                            category=category,
                            filename=local_path.name,
                            source="abo",
                            file_path=str(local_path),
                            file_size=local_path.stat().st_size,
                        )
                    )
                    downloaded += 1
                except Exception as e:
                    if local_path.exists():
                        local_path.unlink()
                    hex_prefix = image_id[:2].lower()
                    for ext in [".jpg", ".jpeg", ".png"]:
                        fallback_key = f"{resolution_path}{hex_prefix}/{image_id}{ext}"
                        fallback_path = cat_dir / f"{image_id}{ext}"

                        if fallback_path.exists():
                            results.append(
                                DownloadResult(
                                    success=True,
                                    category=category,
                                    filename=fallback_path.name,
                                    source="abo",
                                    file_path=str(fallback_path),
                                    file_size=fallback_path.stat().st_size,
                                )
                            )
                            downloaded += 1
                            break

                        try:
                            s3.download_file(
                                ABO_BUCKET, fallback_key, str(fallback_path)
                            )
                            results.append(
                                DownloadResult(
                                    success=True,
                                    category=fallback_path.name,
                                    filename=fallback_path.name,
                                    source="abo",
                                    file_path=str(fallback_path),
                                    file_size=fallback_path.stat().st_size,
                                )
                            )
                            downloaded += 1
                            break
                        except Exception:
                            if fallback_path.exists():
                                fallback_path.unlink()
                            continue
                    else:
                        results.append(
                            DownloadResult(
                                success=False,
                                category=category,
                                filename=image_id,
                                source="abo",
                                error_message=f"Download failed: {e}",
                            )
                        )

        return results

    def download_category(self, category: str) -> CategorySummary:
        """Download images for a specific category from ABO."""
        self._check_dependencies()
        logger.info(f"Starting ABO download for category: {category}")

        if category not in CATEGORIES:
            logger.error(f"Unknown category: {category}")
            return CategorySummary(category, 0, 0, 0, [])

        try:
            listings_dir = self._download_listings_metadata()
            images_csv_path = self._download_images_metadata()
            self._build_image_path_map(images_csv_path)
        except Exception as e:
            logger.error(f"Failed to download ABO metadata: {e}")
            return CategorySummary(category, 0, 0, 0, [])

        products = self._find_matching_products(category, listings_dir)

        if not products:
            logger.warning(f"No matching products found for {category} in ABO dataset")
            return CategorySummary(category, 0, 0, 0, [])

        results = self._download_images(products, category)

        successful = sum(1 for r in results if r.success)
        failed = sum(1 for r in results if not r.success)

        logger.info(f"ABO {category}: {successful} downloaded, {failed} failed")

        return CategorySummary(
            category=category,
            total_attempted=len(results),
            successful=successful,
            failed=failed,
            sources_used=["abo"] if successful > 0 else [],
        )


class KaggleDownloader:
    """Download images from Kaggle datasets."""

    def __init__(self, output_dir: Path, max_images: int = 50):
        self.output_dir = output_dir
        self.max_images = max_images
        self._api = None

    def _get_api(self):
        if self._api is not None:
            return self._api
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            self._api = api
            return api
        except ImportError:
            logger.error(
                "Kaggle package not installed. Install with: uv pip install kaggle kagglehub"
            )
            return None
        except Exception as e:
            logger.error(f"Kaggle authentication failed: {e}")
            logger.error(
                "Set up API key at https://www.kaggle.com/settings > Account > Create New Token"
            )
            logger.error("Place the downloaded kaggle.json at ~/.kaggle/kaggle.json")
            return None

    def download_category(self, category: str) -> CategorySummary:
        """Download images for a category from Kaggle datasets."""
        logger.info(f"Starting Kaggle download for category: {category}")

        if category not in CATEGORIES:
            logger.error(f"Unknown category: {category}")
            return CategorySummary(category, 0, 0, 0, [])

        kaggle_datasets = CATEGORIES[category].get("kaggle_datasets", [])
        if not kaggle_datasets:
            logger.warning(f"No Kaggle datasets configured for {category}")
            return CategorySummary(category, 0, 0, 0, [])

        api = self._get_api()
        if api is None:
            return CategorySummary(category, 0, 0, 0, [])

        cat_dir = self.output_dir / category / "public"
        cat_dir.mkdir(parents=True, exist_ok=True)

        total_attempted = 0
        successful = 0
        failed = 0

        for dataset_slug in kaggle_datasets:
            logger.info(f"Downloading Kaggle dataset: {dataset_slug}")

            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    api.dataset_download_files(dataset_slug, path=tmpdir, unzip=True)
                    tmp_path = Path(tmpdir)

                    image_files = []
                    for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"]:
                        image_files.extend(tmp_path.rglob(f"*{ext}"))
                        image_files.extend(tmp_path.rglob(f"*{ext.upper()}"))

                    if not image_files:
                        logger.warning(f"No images found in {dataset_slug}")
                        continue

                    logger.info(f"Found {len(image_files)} images in {dataset_slug}")

                    import random

                    random.shuffle(image_files)
                    to_copy = image_files[: max(0, self.max_images - successful)]

                    for img_file in tqdm(to_copy, desc=f"Copying {dataset_slug}"):
                        dest = cat_dir / img_file.name
                        if dest.exists():
                            continue
                        try:
                            shutil.copy2(img_file, dest)
                            successful += 1
                        except Exception as e:
                            logger.debug(f"Failed to copy {img_file.name}: {e}")
                            failed += 1
                        total_attempted += 1

            except Exception as e:
                logger.error(f"Failed to download {dataset_slug}: {e}")
                failed += 1
                total_attempted += 1

        return CategorySummary(
            category=category,
            total_attempted=total_attempted,
            successful=successful,
            failed=failed,
            sources_used=["kaggle"] if successful > 0 else [],
        )


class LocalImporter:
    """Import images from a local directory."""

    def __init__(self, output_dir: Path, source_path: Path, max_images: int = 50):
        self.output_dir = output_dir
        self.source_path = source_path
        self.max_images = max_images

    def download_category(self, category: str) -> CategorySummary:
        """Import images for a category from local directory."""
        logger.info(f"Importing {category} from {self.source_path}")

        cat_dir = self.output_dir / category / "public"
        cat_dir.mkdir(parents=True, exist_ok=True)

        source_cat = self.source_path / category
        if not source_cat.exists():
            source_cat = self.source_path

        image_files = []
        for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"]:
            image_files.extend(source_cat.rglob(f"*{ext}"))
            image_files.extend(source_cat.rglob(f"*{ext.upper()}"))

        if not image_files:
            logger.warning(f"No images found in {source_cat}")
            return CategorySummary(category, 0, 0, 0, [])

        to_copy = image_files[: self.max_images]
        successful = 0
        failed = 0

        for img_file in tqdm(to_copy, desc=f"Importing {category}"):
            dest = cat_dir / img_file.name
            if dest.exists():
                successful += 1
                continue
            try:
                shutil.copy2(img_file, dest)
                successful += 1
            except Exception as e:
                logger.debug(f"Failed to copy {img_file.name}: {e}")
                failed += 1

        return CategorySummary(
            category=category,
            total_attempted=len(to_copy),
            successful=successful,
            failed=failed,
            sources_used=["local"] if successful > 0 else [],
        )


def download_all_categories(
    output_dir: Path,
    categories: List[str],
    sources: List[str],
    max_images: int = 50,
    source_path: Optional[Path] = None,
    abo_resolution: str = "original",
) -> Dict[str, CategorySummary]:
    """Download images for all specified categories and sources."""
    summaries = {}

    for category in categories:
        if category not in CATEGORIES:
            logger.error(f"Unknown category: {category}")
            logger.info(f"Available categories: {', '.join(CATEGORIES.keys())}")
            continue

        cat_summaries = []

        for source in sources:
            if source == "abo":
                downloader = ABODownloader(output_dir, max_images, abo_resolution)
                summary = downloader.download_category(category)
                cat_summaries.append((source, summary))

            elif source == "kaggle":
                downloader = KaggleDownloader(output_dir, max_images)
                summary = downloader.download_category(category)
                cat_summaries.append((source, summary))

            elif source == "local":
                if source_path is None:
                    logger.error("--source-path required for local source")
                    continue
                importer = LocalImporter(output_dir, source_path, max_images)
                summary = importer.download_category(category)
                cat_summaries.append((source, summary))

            elif source == "open_images":
                logger.info("Open Images downloads are not yet implemented.")
                logger.info(
                    "Visit: https://storage.googleapis.com/openimages/web/index.html"
                )

        combined = CategorySummary(
            category=category,
            total_attempted=sum(s.total_attempted for _, s in cat_summaries),
            successful=sum(s.successful for _, s in cat_summaries),
            failed=sum(s.failed for _, s in cat_summaries),
            sources_used=[src for src, s in cat_summaries if s.successful > 0],
        )
        summaries[category] = combined

    return summaries


def generate_summary_report(summaries: Dict[str, CategorySummary], output_dir: Path):
    """Generate a summary report of all downloads."""
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_categories": len(summaries),
        "categories": {},
    }

    for category, summary in summaries.items():
        report["categories"][category] = asdict(summary)

    report_file = output_dir / "metadata" / "download_summary.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)

    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Summary report saved to: {report_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Download product images from public datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download from ABO (default, no auth needed)
  python download_dataset.py --categories electronics,furniture

  # Download all categories from ABO
  python download_dataset.py --categories all

  # Download smaller ABO images (3GB instead of 110GB)
  python download_dataset.py --source abo --abo-resolution small --categories all

  # Download from Kaggle (requires API key)
  python download_dataset.py --source kaggle --categories apparel

  # Download from both ABO and Kaggle
  python download_dataset.py --source abo,kaggle --categories all

  # Import from local directory
  python download_dataset.py --source local --source-path /path/to/images --categories all
        """,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory for downloaded images (default: current directory)",
    )

    parser.add_argument(
        "--categories",
        type=str,
        default="all",
        help="Comma-separated list of categories, or 'all' (default: all)",
    )

    parser.add_argument(
        "--source",
        type=str,
        default="abo",
        help="Comma-separated list of sources: abo,kaggle,local,open_images (default: abo)",
    )

    parser.add_argument(
        "--source-path",
        type=str,
        default=None,
        help="Path to local image directory (required when --source includes local)",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=50,
        help="Maximum images to download per category per source (default: 50)",
    )

    parser.add_argument(
        "--abo-resolution",
        type=str,
        choices=["original", "small"],
        default="original",
        help="ABO image resolution: 'original' (high quality) or 'small' (256px, smaller download) (default: original)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.categories.lower() == "all":
        categories = list(CATEGORIES.keys())
    else:
        categories = [c.strip() for c in args.categories.split(",")]
        invalid = [c for c in categories if c not in CATEGORIES]
        if invalid:
            logger.error(f"Invalid categories: {', '.join(invalid)}")
            logger.info(f"Available categories: {', '.join(CATEGORIES.keys())}")
            sys.exit(1)

    sources = [s.strip().lower() for s in args.source.split(",")]
    valid_sources = {"abo", "kaggle", "local", "open_images"}
    invalid_sources = [s for s in sources if s not in valid_sources]
    if invalid_sources:
        logger.error(f"Invalid sources: {', '.join(invalid_sources)}")
        logger.info(f"Valid sources: {', '.join(valid_sources)}")
        sys.exit(1)

    if "local" in sources and not args.source_path:
        logger.error("--source-path is required when --source includes 'local'")
        sys.exit(1)

    source_path = Path(args.source_path).resolve() if args.source_path else None

    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Categories: {', '.join(categories)}")
    logger.info(f"Sources: {', '.join(sources)}")
    logger.info(f"Max images per category: {args.max_images}")

    summaries = download_all_categories(
        output_dir,
        categories,
        sources,
        args.max_images,
        source_path,
        args.abo_resolution,
    )

    generate_summary_report(summaries, output_dir)

    logger.info("=" * 60)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("=" * 60)
    for category, summary in summaries.items():
        logger.info(
            f"  {category:20s}: {summary.successful} downloaded, "
            f"{summary.failed} failed, sources: {', '.join(summary.sources_used) or 'none'}"
        )
    logger.info("=" * 60)
    logger.info("Done!")


if __name__ == "__main__":
    main()
