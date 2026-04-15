#!/usr/bin/env python3
"""
Product Image Dataset Downloader

This script downloads product images from multiple public sources for 7 categories:
- Electronics (including smart watches, TVs, mobile phones)
- Furniture
- Collectibles
- Jewelry
- School Supplies
- Apparel
- Sports Equipment (with holes/openings like tennis rackets, basketball hoops)

Usage:
    python download_dataset.py [--output-dir DIR] [--categories CATEGORY1,CATEGORY2,...]

Example:
    python download_dataset.py --output-dir ./datasets --categories electronics,furniture
"""

import os
import sys
import json
import argparse
import logging
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("download_dataset.log"),
    ],
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

CATEGORIES = {
    "electronics": {
        "description": "Electronic devices and gadgets including smart watches, TVs, and mobile phones",
        "sources": ["kaggle", "open_images", "abo"],
        "search_terms": [
            "laptop",
            "smartphone",
            "headphones",
            "camera",
            "tablet",
            "smart watch",
            "smartwatch",
            "TV",
            "television",
            "mobile phone",
            "cell phone",
            "monitor",
            "display",
        ],
        "subcategories": [
            "smart_watches",
            "tvs",
            "mobile_phones",
            "laptops",
            "headphones",
            "cameras",
            "tablets",
        ],
    },
    "furniture": {
        "description": "Home and office furniture",
        "sources": ["kaggle", "open_images"],
        "search_terms": ["chair", "table", "sofa", "desk", "shelf"],
    },
    "collectibles": {
        "description": "Collectible items and memorabilia",
        "sources": ["kaggle", "open_images"],
        "search_terms": ["toy", "figurine", "stamp", "coin", "vintage"],
    },
    "jewelry": {
        "description": "Jewelry and accessories",
        "sources": ["kaggle", "deepfashion"],
        "search_terms": ["ring", "necklace", "bracelet", "earrings", "watch"],
    },
    "school_supplies": {
        "description": "School and office supplies",
        "sources": ["kaggle", "open_images"],
        "search_terms": ["notebook", "pen", "pencil", "backpack", "calculator"],
    },
    "apparel": {
        "description": "Clothing and fashion items",
        "sources": ["kaggle", "deepfashion", "coco"],
        "search_terms": ["shirt", "pants", "dress", "shoes", "jacket"],
    },
    "sports_equipment": {
        "description": "Sports equipment with holes/openings (tennis rackets, basketball hoops, etc.)",
        "sources": ["kaggle", "open_images"],
        "search_terms": [
            "tennis racket",
            "badminton racket",
            "squash racket",
            "racquet",
            "basketball hoop",
            "net",
            "goal",
            "frisbee",
            "ring",
            "hollow",
            "sports equipment",
        ],
        "subcategories": ["rackets", "hoops_nets", "rings_discs"],
    },
}

# Dataset URLs and configurations
DATASET_CONFIGS = {
    "kaggle": {
        "name": "Kaggle Datasets",
        "requires_api": True,
        "description": "Various product image datasets",
        "datasets": {
            "electronics": ["amazon-product-data", "electronic-products-dataset"],
            "furniture": ["furniture-images-dataset", "ikea-product-images"],
            "collectibles": ["comic-characters-dataset", "vintage-items"],
            "jewelry": ["jewelry-classification", "fashion-product-images"],
            "school_supplies": ["office-supplies-dataset"],
            "apparel": ["fashion-product-images-small", "clothing-dataset-full"],
            "sports_equipment": ["sports-equipment-dataset"],
        },
    },
    "open_images": {
        "name": "Open Images Dataset",
        "requires_api": False,
        "base_url": "https://storage.googleapis.com/openimages/",
        "description": "Large-scale dataset from Google",
    },
    "deepfashion": {
        "name": "DeepFashion Dataset",
        "requires_api": False,
        "description": "Large-scale fashion dataset",
        "url": "http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html",
    },
    "abo": {
        "name": "Amazon Berkeley Objects",
        "requires_api": False,
        "description": "Amazon product images",
    },
}


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class DownloadResult:
    """Result of a download operation"""

    success: bool
    category: str
    filename: str
    source: str
    error_message: Optional[str] = None
    file_path: Optional[str] = None
    file_size: Optional[int] = None


@dataclass
class CategorySummary:
    """Summary for a category"""

    category: str
    total_attempted: int
    successful: int
    failed: int
    sources_used: List[str]


# =============================================================================
# DOWNLOAD FUNCTIONS
# =============================================================================


def create_category_directories(
    base_dir: Path, categories: List[str]
) -> Dict[str, Path]:
    """Create directory structure for categories"""
    paths = {}
    for category in categories:
        cat_dir = base_dir / category / "public"
        cat_dir.mkdir(parents=True, exist_ok=True)
        paths[category] = cat_dir
        logger.info(f"Created directory: {cat_dir}")
    return paths


def download_with_retry(url: str, output_path: Path, max_retries: int = 3) -> bool:
    """Download a file with retry logic"""
    for attempt in range(max_retries):
        try:
            urllib.request.urlretrieve(url, output_path)
            return True
        except urllib.error.URLError as e:
            logger.warning(f"Download attempt {attempt + 1} failed: {e}")
            time.sleep(1 * (attempt + 1))  # Exponential backoff
    return False


def download_from_open_images(
    category: str, search_term: str, output_dir: Path, limit: int = 10
) -> List[DownloadResult]:
    """Download images from Open Images dataset"""
    logger.info(f"Downloading from Open Images: {category} - {search_term}")
    results = []

    # Note: This is a placeholder. Actual implementation would use the Open Images API
    # or the OIDv4_ToolKit to download specific classes

    logger.info("Open Images requires manual download or OIDv4_ToolKit")
    logger.info(f"Visit: https://storage.googleapis.com/openimages/web/index.html")
    logger.info(f"Search for: {search_term}")

    return results


def download_from_kaggle(
    category: str, output_dir: Path, limit: int = 10
) -> List[DownloadResult]:
    """Download images from Kaggle datasets"""
    logger.info(f"Downloading from Kaggle: {category}")
    results = []

    datasets = DATASET_CONFIGS["kaggle"]["datasets"].get(category, [])

    if not datasets:
        logger.warning(f"No Kaggle datasets configured for {category}")
        return results

    logger.info("Kaggle download requires API authentication")
    logger.info("Install kaggle: uv pip install kaggle")
    logger.info(f"Available datasets for {category}: {', '.join(datasets)}")

    return results


def download_category(
    category: str, output_dir: Path, max_images: int = 50
) -> CategorySummary:
    """Download images for a specific category"""
    logger.info(f"Starting download for category: {category}")

    if category not in CATEGORIES:
        logger.error(f"Unknown category: {category}")
        return CategorySummary(category, 0, 0, 0, [])

    config = CATEGORIES[category]
    results = []
    sources_used = []

    cat_dir = output_dir / category / "public"
    cat_dir.mkdir(parents=True, exist_ok=True)

    # Try each source
    for source in config["sources"]:
        logger.info(f"Trying source: {source}")
        sources_used.append(source)

        if source == "open_images":
            for term in config["search_terms"][:3]:  # Limit search terms
                download_from_open_images(category, term, cat_dir)
        elif source == "kaggle":
            download_from_kaggle(category, cat_dir)
        elif source == "deepfashion":
            logger.info(
                "DeepFashion requires manual download from: http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html"
            )
        elif source == "abo":
            logger.info(
                "Amazon Berkeley Objects requires AWS CLI: aws s3 sync s3://amazon-berkeley-objects/ ./abo-dataset/"
            )

    # Create instructions file
    instructions_file = cat_dir / "DOWNLOAD_INSTRUCTIONS.txt"
    with open(instructions_file, "w") as f:
        f.write(f"Download Instructions for {category.upper()}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Category: {config['description']}\n")
        f.write(f"Search terms: {', '.join(config['search_terms'])}\n\n")
        f.write("Sources:\n")
        for source in config["sources"]:
            f.write(f"  - {source}\n")
        f.write("\n")
        f.write("Please download images manually from the sources above\n")
        f.write("and place them in this directory.\n")

    logger.info(f"Created instructions: {instructions_file}")

    return CategorySummary(
        category=category,
        total_attempted=0,
        successful=0,
        failed=0,
        sources_used=sources_used,
    )


# =============================================================================
# MAIN FUNCTIONS
# =============================================================================


def download_all_categories(
    output_dir: Path, categories: Optional[List[str]] = None, max_images: int = 50
) -> Dict[str, CategorySummary]:
    """Download images for all or specified categories"""
    if categories is None:
        categories = list(CATEGORIES.keys())

    logger.info(f"Starting downloads for categories: {', '.join(categories)}")

    # Create directories
    create_category_directories(output_dir, categories)

    # Download each category
    summaries = {}
    for category in categories:
        summary = download_category(category, output_dir, max_images)
        summaries[category] = summary

    return summaries


def generate_summary_report(summaries: Dict[str, CategorySummary], output_dir: Path):
    """Generate a summary report of all downloads"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_categories": len(summaries),
        "categories": {},
    }

    for category, summary in summaries.items():
        report["categories"][category] = asdict(summary)

    # Save report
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
  # Download all categories to current directory
  python download_dataset.py
  
  # Download specific categories
  python download_dataset.py --categories electronics,furniture
  
  # Download to custom directory
  python download_dataset.py --output-dir ./my_datasets
        """,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory for downloaded images (default: current directory '.')",
    )

    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated list of categories to download (default: all)",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=50,
        help="Maximum images to download per category (default: 50)",
    )

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Output directory: {output_dir}")

    # Determine categories
    if args.categories:
        categories = [c.strip() for c in args.categories.split(",")]
        # Validate categories
        invalid = [c for c in categories if c not in CATEGORIES]
        if invalid:
            logger.error(f"Invalid categories: {', '.join(invalid)}")
            logger.info(f"Available categories: {', '.join(CATEGORIES.keys())}")
            sys.exit(1)
    else:
        categories = list(CATEGORIES.keys())

    logger.info(f"Categories to download: {', '.join(categories)}")

    # Start downloads
    summaries = download_all_categories(output_dir, categories, args.max_images)

    # Generate report
    generate_summary_report(summaries, output_dir)

    logger.info("Download process completed!")
    logger.info(
        "Please check the DOWNLOAD_INSTRUCTIONS.txt files in each category folder."
    )


if __name__ == "__main__":
    main()
