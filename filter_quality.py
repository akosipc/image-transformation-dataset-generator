#!/usr/bin/env python3
"""
Image Quality Filter Script

Filters images to ensure clean backgrounds suitable for background removal testing.
Supports two modes: "lenient" (default) and "strict".

Usage:
    python filter_quality.py [options]

Examples:
    python filter_quality.py --input ./images --output ./filtered --mode lenient
    python filter_quality.py --input ./images --mode strict --verbose
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


@dataclass
class FilterConfig:
    """Configuration for quality filtering based on mode."""

    mode: str = "lenient"

    # Resolution thresholds
    min_width_lenient: int = 512
    min_height_lenient: int = 512
    min_width_strict: int = 1024
    min_height_strict: int = 1024

    # Background analysis
    bg_color_tolerance_lenient: int = 30  # Allow off-white/light gray
    bg_color_tolerance_strict: int = 15  # Strict white/transparent
    bg_uniformity_threshold: float = 0.85

    # Blur detection (Laplacian variance)
    blur_threshold_lenient: float = 100.0
    blur_threshold_strict: float = 300.0

    # Object occupancy (percentage of non-background pixels)
    min_occupancy: float = 0.25
    max_occupancy: float = 0.90
    min_occupancy_strict: float = 0.30
    max_occupancy_strict: float = 0.85

    # Edge quality (strict mode only)
    min_edge_strength: float = 50.0

    # Text/watermark detection (strict mode only)
    text_detection_threshold: float = 0.8


@dataclass
class FilterResult:
    """Result of filtering a single image."""

    image_path: str
    filename: str
    category: str
    approved: bool = False
    width: int = 0
    height: int = 0
    checks: Dict[str, Any] = field(default_factory=dict)
    rejection_reasons: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0


class ImageQualityFilter:
    """Main class for filtering images based on quality criteria."""

    def __init__(self, config: FilterConfig, verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.results: List[FilterResult] = []

    def log(self, message: str):
        """Print verbose messages."""
        if self.verbose:
            print(message)

    def get_resolution_thresholds(self) -> Tuple[int, int]:
        """Get minimum resolution based on mode."""
        if self.config.mode == "strict":
            return self.config.min_width_strict, self.config.min_height_strict
        return self.config.min_width_lenient, self.config.min_height_lenient

    def check_resolution(self, image: np.ndarray) -> Tuple[bool, str, int, int]:
        """Check if image meets minimum resolution requirements."""
        height, width = image.shape[:2]
        min_width, min_height = self.get_resolution_thresholds()

        if width < min_width or height < min_height:
            return (
                False,
                f"Resolution {width}x{height} below minimum {min_width}x{min_height}",
                width,
                height,
            )
        return True, f"Resolution {width}x{height} meets requirements", width, height

    def analyze_background(self, image: np.ndarray) -> Tuple[bool, str, Dict]:
        """Analyze background for uniformity and color."""
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Get border pixels (assuming background is at edges)
        h, w = gray.shape
        border_size = min(h, w) // 20  # Use 5% from edges

        top = gray[:border_size, :]
        bottom = gray[-border_size:, :]
        left = gray[:, :border_size]
        right = gray[:, -border_size:]

        # Combine all border pixels
        border_pixels = np.concatenate(
            [top.flatten(), bottom.flatten(), left.flatten(), right.flatten()]
        )

        # Calculate statistics
        mean_bg = np.mean(border_pixels)
        std_bg = np.std(border_pixels)

        # Check if background is relatively uniform
        max_pixel = np.max(border_pixels)
        min_pixel = np.min(border_pixels)
        uniformity = 1.0 - (max_pixel - min_pixel) / 255.0

        # Check if background is light (white/off-white/light gray)
        tolerance = (
            self.config.bg_color_tolerance_lenient
            if self.config.mode == "lenient"
            else self.config.bg_color_tolerance_strict
        )

        is_light = mean_bg > (255 - tolerance)
        is_uniform = uniformity > self.config.bg_uniformity_threshold

        details = {
            "mean_background": float(mean_bg),
            "std_background": float(std_bg),
            "uniformity": float(uniformity),
            "is_light": bool(is_light),
            "is_uniform": bool(is_uniform),
        }

        if not is_light:
            return (
                False,
                f"Background too dark (mean: {mean_bg:.1f}, tolerance: {tolerance})",
                details,
            )

        if not is_uniform:
            return (
                False,
                f"Background not uniform enough (uniformity: {uniformity:.2f})",
                details,
            )

        return (
            True,
            f"Background is clean and uniform (uniformity: {uniformity:.2f})",
            details,
        )

    def detect_blur(self, image: np.ndarray) -> Tuple[bool, str, float]:
        """Detect blur using Laplacian variance."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        threshold = (
            self.config.blur_threshold_lenient
            if self.config.mode == "lenient"
            else self.config.blur_threshold_strict
        )

        if variance < threshold:
            return (
                False,
                f"Image too blurry (Laplacian variance: {variance:.2f}, threshold: {threshold})",
                variance,
            )

        return (
            True,
            f"Image sharpness OK (Laplacian variance: {variance:.2f})",
            variance,
        )

    def check_object_occupancy(self, image: np.ndarray) -> Tuple[bool, str, float]:
        """Check if object occupies appropriate percentage of image."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Use adaptive thresholding to separate object from background
        # This assumes background is lighter than object
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Calculate occupancy
        total_pixels = binary.size
        object_pixels = np.sum(binary > 0)
        occupancy = object_pixels / total_pixels

        if self.config.mode == "strict":
            min_occ = self.config.min_occupancy_strict
            max_occ = self.config.max_occupancy_strict
        else:
            min_occ = self.config.min_occupancy
            max_occ = self.config.max_occupancy

        if occupancy < min_occ:
            return (
                False,
                f"Object too small ({occupancy:.1%} < {min_occ:.1%})",
                occupancy,
            )

        if occupancy > max_occ:
            return (
                False,
                f"Object too large ({occupancy:.1%} > {max_occ:.1%})",
                occupancy,
            )

        return True, f"Object occupancy OK ({occupancy:.1%})", occupancy

    def check_edge_quality(self, image: np.ndarray) -> Tuple[bool, str, float]:
        """Check edge quality (strict mode only)."""
        if self.config.mode != "strict":
            return True, "Edge check skipped (not in strict mode)", 0.0

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Detect edges using Canny
        edges = cv2.Canny(gray, 50, 150)

        # Calculate edge strength
        edge_pixels = np.sum(edges > 0)
        edge_strength = edge_pixels / edges.size * 1000  # Normalize

        if edge_strength < self.config.min_edge_strength:
            return (
                False,
                f"Poor edge quality (strength: {edge_strength:.2f})",
                edge_strength,
            )

        return True, f"Edge quality OK (strength: {edge_strength:.2f})", edge_strength

    def detect_text_watermark(self, image: np.ndarray) -> Tuple[bool, str, Dict]:
        """Detect text or watermarks (strict mode only)."""
        if self.config.mode != "strict":
            return True, "Text/watermark check skipped (not in strict mode)", {}

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Use MSER to detect text-like regions
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)

        # Filter regions by aspect ratio (text typically has aspect ratio > 2 or < 0.5)
        text_like_regions = 0
        for region in regions:
            if len(region) < 5:
                continue

            # Get bounding box
            x, y, w, h = cv2.boundingRect(region)
            aspect_ratio = float(w) / h if h > 0 else 0

            # Text-like aspect ratios
            if aspect_ratio > 2.0 or aspect_ratio < 0.5:
                area = cv2.contourArea(region)
                if area > 100:  # Filter out noise
                    text_like_regions += 1

        # Threshold for text detection
        has_text = text_like_regions > 5  # More than 5 text-like regions

        details = {
            "text_like_regions": text_like_regions,
            "has_detected_text": bool(has_text),
        }

        if has_text:
            return (
                False,
                f"Possible text/watermark detected ({text_like_regions} regions)",
                details,
            )

        return (
            True,
            f"No text/watermark detected ({text_like_regions} regions)",
            details,
        )

    def process_image(self, image_path: str, category: str) -> FilterResult:
        """Process a single image through all quality checks."""
        import time

        start_time = time.time()

        result = FilterResult(
            image_path=image_path,
            filename=os.path.basename(image_path),
            category=category,
        )

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            result.rejection_reasons.append("Failed to load image")
            result.processing_time_ms = (time.time() - start_time) * 1000
            return result

        self.log(f"\nProcessing: {image_path}")

        # 1. Resolution check
        passed, message, width, height = self.check_resolution(image)
        result.width = width
        result.height = height
        result.checks["resolution"] = {"passed": passed, "message": message}
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Resolution: {message}")

        # 2. Background analysis
        passed, message, details = self.analyze_background(image)
        result.checks["background"] = {
            "passed": passed,
            "message": message,
            "details": details,
        }
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Background: {message}")

        # 3. Blur detection
        passed, message, variance = self.detect_blur(image)
        result.checks["blur"] = {
            "passed": passed,
            "message": message,
            "variance": variance,
        }
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Blur: {message}")

        # 4. Object occupancy
        passed, message, occupancy = self.check_object_occupancy(image)
        result.checks["occupancy"] = {
            "passed": passed,
            "message": message,
            "occupancy": occupancy,
        }
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Occupancy: {message}")

        # 5. Edge quality (strict mode only)
        passed, message, strength = self.check_edge_quality(image)
        result.checks["edge_quality"] = {
            "passed": passed,
            "message": message,
            "strength": strength,
        }
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Edge Quality: {message}")

        # 6. Text/watermark detection (strict mode only)
        passed, message, details = self.detect_text_watermark(image)
        result.checks["text_watermark"] = {
            "passed": passed,
            "message": message,
            "details": details,
        }
        if not passed:
            result.rejection_reasons.append(message)
        self.log(f"  Text/Watermark: {message}")

        # Determine final approval
        result.approved = len(result.rejection_reasons) == 0
        result.processing_time_ms = (time.time() - start_time) * 1000

        self.log(f"  Result: {'APPROVED' if result.approved else 'REJECTED'}")
        if not result.approved:
            self.log(f"  Reasons: {', '.join(result.rejection_reasons)}")

        return result

    def process_directory(self, input_dir: str, output_dir: str) -> Dict:
        """Process all images in a directory."""
        input_path = Path(input_dir)
        output_path = Path(output_dir)

        # Supported image extensions
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

        # Find all images
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.rglob(f"*{ext}"))
            image_files.extend(input_path.rglob(f"*{ext.upper()}"))

        self.log(f"Found {len(image_files)} images in {input_dir}")

        # Create output directories
        approved_dir = output_path / "approved"
        rejected_dir = output_path / "rejected"
        approved_dir.mkdir(parents=True, exist_ok=True)
        rejected_dir.mkdir(parents=True, exist_ok=True)

        # Process each image
        approved_count = 0
        rejected_count = 0

        for img_path in image_files:
            # Determine category from subdirectory structure
            relative_path = img_path.relative_to(input_path)
            category = (
                relative_path.parent.name
                if relative_path.parent.name
                else "uncategorized"
            )

            # Process image
            result = self.process_image(str(img_path), category)
            self.results.append(result)

            # Copy to appropriate directory
            if result.approved:
                dest_dir = approved_dir / category
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dest_dir / img_path.name)
                approved_count += 1
            else:
                dest_dir = rejected_dir / category
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dest_dir / img_path.name)
                rejected_count += 1

        # Generate summary
        summary = {
            "timestamp": datetime.now().isoformat(),
            "mode": self.config.mode,
            "input_directory": str(input_path.absolute()),
            "output_directory": str(output_path.absolute()),
            "total_images": len(image_files),
            "approved_count": approved_count,
            "rejected_count": rejected_count,
            "approval_rate": approved_count / len(image_files) if image_files else 0,
            "config": {
                "min_resolution": self.get_resolution_thresholds(),
                "blur_threshold": (
                    self.config.blur_threshold_lenient
                    if self.config.mode == "lenient"
                    else self.config.blur_threshold_strict
                ),
            },
        }

        return summary

    def save_results(self, output_dir: str, summary: Dict):
        """Save detailed results and summary to JSON files."""
        output_path = Path(output_dir)

        # Save detailed results
        detailed_results = []
        for result in self.results:
            detailed_results.append(
                {
                    "image_path": result.image_path,
                    "filename": result.filename,
                    "category": result.category,
                    "approved": result.approved,
                    "width": result.width,
                    "height": result.height,
                    "checks": result.checks,
                    "rejection_reasons": result.rejection_reasons,
                    "processing_time_ms": result.processing_time_ms,
                }
            )

        detailed_path = output_path / "detailed_results.json"
        with open(detailed_path, "w") as f:
            json.dump(detailed_results, f, indent=2)
        print(f"Detailed results saved to: {detailed_path}")

        # Save summary
        summary_path = output_path / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Summary saved to: {summary_path}")


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Filter images for quality and clean backgrounds",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python filter_quality.py
    python filter_quality.py --input ./my_images --output ./filtered --mode strict
    python filter_quality.py --input ./dataset --source public --categories electronics,furniture
    python filter_quality.py --input ./images --verbose
        """,
    )

    parser.add_argument(
        "--input",
        "-i",
        default=".",
        help="Input directory containing images (default: current directory)",
    )

    parser.add_argument(
        "--output",
        "-o",
        default="./filtered",
        help="Output directory for filtered images (default: ./filtered)",
    )

    parser.add_argument(
        "--mode",
        "-m",
        choices=["lenient", "strict"],
        default="lenient",
        help="Filtering mode: 'lenient' (default) or 'strict'",
    )

    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated list of categories to filter (default: all found)",
    )

    parser.add_argument(
        "--source",
        choices=["public", "synthetic", "both"],
        default="both",
        help="Filter only images from 'public', 'synthetic', or 'both' subdirs (default: both)",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    args = parser.parse_args()

    # Validate input directory
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input directory '{args.input}' does not exist", file=sys.stderr)
        sys.exit(1)

    if not input_path.is_dir():
        print(f"Error: Input path '{args.input}' is not a directory", file=sys.stderr)
        sys.exit(1)

    # Parse categories
    categories = None
    if args.categories:
        categories = [c.strip() for c in args.categories.split(",")]

    # Create configuration
    config = FilterConfig(mode=args.mode)

    # Create and run filter
    print(f"Starting image quality filter...")
    print(f"Mode: {args.mode}")
    print(f"Input: {input_path.absolute()}")
    print(f"Output: {Path(args.output).absolute()}")
    if categories:
        print(f"Categories: {', '.join(categories)}")
    print(f"Source filter: {args.source}")
    print("-" * 50)

    filter_processor = ImageQualityFilter(config, verbose=args.verbose)

    if categories:
        summary = {
            "total_images": 0,
            "approved_count": 0,
            "rejected_count": 0,
            "approval_rate": 0.0,
        }
        for category in categories:
            cat_input = input_path / category
            if not cat_input.exists():
                print(f"Warning: Category directory '{category}' not found, skipping")
                continue

            if args.source == "both":
                cat_sources = ["public", "synthetic"]
            else:
                cat_sources = [args.source]

            for source_dir in cat_sources:
                source_path = cat_input / source_dir
                if not source_path.exists():
                    if args.verbose:
                        print(f"Skipping {category}/{source_dir} (not found)")
                    continue

                cat_output = Path(args.output) / category / source_dir
                cat_summary = filter_processor.process_directory(
                    str(source_path), str(cat_output)
                )
                summary["total_images"] += cat_summary["total_images"]
                summary["approved_count"] += cat_summary["approved_count"]
                summary["rejected_count"] += cat_summary["rejected_count"]

        if summary["total_images"] > 0:
            summary["approval_rate"] = (
                summary["approved_count"] / summary["total_images"]
            )

        filter_processor.save_results(args.output, summary)

        print("-" * 50)
        print("FILTERING COMPLETE")
        print("-" * 50)
        print(f"Total images processed: {summary['total_images']}")
        print(f"Approved: {summary['approved_count']}")
        print(f"Rejected: {summary['rejected_count']}")
        print(f"Approval rate: {summary['approval_rate']:.1%}")
        print(f"\nResults saved to: {Path(args.output).absolute()}")
    else:
        # Original behavior: process entire directory
        if args.source == "both":
            search_dirs = [input_path]
        else:
            search_dirs = []
            for cat_dir in input_path.iterdir():
                if cat_dir.is_dir():
                    source_dir = cat_dir / args.source
                    if source_dir.exists():
                        search_dirs.append((cat_dir, source_dir))

            if not search_dirs:
                search_dirs = [(input_path, input_path)]

        if args.source == "both":
            summary = filter_processor.process_directory(args.input, args.output)
        else:
            summary = {
                "total_images": 0,
                "approved_count": 0,
                "rejected_count": 0,
                "approval_rate": 0.0,
            }
            for cat_dir, source_dir in search_dirs:
                rel = source_dir.relative_to(input_path)
                cat_output = Path(args.output) / rel
                cat_summary = filter_processor.process_directory(
                    str(source_dir), str(cat_output)
                )
                summary["total_images"] += cat_summary["total_images"]
                summary["approved_count"] += cat_summary["approved_count"]
                summary["rejected_count"] += cat_summary["rejected_count"]
            if summary["total_images"] > 0:
                summary["approval_rate"] = (
                    summary["approved_count"] / summary["total_images"]
                )

        filter_processor.save_results(args.output, summary)

        print("-" * 50)
        print("FILTERING COMPLETE")
        print("-" * 50)
        print(f"Total images processed: {summary['total_images']}")
        print(f"Approved: {summary['approved_count']}")
        print(f"Rejected: {summary['rejected_count']}")
        print(f"Approval rate: {summary['approval_rate']:.1%}")
        print(f"\nResults saved to: {Path(args.output).absolute()}")


if __name__ == "__main__":
    main()
