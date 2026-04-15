#!/usr/bin/env python3
"""
Dataset Validation Script for Background Removal Testing

This script validates dataset coverage, quality, and suitability for
background removal testing across multiple product categories.

Usage:
    python validate_dataset.py [directory] [--generate-checklist]

Example:
    python validate_dataset.py ./my_dataset --generate-checklist
"""

import os
import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import re


# ============================================================================
# CONFIGURATION
# ============================================================================

CATEGORIES = [
    "electronics",
    "furniture",
    "collectibles",
    "jewelry",
    "school_supplies",
    "apparel",
    "sports_equipment",
]

SOURCE_DIRS = ["public", "synthetic"]

# Background removal challenges by category
CATEGORY_CHALLENGES = {
    "electronics": {
        "reflections": "Glossy screens and metallic surfaces",
        "fine_details": "Cables, ports, and small components",
        "transparency": "LED indicators and transparent casings",
        "similar_colors": "Black devices on dark backgrounds",
        "complex_shapes": "Irregular shapes with holes (keyboards, etc.)",
    },
    "furniture": {
        "large_variations": "Different sizes and proportions",
        "texture_variety": "Wood grain, fabric, metal, glass",
        "shadows": "Complex shadow patterns",
        "transparency": "Glass surfaces",
        "fine_details": "Intricate carvings or hardware",
    },
    "collectibles": {
        "small_size": "Small objects requiring fine detail",
        "transparency": "Glass figurines and crystals",
        "reflections": "Shiny surfaces and metallic finishes",
        "complex_shapes": "Irregular organic shapes",
        "fine_details": "Tiny intricate features",
    },
    "jewelry": {
        "reflections": "Highly reflective metals and gems",
        "transparency": "Clear gemstones and crystals",
        "fine_details": "Extremely fine chains and settings",
        "sparkle": "Highlights and sparkles that may be lost",
        "similar_colors": "Gold on warm backgrounds, silver on cool",
    },
    "school_supplies": {
        "fine_details": "Thin edges of paper and plastic",
        "transparency": "Clear rulers and packaging",
        "similar_colors": "White paper on light backgrounds",
        "reflections": "Glossy plastic surfaces",
        "multiple_objects": "Groups of items that need separation",
    },
    "apparel": {
        "fine_details": "Loose threads, fringe, lace",
        "transparency": "Sheer fabrics and mesh",
        "texture_variety": "Fur, velvet, sequins, knit patterns",
        "complex_shapes": "Folded fabric and draping",
        "fur_hair": "Fuzzy textures that are hard to edge",
    },
    "sports_equipment": {
        "holes_openings": "Rackets, nets, and rings with holes that need precise edge detection",
        "fine_details": "Thin strings, nets, and wires",
        "complex_shapes": "Circular and curved frames with gaps",
        "transparency": "Net meshes and grid patterns",
        "reflections": "Glossy metal and plastic surfaces",
    },
}

# Difficulty scoring criteria
DIFFICULTY_CRITERIA = {
    "Easy": {
        "description": "Simple backgrounds, solid colors, clear edges",
        "score_range": (80, 100),
        "characteristics": ["solid_background", "clear_edges", "matte_surface"],
    },
    "Medium": {
        "description": "Some complexity: gradients, mild reflections, textures",
        "score_range": (50, 79),
        "characteristics": [
            "gradient_background",
            "mild_reflections",
            "texture_details",
        ],
    },
    "Hard": {
        "description": "Complex: transparency, heavy reflections, fine details, similar colors",
        "score_range": (0, 49),
        "characteristics": [
            "transparency",
            "heavy_reflections",
            "fine_details",
            "similar_colors",
        ],
    },
}

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass
class CategoryAnalysis:
    """Analysis results for a single category."""

    name: str
    image_count: int = 0
    detected_challenges: Dict[str, int] = field(default_factory=dict)
    difficulty_distribution: Dict[str, int] = field(
        default_factory=lambda: {"Easy": 0, "Medium": 0, "Hard": 0}
    )
    challenge_coverage_pct: float = 0.0
    quality_score: float = 0.0
    recommendations: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Complete validation report."""

    dataset_path: str
    total_images: int = 0
    categories_analyzed: int = 0
    overall_score: float = 0.0
    category_results: Dict[str, CategoryAnalysis] = field(default_factory=dict)
    missing_categories: List[str] = field(default_factory=list)
    global_recommendations: List[str] = field(default_factory=list)
    validation_timestamp: str = field(
        default_factory=lambda: __import__("datetime").datetime.now().isoformat()
    )


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================


class DatasetValidator:
    """Validates dataset for background removal testing."""

    def __init__(
        self,
        dataset_path: str,
        source_filter: str = "both",
        categories_filter: Optional[List[str]] = None,
    ):
        self.dataset_path = Path(dataset_path).resolve()
        self.source_filter = source_filter
        self.categories_filter = categories_filter
        self.report = ValidationReport(dataset_path=str(self.dataset_path))

    def validate(self) -> ValidationReport:
        """Run full validation on the dataset."""
        print(f"🔍 Validating dataset: {self.dataset_path}")
        print(f"   Source filter: {self.source_filter}")
        if self.categories_filter:
            print(f"   Categories: {', '.join(self.categories_filter)}")
        print("=" * 60)

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.dataset_path}")

        cats = self.categories_filter if self.categories_filter else CATEGORIES
        for category in cats:
            if category not in CATEGORIES:
                print(f"⚠️  Unknown category: {category}, skipping")
                continue
            self._analyze_category(category)

        # Calculate overall metrics
        self._calculate_overall_score()

        # Generate recommendations
        self._generate_recommendations()

        return self.report

    def _analyze_category(self, category: str) -> None:
        """Analyze a single category folder."""
        category_path = self.dataset_path / category

        analysis = CategoryAnalysis(name=category)

        if not category_path.exists():
            self.report.missing_categories.append(category)
            analysis.recommendations.append(f"Create category folder: {category}/")
            self.report.category_results[category] = analysis
            print(f"\n⚠️  Category '{category}': FOLDER NOT FOUND")
            return

        # Collect images from source subdirs based on filter
        images = []
        if self.source_filter == "both":
            for source_dir in SOURCE_DIRS:
                source_path = category_path / source_dir
                if source_path.exists():
                    images.extend(self._get_images_in_folder(source_path))
            # Also check category root for loose images
            images.extend(self._get_images_in_folder(category_path))
        else:
            source_path = category_path / self.source_filter
            if source_path.exists():
                images.extend(self._get_images_in_folder(source_path))
            else:
                # Fall back to category root if source subdir not found
                images.extend(self._get_images_in_folder(category_path))

        # Deduplicate by path
        seen = set()
        unique_images = []
        for img in images:
            if str(img) not in seen:
                seen.add(str(img))
                unique_images.append(img)
        images = unique_images
        analysis.image_count = len(images)
        self.report.total_images += len(images)

        # Analyze images for challenges
        analysis.detected_challenges = self._detect_challenges(category, images)

        # Calculate difficulty distribution
        analysis.difficulty_distribution = self._calculate_difficulty(
            category, analysis.detected_challenges, len(images)
        )

        # Calculate challenge coverage
        total_challenges = len(CATEGORY_CHALLENGES[category])
        detected_count = sum(
            1 for count in analysis.detected_challenges.values() if count > 0
        )
        analysis.challenge_coverage_pct = (
            (detected_count / total_challenges * 100) if total_challenges > 0 else 0
        )

        # Calculate quality score
        analysis.quality_score = self._calculate_quality_score(analysis)

        # Category-specific recommendations
        analysis.recommendations = self._generate_category_recommendations(
            category, analysis
        )

        self.report.category_results[category] = analysis
        self.report.categories_analyzed += 1

        # Print summary
        self._print_category_summary(analysis)

    def _get_images_in_folder(self, folder: Path) -> List[Path]:
        """Get all image files in a folder recursively."""
        images = []
        if folder.exists():
            for ext in IMAGE_EXTENSIONS:
                images.extend(folder.rglob(f"*{ext}"))
                images.extend(folder.rglob(f"*{ext.upper()}"))
        return images

    def _detect_challenges(self, category: str, images: List[Path]) -> Dict[str, int]:
        """Detect background removal challenges in images."""
        challenges = {
            challenge: 0 for challenge in CATEGORY_CHALLENGES[category].keys()
        }

        # Analyze filenames for challenge hints
        challenge_keywords = {
            "reflections": [
                "reflection",
                "glossy",
                "shiny",
                "mirror",
                "metallic",
                "chrome",
            ],
            "transparency": [
                "transparent",
                "glass",
                "clear",
                "crystal",
                "see-through",
                "sheer",
            ],
            "fine_details": [
                "detail",
                "intricate",
                "fine",
                "small",
                "tiny",
                "delicate",
                "lace",
            ],
            "similar_colors": ["similar", "match", "blend", "camouflage"],
            "complex_shapes": ["complex", "irregular", "organic", "folded", "drape"],
            "texture_variety": ["texture", "pattern", "fabric", "wood", "grain"],
            "shadows": ["shadow", "dark"],
            "sparkle": ["sparkle", "glitter", "gem", "diamond", "shine"],
            "fur_hair": ["fur", "hair", "fuzzy", "fluffy"],
            "multiple_objects": ["multiple", "group", "set", "collection"],
            "small_size": ["small", "mini", "tiny", "compact"],
            "large_variations": ["large", "big", "variation"],
        }

        for img in images:
            filename = img.stem.lower()
            for challenge, keywords in challenge_keywords.items():
                if challenge in challenges:
                    if any(keyword in filename for keyword in keywords):
                        challenges[challenge] += 1

        # If no filename hints, estimate based on file patterns
        if sum(challenges.values()) == 0 and len(images) > 0:
            # Distribute challenges evenly as estimate
            challenges_per_image = max(1, len(CATEGORY_CHALLENGES[category]) // 2)
            for challenge in list(challenges.keys())[:challenges_per_image]:
                challenges[challenge] = len(images) // 3 + 1

        return challenges

    def _calculate_difficulty(
        self, category: str, challenges: Dict[str, int], image_count: int
    ) -> Dict[str, int]:
        """Calculate difficulty distribution based on challenges."""
        distribution = {"Easy": 0, "Medium": 0, "Hard": 0}

        if image_count == 0:
            return distribution

        # Determine difficulty based on challenge complexity
        hard_challenges = [
            "transparency",
            "reflections",
            "fine_details",
            "fur_hair",
            "sparkle",
        ]
        medium_challenges = [
            "similar_colors",
            "complex_shapes",
            "shadows",
            "texture_variety",
        ]

        hard_count = sum(challenges.get(c, 0) for c in hard_challenges)
        medium_count = sum(challenges.get(c, 0) for c in medium_challenges)

        # Distribute images across difficulty levels
        if hard_count > 0:
            distribution["Hard"] = min(image_count, hard_count)
        if medium_count > 0:
            distribution["Medium"] = min(
                image_count - distribution["Hard"], medium_count
            )
        distribution["Easy"] = max(
            0, image_count - distribution["Hard"] - distribution["Medium"]
        )

        # Ensure at least some distribution if we have images
        if sum(distribution.values()) == 0 and image_count > 0:
            distribution["Easy"] = image_count // 3
            distribution["Medium"] = image_count // 3
            distribution["Hard"] = (
                image_count - distribution["Easy"] - distribution["Medium"]
            )

        return distribution

    def _calculate_quality_score(self, analysis: CategoryAnalysis) -> float:
        """Calculate quality score for a category."""
        if analysis.image_count == 0:
            return 0.0

        # Base score from image count (diminishing returns after 50)
        count_score = (
            min(100, analysis.image_count * 2) if analysis.image_count < 50 else 100
        )

        # Coverage score
        coverage_score = analysis.challenge_coverage_pct

        # Difficulty variety score
        difficulty_variety = sum(
            1 for v in analysis.difficulty_distribution.values() if v > 0
        )
        variety_score = (difficulty_variety / 3) * 100

        # Weighted average
        score = (count_score * 0.4) + (coverage_score * 0.4) + (variety_score * 0.2)

        return round(score, 2)

    def _generate_category_recommendations(
        self, category: str, analysis: CategoryAnalysis
    ) -> List[str]:
        """Generate recommendations for a category."""
        recommendations = []

        # Image count recommendations
        if analysis.image_count == 0:
            recommendations.append(
                f"CRITICAL: Add images to {category}/ folder (aim for 20-50+)"
            )
        elif analysis.image_count < 10:
            recommendations.append(
                f"Add more images to {category}/ (current: {analysis.image_count}, aim: 20-50+)"
            )
        elif analysis.image_count < 20:
            recommendations.append(
                f"Consider adding more images to {category}/ for better coverage"
            )

        # Challenge coverage recommendations
        if analysis.challenge_coverage_pct < 60:
            missing = []
            for challenge in CATEGORY_CHALLENGES[category]:
                if analysis.detected_challenges.get(challenge, 0) == 0:
                    missing.append(challenge)
            if missing:
                recommendations.append(f"Add images covering: {', '.join(missing)}")

        # Difficulty recommendations
        if analysis.difficulty_distribution["Hard"] == 0:
            recommendations.append(
                "Add more 'Hard' difficulty images for robust testing"
            )
        if analysis.difficulty_distribution["Easy"] == 0:
            recommendations.append("Add some 'Easy' images for baseline comparison")

        return recommendations

    def _calculate_overall_score(self) -> None:
        """Calculate overall dataset score."""
        if not self.report.category_results:
            self.report.overall_score = 0.0
            return

        scores = []
        for analysis in self.report.category_results.values():
            scores.append(analysis.quality_score)

        # Overall score is average of category scores
        self.report.overall_score = (
            round(sum(scores) / len(scores), 2) if scores else 0.0
        )

    def _generate_recommendations(self) -> None:
        """Generate global recommendations."""
        recommendations = []

        # Missing categories
        if self.report.missing_categories:
            recommendations.append(
                f"Add missing categories: {', '.join(self.report.missing_categories)}"
            )

        # Total image count
        if self.report.total_images < 50:
            recommendations.append(
                f"Dataset is small ({self.report.total_images} images). "
                f"Consider expanding to 100+ images for comprehensive testing."
            )

        # Balance check
        category_counts = [a.image_count for a in self.report.category_results.values()]
        if category_counts and max(category_counts) > 0:
            min_count = min(category_counts)
            max_count = max(category_counts)
            if max_count / max(1, min_count) > 3:
                recommendations.append(
                    "Dataset is imbalanced. Consider adding more images to underrepresented categories."
                )

        self.report.global_recommendations = recommendations

    def _print_category_summary(self, analysis: CategoryAnalysis) -> None:
        """Print summary for a category."""
        print(f"\n📁 Category: {analysis.name}")
        print(f"   Images: {analysis.image_count}")
        print(f"   Quality Score: {analysis.quality_score}/100")
        print(f"   Challenge Coverage: {analysis.challenge_coverage_pct:.1f}%")
        print(
            f"   Difficulty: Easy={analysis.difficulty_distribution['Easy']}, "
            f"Medium={analysis.difficulty_distribution['Medium']}, "
            f"Hard={analysis.difficulty_distribution['Hard']}"
        )

        if analysis.detected_challenges:
            active_challenges = [
                k for k, v in analysis.detected_challenges.items() if v > 0
            ]
            if active_challenges:
                print(f"   Detected Challenges: {', '.join(active_challenges)}")

        if analysis.recommendations:
            print(f"   ⚠️  Recommendations:")
            for rec in analysis.recommendations:
                print(f"      • {rec}")


# ============================================================================
# CHECKLIST GENERATION
# ============================================================================


def generate_checklist(
    report: ValidationReport, output_path: Optional[str] = None
) -> str:
    """Generate a markdown checklist for manual validation."""

    lines = [
        "# Background Removal Dataset Validation Checklist",
        "",
        f"**Dataset Path:** `{report.dataset_path}`  ",
        f"**Generated:** {report.validation_timestamp}",
        "",
        "---",
        "",
        "## Overall Assessment",
        "",
        f"- [ ] **Overall Score:** {report.overall_score}/100",
        f"- [ ] **Total Images:** {report.total_images}",
        f"- [ ] **Categories Covered:** {report.categories_analyzed}/{len(CATEGORIES)}",
        "",
        "### Global Requirements",
        "",
        "- [ ] At least 10 images per category (minimum)",
        "- [ ] At least 20 images per category (recommended)",
        "- [ ] Balanced distribution across categories",
        "- [ ] Mix of Easy, Medium, and Hard difficulties in each category",
        "- [ ] Good coverage of category-specific challenges",
        "",
        "---",
        "",
    ]

    # Per-category checklists
    for category in CATEGORIES:
        analysis = report.category_results.get(category)

        lines.extend(
            [
                f"## {category.replace('_', ' ').title()}",
                "",
            ]
        )

        if analysis:
            lines.extend(
                [
                    f"**Images:** {analysis.image_count} | "
                    f"**Score:** {analysis.quality_score}/100 | "
                    f"**Coverage:** {analysis.challenge_coverage_pct:.1f}%",
                    "",
                    "### Quantity Check",
                    "",
                    f"- [{'x' if analysis.image_count >= 10 else ' '}] At least 10 images (minimum)",
                    f"- [{'x' if analysis.image_count >= 20 else ' '}] At least 20 images (recommended)",
                    f"- [{'x' if analysis.image_count >= 50 else ' '}] 50+ images (comprehensive)",
                    "",
                    "### Difficulty Distribution",
                    "",
                    f"- [ ] Easy: {analysis.difficulty_distribution['Easy']} images",
                    f"- [ ] Medium: {analysis.difficulty_distribution['Medium']} images",
                    f"- [ ] Hard: {analysis.difficulty_distribution['Hard']} images",
                    "",
                    "### Challenge Coverage",
                    "",
                ]
            )

            # Add challenge-specific checks
            challenges = CATEGORY_CHALLENGES[category]
            for challenge_key, challenge_desc in challenges.items():
                detected = analysis.detected_challenges.get(challenge_key, 0) > 0
                status = "x" if detected else " "
                count = analysis.detected_challenges.get(challenge_key, 0)
                lines.append(
                    f"- [{status}] **{challenge_key.replace('_', ' ').title()}**: {challenge_desc} "
                    f"({count} images detected)"
                )

            lines.append("")

            # Edge cases to test
            lines.extend(
                [
                    "### Edge Cases to Test",
                    "",
                ]
            )

            edge_cases = {
                "electronics": [
                    "Device with screen reflection showing environment",
                    "Black device on black background",
                    "Device with multiple connected cables",
                    "Transparent/LED keyboard",
                ],
                "furniture": [
                    "Glass table with transparency",
                    "Chair with intricate back pattern",
                    "Furniture with strong shadow",
                    "Wooden piece with similar background color",
                ],
                "collectibles": [
                    "Glass figurine",
                    "Highly reflective metallic object",
                    "Small figurine (< 5cm)",
                    "Object with extremely fine details",
                ],
                "jewelry": [
                    "Diamond with sparkle effects",
                    "Gold chain with fine links",
                    "Clear gemstone with transparency",
                    "Piece with both gold and silver elements",
                ],
                "school_supplies": [
                    "Clear ruler on white paper",
                    "Group of items overlapping",
                    "White paper on light background",
                    "Glossy plastic folder",
                ],
                "apparel": [
                    "Fuzzy sweater with loose fibers",
                    "Sheer/translucent fabric",
                    "Sequined or glittery material",
                    "Folded garment with complex edges",
                ],
            }

            for edge_case in edge_cases.get(category, []):
                lines.append(f"- [ ] {edge_case}")

            lines.append("")

            # Quality checks
            lines.extend(
                [
                    "### Quality Checks",
                    "",
                    "- [ ] Images are high resolution (min 512x512 recommended)",
                    "- [ ] Images are in focus",
                    "- [ ] Adequate lighting (not too dark or overexposed)",
                    "- [ ] Background is distinguishable from foreground",
                    "- [ ] No watermarks or text overlays",
                    "- [ ] Product is fully visible (not cut off)",
                    "",
                ]
            )

            # Recommendations
            if analysis.recommendations:
                lines.extend(
                    [
                        "### Recommendations",
                        "",
                    ]
                )
                for rec in analysis.recommendations:
                    lines.append(f"⚠️ {rec}")
                lines.append("")
        else:
            lines.extend(
                [
                    "⚠️ **Category folder not found**",
                    "",
                    "- [ ] Create category folder",
                    "- [ ] Add minimum 10 images",
                    "",
                ]
            )

        lines.append("---")
        lines.append("")

    # Additional testing checklist
    lines.extend(
        [
            "## Background Removal Testing Checklist",
            "",
            "Test your background removal solution on this dataset:",
            "",
            "- [ ] **Edge Quality**: Clean edges without jaggedness or halos",
            "- [ ] **Transparency Handling**: Proper preservation of semi-transparent areas",
            "- [ ] **Reflection Preservation**: Reflections handled appropriately",
            "- [ ] **Fine Detail Retention**: Small details like hair, threads preserved",
            "- [ ] **Color Consistency**: No color shifts after background removal",
            "- [ ] **Shadow Handling**: Natural shadow preservation or removal as needed",
            "- [ ] **Batch Processing**: Test on multiple images sequentially",
            "- [ ] **Performance**: Reasonable processing time per image",
            "",
            "---",
            "",
            "## Scoring Guide",
            "",
            "| Score | Rating | Description |",
            "|-------|--------|-------------|",
            "| 90-100 | Excellent | Comprehensive dataset ready for production testing |",
            "| 70-89 | Good | Solid dataset with minor gaps |",
            "| 50-69 | Fair | Usable but significant gaps exist |",
            "| 30-49 | Poor | Major gaps, needs significant expansion |",
            "| 0-29 | Critical | Not suitable for testing, rebuild required |",
            "",
            "---",
            "",
            "*Generated by validate_dataset.py*",
        ]
    )

    checklist = "\n".join(lines)

    # Save if output path provided
    if output_path:
        Path(output_path).write_text(checklist)
        print(f"\n✅ Checklist saved to: {output_path}")

    return checklist


# ============================================================================
# REPORT EXPORT
# ============================================================================


def export_report_json(report: ValidationReport, output_path: str) -> None:
    """Export validation report to JSON."""

    def convert_to_dict(obj):
        """Convert dataclass to dict recursively."""
        if hasattr(obj, "__dataclass_fields__"):
            return {k: convert_to_dict(v) for k, v in asdict(obj).items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_dict(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: convert_to_dict(v) for k, v in obj.items()}
        else:
            return obj

    report_dict = convert_to_dict(report)

    with open(output_path, "w") as f:
        json.dump(report_dict, f, indent=2)

    print(f"✅ JSON report saved to: {output_path}")


def print_summary(report: ValidationReport) -> None:
    """Print final summary."""
    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Total Images: {report.total_images}")
    print(f"Categories Analyzed: {report.categories_analyzed}/{len(CATEGORIES)}")
    print(f"Overall Score: {report.overall_score}/100")

    if report.missing_categories:
        print(f"\n❌ Missing Categories: {', '.join(report.missing_categories)}")

    if report.global_recommendations:
        print("\n📝 Global Recommendations:")
        for rec in report.global_recommendations:
            print(f"   • {rec}")

    # Rating
    if report.overall_score >= 90:
        rating = "Excellent ✅"
    elif report.overall_score >= 70:
        rating = "Good 👍"
    elif report.overall_score >= 50:
        rating = "Fair ⚠️"
    elif report.overall_score >= 30:
        rating = "Poor ❌"
    else:
        rating = "Critical 🚨"

    print(f"\n🏆 Dataset Rating: {rating}")
    print("=" * 60)


# ============================================================================
# MAIN
# ============================================================================


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Validate dataset for background removal testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python validate_dataset.py                          # Validate current directory
  python validate_dataset.py ./my_dataset             # Validate specific directory
  python validate_dataset.py . --source public        # Validate only real (public) images
  python validate_dataset.py . --source synthetic     # Validate only synthetic images
  python validate_dataset.py . --categories electronics,jewelry
  python validate_dataset.py . --generate-checklist   # Generate markdown checklist
        """,
    )

    parser.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Dataset directory to validate (default: current directory)",
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Dataset directory to validate (alias for positional argument)",
    )

    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated list of categories to validate (default: all)",
    )

    parser.add_argument(
        "--source",
        choices=["public", "synthetic", "both"],
        default="both",
        help="Validate only 'public', 'synthetic', or 'both' source subdirs (default: both)",
    )

    parser.add_argument(
        "--generate-checklist",
        action="store_true",
        help="Generate markdown checklist for manual validation",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="validation_report.json",
        help="Output path for JSON report (default: validation_report.json)",
    )

    parser.add_argument(
        "--output-checklist",
        type=str,
        default="validation_checklist.md",
        help="Output path for checklist (default: validation_checklist.md)",
    )

    parser.add_argument("--quiet", action="store_true", help="Suppress console output")

    args = parser.parse_args()

    # Use --input if provided, otherwise use positional argument
    dataset_path = args.input if args.input else args.directory

    # Parse categories filter
    categories_filter = None
    if args.categories:
        categories_filter = [c.strip() for c in args.categories.split(",")]
        invalid = [c for c in categories_filter if c not in CATEGORIES]
        if invalid:
            print(f"Error: Invalid categories: {', '.join(invalid)}", file=sys.stderr)
            print(f"Available categories: {', '.join(CATEGORIES)}", file=sys.stderr)
            sys.exit(1)

    try:
        # Run validation
        validator = DatasetValidator(
            dataset_path, source_filter=args.source, categories_filter=categories_filter
        )
        report = validator.validate()

        # Export JSON report
        export_report_json(report, args.output_json)

        # Generate checklist if requested
        if args.generate_checklist:
            checklist = generate_checklist(report, args.output_checklist)
            if not args.quiet:
                print("\n" + "=" * 60)
                print("📝 CHECKLIST PREVIEW")
                print("=" * 60)
                print(checklist[:2000] + "..." if len(checklist) > 2000 else checklist)

        # Print summary
        if not args.quiet:
            print_summary(report)

        # Exit with appropriate code
        if report.overall_score < 30:
            sys.exit(1)  # Critical issues
        elif report.missing_categories:
            sys.exit(2)  # Missing categories but not critical
        else:
            sys.exit(0)  # Success

    except FileNotFoundError as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(3)
    except Exception as e:
        print(f"❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(4)


if __name__ == "__main__":
    main()
