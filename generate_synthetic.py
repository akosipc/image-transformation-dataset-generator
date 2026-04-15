#!/usr/bin/env python3
"""
Generate AI Prompts for Synthetic Product Images
================================================

This script generates AI prompts for creating synthetic product images
to build a background removal dataset. The prompts are designed for
use with Leonardo.ai (free tier: 150 tokens/day).

Categories:
- electronics (including smart watches, TVs, mobile phones)
- furniture
- collectibles
- jewelry
- school_supplies
- apparel
- sports_equipment (rackets, hoops, nets with holes/openings)

Usage:
    python generate_synthetic.py [--output-dir DIR] [--examples]

Requirements:
    - No external dependencies beyond Python standard library
    - Creates synthetic/ subdirectory for each category
    - Outputs prompts as JSON files

Author: Generated for marketplace product image dataset creation
"""

import argparse
import json
import os
import random
from typing import Dict, List, Any, Optional


# =============================================================================
# CATEGORY CONFIGURATIONS
# =============================================================================

CATEGORY_CONFIG: Dict[str, Dict[str, Any]] = {
    "electronics": {
        "items": [
            "smartphone",
            "laptop computer",
            "wireless earbuds",
            "smart watch with silicone band",
            "tablet",
            "bluetooth speaker",
            "gaming mouse",
            "mechanical keyboard",
            "digital camera",
            "power bank",
            "wireless charger",
            "smart home hub",
            "4K television screen",
            "smart watch with metal band",
            "mobile phone",
            "smart TV",
            "fitness tracker watch",
            "flat screen TV",
            "wireless headphones",
            "tablet with stylus",
        ],
        "base_prompt": "Professional product photography of a {item}, {background}, studio lighting, sharp focus, commercial photography style, centered composition, soft shadows beneath product, high detail, 8k quality",
        "negative_prompt": "blurry, distorted, deformed, watermark, text, logo, signature, frame, border, cluttered background, outdoor setting, people, hands holding, multiple items, collage",
    },
    "furniture": {
        "items": [
            "wooden dining chair",
            "modern sofa",
            "coffee table",
            "bookshelf",
            "bedside table",
            "office desk",
            "armchair",
            "dining table",
            "dresser",
            "TV stand",
            "bar stool",
            "ottoman",
        ],
        "base_prompt": "Clean product shot of a {item}, {background}, professional furniture photography, soft studio lighting, three-quarter angle view, elegant shadows, minimalist composition, commercial catalog style, high resolution",
        "negative_prompt": "cluttered room, messy background, people, pets, home setting, interior design mockup, busy wallpaper, outdoor scene, blurry, distorted, text, watermark, logo",
    },
    "collectibles": {
        "items": [
            "action figure",
            "vintage toy car",
            "collector coin",
            "trading card",
            "miniature statue",
            "vinyl record",
            "model airplane",
            "sports memorabilia",
            "limited edition figurine",
            "art print",
            "rare stamp",
            "autographed photo",
        ],
        "base_prompt": "High detail photograph of a {item}, {background}, macro photography style, collectible product shot, crisp focus, soft diffuse lighting, pristine condition, centered on surface, professional catalog photography",
        "negative_prompt": "blurry, out of focus, damaged, dirty, scratched, cluttered, multiple items, background objects, hands holding, case covering, reflection glare, watermark, text, dirty surface",
    },
    "jewelry": {
        "items": [
            "gold necklace",
            "silver ring",
            "diamond earrings",
            "bracelet",
            "pendant",
            "gold chain",
            "pearl earrings",
            "gemstone ring",
            "anklet",
            "brooch",
            "tennis bracelet",
            "charm",
        ],
        "base_prompt": "Luxury jewelry photography of a {item}, {background}, soft box lighting, reflective surface, sparkling details, macro shot, elegant composition, professional jewelry catalog style, high clarity",
        "negative_prompt": "blurry, out of focus, tarnished, dirty, skin, finger, neck, model, mannequin, cluttered background, harsh shadows, overexposed, underexposed, watermark, text, logo",
    },
    "school_supplies": {
        "items": [
            "notebook",
            "ballpoint pen",
            "pencil case",
            "calculator",
            "ruler",
            "highlighter set",
            "backpack",
            "binder",
            "sticky notes",
            "scissors",
            "glue stick",
            "eraser",
        ],
        "base_prompt": "Clean product photography of {item}, {background}, school supplies catalog style, bright even lighting, product facing slightly angled, sharp details, white balance correct, commercial stationery photography",
        "negative_prompt": "cluttered desk, used condition, worn out, handwriting, marks, stains, busy background, classroom setting, children, hands using product, multiple items scattered, blurry, watermark",
    },
    "apparel": {
        "items": [
            "t-shirt",
            "denim jeans",
            "hooded sweatshirt",
            "dress shirt",
            "sneakers",
            "leather belt",
            "baseball cap",
            "wool sweater",
            "summer dress",
            "casual jacket",
            "shorts",
            "scarf",
        ],
        "base_prompt": "Professional fashion product photography of {item} laid flat, {background}, flat lay style, neatly arranged, soft shadows, clothing photography, e-commerce style, wrinkle-free, centered composition",
        "negative_prompt": "model, mannequin, person, worn on body, hanging, folded messily, wrinkles, dirty, worn out, outdoor setting, busy pattern background, print on fabric, text on clothing, logo, tag visible, hanger",
    },
    "sports_equipment": {
        "items": [
            "tennis racket with string pattern",
            "basketball hoop with net",
            "badminton racket",
            "squash racket",
            "flying disc frisbee",
            "hula hoop",
            "soccer goal net",
            "volleyball net",
            "tennis racket with grip",
            "throwing ring",
            "basketball rim with net",
            "disc golf disc",
            "jump rope handles",
            "resistance band loop",
            "agility ring ladder",
            "target with holes",
        ],
        "base_prompt": "Product photography of {item}, {background}, sports equipment catalog style, centered composition, showing the open/hollow structure clearly, professional lighting highlighting the frame and edges, sharp focus on the rim/edges",
        "negative_prompt": "person holding, model using equipment, outdoor court, grass field, action shot, motion blur, busy background, people, sports venue, stadium, cluttered, multiple items, damaged equipment, broken strings, bent frame",
    },
}

# Background variations for prompt diversity
BACKGROUNDS = [
    "pure white background",
    "solid white backdrop",
    "clean white background",
    "light gray background",
    "neutral gray backdrop",
    "soft gray background",
    "cream colored background",
    "warm off-white background",
    "ivory white backdrop",
    "pale beige background",
]

# Leonardo.ai specific settings
LEONARDO_SETTINGS = {
    "model": "Leonardo Vision XL",
    "preset": "Cinematic",
    "guidance_scale": 7,
    "steps": 30,
    "width": 1024,
    "height": 1024,
    "tips": [
        "Use 'PhotoReal' mode for more realistic results",
        "Enable 'Alchemy' for better detail (costs more tokens)",
        "Set 'Tiling' to OFF for product shots",
        "Use aspect ratio 1:1 for consistent dataset images",
    ],
}


# =============================================================================
# PROMPT GENERATION FUNCTIONS
# =============================================================================


def generate_prompts_for_category(
    category: str, config: Dict[str, Any], prompts_per_category: int = 10
) -> List[Dict[str, Any]]:
    """
    Generate AI prompts for a specific category.

    Args:
        category: Category name
        config: Category configuration dict
        prompts_per_category: Number of prompts to generate

    Returns:
        List of prompt dictionaries
    """
    prompts = []
    items = config["items"]
    base_template = config["base_prompt"]
    negative_prompt = config["negative_prompt"]

    # Randomly select items and backgrounds to ensure variety
    random.seed(42)  # For reproducibility

    for i in range(prompts_per_category):
        # Select item (cycle through with wrap-around if needed)
        item = items[i % len(items)]

        # Select background (distribute evenly across variations)
        background = BACKGROUNDS[i % len(BACKGROUNDS)]

        # Generate the full prompt
        prompt_text = base_template.format(item=item, background=background)

        prompt_entry = {
            "id": f"{category}_{i + 1:03d}",
            "category": category,
            "item": item,
            "background_type": background,
            "prompt": prompt_text,
            "negative_prompt": negative_prompt,
            "leonardo_settings": {
                "recommended_model": LEONARDO_SETTINGS["model"],
                "recommended_preset": LEONARDO_SETTINGS["preset"],
                "guidance_scale": LEONARDO_SETTINGS["guidance_scale"],
                "steps": LEONARDO_SETTINGS["steps"],
                "dimensions": f"{LEONARDO_SETTINGS['width']}x{LEONARDO_SETTINGS['height']}",
            },
        }

        prompts.append(prompt_entry)

    return prompts


def create_category_metadata(category: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create metadata file for a category.

    Args:
        category: Category name
        config: Category configuration

    Returns:
        Metadata dictionary
    """
    return {
        "category": category,
        "total_items_available": len(config["items"]),
        "items": config["items"],
        "background_variations": BACKGROUNDS,
        "base_prompt_template": config["base_prompt"],
        "negative_prompt_template": config["negative_prompt"],
        "leonardo_tips": LEONARDO_SETTINGS["tips"],
        "notes": [
            "Leonardo.ai free tier: 150 tokens per day",
            "Each image generation typically costs 1-2 tokens",
            "Can generate ~75-150 images per day on free tier",
            "Download images and organize by category for dataset creation",
            "Remove backgrounds using rembg, Photoshop, or similar tools",
        ],
    }


def generate_all_prompts(
    output_dir: str = ".",
    prompts_per_category: int = 10,
    categories: Optional[list] = None,
) -> None:
    """
    Generate all prompts and save to JSON files.

    Args:
        output_dir: Base output directory
        prompts_per_category: Number of prompts per category
        categories: List of categories to generate (None = all)
    """
    if categories is None:
        categories = list(CATEGORY_CONFIG.keys())

    invalid = [c for c in categories if c not in CATEGORY_CONFIG]
    if invalid:
        print(f"Error: Invalid categories: {', '.join(invalid)}")
        print(f"Available categories: {', '.join(CATEGORY_CONFIG.keys())}")
        return

    print(f"Generating synthetic image prompts...")
    print(f"Output directory: {os.path.abspath(output_dir)}")
    print(f"Prompts per category: {prompts_per_category}")
    print(f"Categories: {', '.join(categories)}")
    print(f"Total prompts: {len(categories) * prompts_per_category}")
    print("-" * 60)

    for category in categories:
        config = CATEGORY_CONFIG[category]
        category_dir = os.path.join(output_dir, category, "synthetic")
        os.makedirs(category_dir, exist_ok=True)

        prompts = generate_prompts_for_category(category, config, prompts_per_category)

        prompts_file = os.path.join(category_dir, "prompts.json")
        with open(prompts_file, "w", encoding="utf-8") as f:
            json.dump(prompts, f, indent=2, ensure_ascii=False)

        metadata = create_category_metadata(category, config)
        metadata_file = os.path.join(category_dir, "metadata.json")
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"✓ {category:20s} - {len(prompts):2d} prompts -> {category_dir}/")

    print("-" * 60)
    print("Generation complete!")
    print(f"\nLeonardo.ai Usage Tips:")
    for tip in LEONARDO_SETTINGS["tips"]:
        print(f"  • {tip}")
    print(f"\nNext steps:")
    print(f"  1. Sign up at https://leonardo.ai (free tier)")
    print(f"  2. Use prompts from the generated JSON files")
    print(f"  3. Download generated images")
    print(f"  4. Remove backgrounds to create training dataset")


def show_examples() -> None:
    """Display sample prompts for each category without generating files."""
    print("=" * 80)
    print("SAMPLE AI PROMPTS FOR SYNTHETIC PRODUCT IMAGES")
    print("=" * 80)
    print()

    for category, config in CATEGORY_CONFIG.items():
        print(f"\n{'=' * 80}")
        print(f"CATEGORY: {category.upper()}")
        print(f"{'=' * 80}")
        print(f"\nAvailable items ({len(config['items'])}):")
        for item in config["items"]:
            print(f"  • {item}")

        print(f"\nSample Prompt (with placeholders):")
        print(f"  {config['base_prompt']}")

        print(f"\nNegative Prompt:")
        print(f"  {config['negative_prompt']}")

        # Show a concrete example
        item = config["items"][0]
        background = BACKGROUNDS[0]
        example = config["base_prompt"].format(item=item, background=background)
        print(f"\nConcrete Example:")
        print(f"  {example}")
        print()

    print("\n" + "=" * 80)
    print("LEONARDO.AI SETTINGS")
    print("=" * 80)
    print(f"\nRecommended Configuration:")
    print(f"  Model: {LEONARDO_SETTINGS['model']}")
    print(f"  Preset: {LEONARDO_SETTINGS['preset']}")
    print(f"  Guidance Scale: {LEONARDO_SETTINGS['guidance_scale']}")
    print(f"  Steps: {LEONARDO_SETTINGS['steps']}")
    print(f"  Dimensions: {LEONARDO_SETTINGS['width']}x{LEONARDO_SETTINGS['height']}")
    print(f"\nTips:")
    for tip in LEONARDO_SETTINGS["tips"]:
        print(f"  • {tip}")

    print(f"\nToken Budget (Free Tier):")
    print(f"  • 150 tokens per day")
    print(f"  • ~1-2 tokens per image")
    print(f"  • Can generate ~75-150 images daily")
    print(f"\nFor 6 categories × 10 prompts = 60 images:")
    print(f"  • Estimated tokens needed: 60-120")
    print(f"  • Can complete in 1 day on free tier")
    print("=" * 80)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Generate AI prompts for synthetic product images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all prompts to current directory
  python generate_synthetic.py

  # Generate to specific directory
  python generate_synthetic.py --output-dir ./my_dataset

  # Show sample prompts without generating files
  python generate_synthetic.py --examples

  # Generate more prompts per category
  python generate_synthetic.py --prompts-per-category 20

For Leonardo.ai:
  1. Visit https://leonardo.ai
  2. Sign up for free account (150 tokens/day)
  3. Copy prompts from generated JSON files
  4. Download and organize images by category
  5. Remove backgrounds to create training dataset
        """,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory for generated prompts (default: current directory)",
    )

    parser.add_argument(
        "--prompts-per-category",
        type=int,
        default=10,
        help="Number of prompts to generate per category (default: 10)",
    )

    parser.add_argument(
        "--categories",
        type=str,
        default="all",
        help="Comma-separated list of categories, or 'all' (default: all)",
    )

    parser.add_argument(
        "--examples",
        action="store_true",
        help="Show sample prompts without generating files",
    )

    args = parser.parse_args()

    if args.examples:
        show_examples()
    else:
        if args.categories.lower() == "all":
            categories = None
        else:
            categories = [c.strip() for c in args.categories.split(",")]
        generate_all_prompts(args.output_dir, args.prompts_per_category, categories)


if __name__ == "__main__":
    main()
