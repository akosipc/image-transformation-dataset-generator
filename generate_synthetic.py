#!/usr/bin/env python3
"""
Generate AI Prompts & Images for Synthetic Product Images
==========================================================

This script generates AI prompts for creating synthetic product images
to build a background removal dataset. It can also generate actual
images via the Leonardo.ai API.

Categories:
- electronics (including smart watches, TVs, mobile phones)
- furniture
- collectibles
- jewelry
- school_supplies
- apparel
- sports_equipment (rackets, hoops, nets with holes/openings)

Usage:
    # Generate prompts only (default, no API key needed)
    python generate_synthetic.py

    # Generate prompts AND images via Leonardo.ai
    python generate_synthetic.py --generate-images

    # Show cost estimate without generating
    python generate_synthetic.py --generate-images --dry-run

    # Generate images for specific categories
    python generate_synthetic.py --generate-images --categories electronics,jewelry

Requirements:
    - Prompt generation: Python standard library only
    - Image generation: pip install leonardo-api  (or: uv pip install leonardo-api)
    - Set LEONARDO_API_KEY in .envrc or pass via --api-key
"""

import argparse
import json
import logging
import os
import random
import time
import urllib.request
import urllib.error
import urllib.parse

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kw: x
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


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

LEONARDO_MODELS = {
    "leonardo-vision-xl": {
        "model_id": "6bef9f1b-29cb-40c7-b9df-32b51c1f67d3",
        "name": "Leonardo Vision XL",
        "cost_per_image": 1,
        "description": "Versatile, good for general purpose",
    },
    "leonardo-kino-xl": {
        "model_id": "aa77f04e-3eec-4034-9c07-d0f619684628",
        "name": "Leonardo Kino XL",
        "cost_per_image": 2,
        "description": "Cinematic style, good for PhotoReal",
    },
    "leonardo-diffusion-xl": {
        "model_id": "de7d3faf-762f-48e0-b3b7-9d0ac3a3fcf3",
        "name": "Leonardo Phoenix 1.0",
        "cost_per_image": 1,
        "description": "Latest model, good quality",
    },
}

LEONARDO_SETTINGS = {
    "model": "Leonardo Vision XL",
    "model_id": LEONARDO_MODELS["leonardo-vision-xl"]["model_id"],
    "preset": "DYNAMIC",
    "guidance_scale": 7,
    "steps": 30,
    "width": 1024,
    "height": 1024,
    "tips": [
        "Use PhotoReal mode (--photo-real) for realistic product shots (auto-enables alchemy, ~2-3 credits/image)",
        "Enable Alchemy mode (--alchemy) for better detail (adds ~1 credit/image)",
        "Set Tiling to OFF for product shots (default)",
        "Use aspect ratio 1:1 for consistent dataset images",
    ],
}


# =============================================================================
# PROMPT GENERATION FUNCTIONS
# =============================================================================


def generate_prompts_for_category(
    category: str, config: Dict[str, Any], prompts_per_category: int = 10
) -> List[Dict[str, Any]]:
    prompts = []
    items = config["items"]
    base_template = config["base_prompt"]
    negative_prompt = config["negative_prompt"]

    random.seed(42)

    for i in range(prompts_per_category):
        item = items[i % len(items)]
        background = BACKGROUNDS[i % len(BACKGROUNDS)]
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
                "recommended_model_id": LEONARDO_SETTINGS["model_id"],
                "recommended_preset": LEONARDO_SETTINGS["preset"],
                "guidance_scale": LEONARDO_SETTINGS["guidance_scale"],
                "steps": LEONARDO_SETTINGS["steps"],
                "dimensions": f"{LEONARDO_SETTINGS['width']}x{LEONARDO_SETTINGS['height']}",
            },
        }

        prompts.append(prompt_entry)

    return prompts


def create_category_metadata(category: str, config: Dict[str, Any]) -> Dict[str, Any]:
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
            "Each image generation typically costs 1-4 credits depending on model and settings",
            "Use --generate-images to generate images automatically via the API",
            "Use --dry-run to see cost estimates without generating",
        ],
    }


def generate_all_prompts(
    output_dir: str = ".",
    prompts_per_category: int = 10,
    categories: Optional[list] = None,
) -> Dict[str, List[Dict]]:
    if categories is None:
        categories = list(CATEGORY_CONFIG.keys())

    invalid = [c for c in categories if c not in CATEGORY_CONFIG]
    if invalid:
        print(f"Error: Invalid categories: {', '.join(invalid)}")
        print(f"Available categories: {', '.join(CATEGORY_CONFIG.keys())}")
        return {}

    print(f"Generating synthetic image prompts...")
    print(f"Output directory: {os.path.abspath(output_dir)}")
    print(f"Prompts per category: {prompts_per_category}")
    print(f"Categories: {', '.join(categories)}")
    print(f"Total prompts: {len(categories) * prompts_per_category}")
    print("-" * 60)

    all_prompts = {}

    for category in categories:
        config = CATEGORY_CONFIG[category]
        category_dir = os.path.join(output_dir, category, "synthetic")
        os.makedirs(category_dir, exist_ok=True)

        prompts = generate_prompts_for_category(category, config, prompts_per_category)
        all_prompts[category] = prompts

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
    return all_prompts


# =============================================================================
# LEONARDO.AI IMAGE GENERATION
# =============================================================================


@dataclass
class GenerationResult:
    prompt_id: str
    category: str
    item: str
    generation_id: Optional[str] = None
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    success: bool = False
    error: Optional[str] = None
    credits_used: float = 0


class LeonardoGenerator:
    """Generate images via the Leonardo.ai API."""

    def __init__(
        self,
        api_key: str,
        model_id: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        photo_real: bool = False,
        alchemy: bool = False,
        num_images: int = 1,
        guidance_scale: int = 7,
        num_inference_steps: int = 30,
        dry_run: bool = False,
    ):
        self.api_key = api_key
        self.model_id = model_id or LEONARDO_SETTINGS["model_id"]
        self.width = width
        self.height = height
        self.photo_real = photo_real
        self.alchemy = alchemy
        self.num_images = num_images
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps
        self.dry_run = dry_run
        self._api = None
        self._base_url = "https://cloud.leonardo.ai/api/rest/v1"

    def _get_api(self):
        if self._api is not None:
            return self._api
        try:
            from leonardo_api import Leonardo

            self._api = Leonardo(auth_token=self.api_key)
            return self._api
        except ImportError:
            raise ImportError(
                "leonardo-api is required for image generation. "
                "Install with: uv pip install leonardo-api"
            )

    def _check_credits(self) -> Optional[float]:
        try:
            api = self._get_api()
            user_info = api.get_user_info()
            if isinstance(user_info, dict):
                credits = user_info.get("userApiConnection", {}).get("credits", None)
                if credits is not None:
                    return float(credits)
            return None
        except Exception:
            return None

    def estimate_cost(self, num_prompts: int) -> Dict[str, Any]:
        base_credits = 1
        if self.photo_real:
            base_credits += 2
        elif self.alchemy:
            base_credits += 1
        cost_per_image = base_credits * self.num_images
        total_credits = num_prompts * cost_per_image

        return {
            "num_prompts": num_prompts,
            "cost_per_image": cost_per_image,
            "total_credits": total_credits,
            "photo_real": self.photo_real,
            "alchemy": self.alchemy,
            "model": self.model_id,
            "dimensions": f"{self.width}x{self.height}",
        }

    def submit_generation(self, prompt: str, negative_prompt: str) -> Optional[str]:
        if self.dry_run:
            return f"dry-run-{random.randint(10000, 99999)}"

        if self.photo_real or self.alchemy:
            return self._submit_generation_rest(prompt, negative_prompt)

        api = self._get_api()
        try:
            params = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "model_id": self.model_id,
                "num_images": self.num_images,
                "width": self.width,
                "height": self.height,
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "preset_style": LEONARDO_SETTINGS["preset"],
                "tiling": False,
                "public": False,
                "prompt_magic": False,
            }

            response = api.post_generations(**params)

            if isinstance(response, dict):
                sd_job = response.get("sdGenerationJob", {})
                generation_id = sd_job.get("generationId")
                if generation_id:
                    return generation_id

            logger.error(f"Unexpected response format: {response}")
            return None

        except Exception as e:
            logger.error(f"Failed to submit generation: {e}")
            return None

    def _submit_generation_rest(
        self, prompt: str, negative_prompt: str
    ) -> Optional[str]:
        import requests as http_requests

        url = f"{self._base_url}/generations"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_images": self.num_images,
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "presetStyle": LEONARDO_SETTINGS["preset"],
            "tiling": False,
            "public": False,
            "promptMagic": False,
        }
        if self.photo_real:
            payload["photoReal"] = True
            payload["alchemy"] = True
        elif self.alchemy:
            payload["alchemy"] = True
        if not self.photo_real:
            payload["modelId"] = self.model_id

        try:
            response = http_requests.post(
                url, json=payload, headers=headers, timeout=30
            )
            response.raise_for_status()
            data = response.json()
            sd_job = data.get("sdGenerationJob", {})
            generation_id = sd_job.get("generationId")
            if generation_id:
                return generation_id
            logger.error(f"No generationId in REST response: {data}")
            return None
        except Exception as e:
            logger.error(f"Failed to submit generation via REST: {e}")
            return None

    def wait_for_generation(
        self,
        generation_id: str,
        poll_interval: int = 5,
        timeout: int = 180,
    ) -> Optional[List[Dict]]:
        if self.dry_run:
            return [
                {"url": f"https://example.com/dry-run-{i}.png", "id": f"img-{i}"}
                for i in range(self.num_images)
            ]

        api = self._get_api()
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                result = api.get_single_generation(generation_id)
                if isinstance(result, dict):
                    status = result.get("generations_by_pk", {}).get("status", "")
                    if status == "COMPLETE":
                        images = result.get("generations_by_pk", {}).get(
                            "generated_images", []
                        )
                        return [
                            {"url": img.get("url"), "id": img.get("id")}
                            for img in images
                            if img.get("url")
                        ]
                    elif status == "FAILED":
                        logger.error(f"Generation {generation_id} failed")
                        return None
            except Exception as e:
                logger.debug(f"Poll error (will retry): {e}")

            time.sleep(poll_interval)

        logger.error(f"Generation {generation_id} timed out after {timeout}s")
        return None

    def download_image(self, url: str, output_path: Path) -> bool:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                import requests

                response = requests.get(
                    url,
                    headers={"Referer": "https://app.leonardo.ai/"},
                    timeout=60,
                )
                response.raise_for_status()
                with open(output_path, "wb") as f:
                    f.write(response.content)
            except ImportError:
                req = urllib.request.Request(url)
                req.add_header("Referer", "https://app.leonardo.ai/")
                with urllib.request.urlopen(req) as resp:
                    with open(output_path, "wb") as f:
                        f.write(resp.read())
            return True
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return False

    def generate_category(
        self,
        category: str,
        prompts: List[Dict],
        output_dir: str,
    ) -> List[GenerationResult]:
        images_dir = Path(output_dir) / category / "synthetic" / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        results = []
        generation_ids = []

        logger.info(f"Submitting {len(prompts)} generation requests for {category}...")

        for prompt_entry in tqdm(prompts, desc=f"Submitting {category}"):
            generation_id = self.submit_generation(
                prompt=prompt_entry["prompt"],
                negative_prompt=prompt_entry["negative_prompt"],
            )

            if generation_id:
                generation_ids.append((prompt_entry, generation_id))
            else:
                results.append(
                    GenerationResult(
                        prompt_id=prompt_entry["id"],
                        category=category,
                        item=prompt_entry["item"],
                        success=False,
                        error="Failed to submit generation",
                    )
                )

        logger.info(
            f"Submitted {len(generation_ids)} generations, waiting for completion..."
        )

        for prompt_entry, gen_id in tqdm(generation_ids, desc=f"Polling {category}"):
            images = self.wait_for_generation(gen_id)

            if images and len(images) > 0:
                for i, img_info in enumerate(images):
                    url = img_info.get("url")
                    if not url:
                        continue

                    item_slug = prompt_entry["item"].replace(" ", "_").replace(",", "")
                    ext = Path(urllib.parse.urlparse(url).path).suffix or ".jpg"
                    filename = f"{item_slug}_{prompt_entry['id']}_{i}{ext}"
                    local_path = images_dir / filename

                    if self.download_image(url, local_path):
                        results.append(
                            GenerationResult(
                                prompt_id=prompt_entry["id"],
                                category=category,
                                item=prompt_entry["item"],
                                generation_id=gen_id,
                                image_url=url,
                                local_path=str(local_path),
                                success=True,
                            )
                        )
                    else:
                        results.append(
                            GenerationResult(
                                prompt_id=prompt_entry["id"],
                                category=category,
                                item=prompt_entry["item"],
                                generation_id=gen_id,
                                image_url=url,
                                success=False,
                                error="Download failed",
                            )
                        )
            else:
                results.append(
                    GenerationResult(
                        prompt_id=prompt_entry["id"],
                        category=category,
                        item=prompt_entry["item"],
                        generation_id=gen_id,
                        success=False,
                        error="Generation timed out or failed",
                    )
                )

        report_path = (
            Path(output_dir) / category / "synthetic" / "generation_report.json"
        )
        with open(report_path, "w") as f:
            json.dump(
                {
                    "category": category,
                    "timestamp": datetime.now().isoformat(),
                    "total_submitted": len(generation_ids),
                    "total_successful": sum(1 for r in results if r.success),
                    "total_failed": sum(1 for r in results if not r.success),
                    "model_id": self.model_id,
                    "photo_real": self.photo_real,
                    "alchemy": self.alchemy,
                    "dimensions": f"{self.width}x{self.height}",
                    "results": [asdict(r) for r in results],
                },
                f,
                indent=2,
            )

        return results


def run_image_generation(
    all_prompts: Dict[str, List[Dict]],
    output_dir: str,
    api_key: str,
    model_id: Optional[str] = None,
    photo_real: bool = False,
    alchemy: bool = False,
    width: int = 1024,
    height: int = 1024,
    dry_run: bool = False,
) -> None:
    generator = LeonardoGenerator(
        api_key=api_key,
        model_id=model_id,
        width=width,
        height=height,
        photo_real=photo_real,
        alchemy=alchemy,
        dry_run=dry_run,
    )

    total_prompts = sum(len(p) for p in all_prompts.values())
    cost_estimate = generator.estimate_cost(total_prompts)

    print("\n" + "=" * 60)
    print("LEONARDO.AI IMAGE GENERATION")
    print("=" * 60)
    print(f"  Categories: {', '.join(all_prompts.keys())}")
    print(f"  Total prompts: {total_prompts}")
    print(f"  Model: {model_id or LEONARDO_SETTINGS['model_id']}")
    print(f"  PhotoReal: {photo_real}")
    print(f"  Alchemy: {alchemy}")
    print(f"  Dimensions: {width}x{height}")
    print(f"  Estimated cost: {cost_estimate['total_credits']} credits")
    print(
        f"  ({cost_estimate['cost_per_image']} credits/image × {total_prompts} images)"
    )
    print("=" * 60)

    if dry_run:
        print(
            "\n[DRY RUN] No images will be generated. Use without --dry-run to generate."
        )
        return

    credits = generator._check_credits()
    if credits is not None:
        print(f"  Current credits: {credits:.1f}")
        if credits < cost_estimate["total_credits"]:
            print(
                f"\n⚠ WARNING: Insufficient credits ({credits:.1f} available, "
                f"{cost_estimate['total_credits']} needed)"
            )
            print("Generation may fail. Consider reducing prompts or adding credits.")
            response = input("Continue anyway? [y/N] ")
            if response.lower() not in ("y", "yes"):
                print("Aborted.")
                return

    all_results = {}
    for category, prompts in all_prompts.items():
        logger.info(f"\nGenerating images for {category}...")
        results = generator.generate_category(category, prompts, output_dir)
        all_results[category] = results

        successful = sum(1 for r in results if r.success)
        failed = sum(1 for r in results if not r.success)
        print(f"  {category:20s}: {successful} generated, {failed} failed")

    print("\n" + "=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)

    total_successful = 0
    total_failed = 0
    for category, results in all_results.items():
        successful = sum(1 for r in results if r.success)
        failed = sum(1 for r in results if not r.success)
        total_successful += successful
        total_failed += failed
        print(f"  {category:20s}: {successful} generated, {failed} failed")

    print(f"\n  Total: {total_successful} generated, {total_failed} failed")
    print("=" * 60)


# =============================================================================
# EXAMPLES DISPLAY
# =============================================================================


def show_examples() -> None:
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
    print(f"  Model ID: {LEONARDO_SETTINGS['model_id']}")
    print(f"  Preset: {LEONARDO_SETTINGS['preset']}")
    print(f"  Guidance Scale: {LEONARDO_SETTINGS['guidance_scale']}")
    print(f"  Steps: {LEONARDO_SETTINGS['steps']}")
    print(f"  Dimensions: {LEONARDO_SETTINGS['width']}x{LEONARDO_SETTINGS['height']}")
    print(f"\nAvailable Models:")
    for model_key, model_info in LEONARDO_MODELS.items():
        print(
            f"  {model_key}: {model_info['name']} ({model_info['cost_per_image']} credit/image)"
        )
    print(f"\nTips:")
    for tip in LEONARDO_SETTINGS["tips"]:
        print(f"  • {tip}")

    print(f"\nToken Budget (Free Tier):")
    print(f"  • 150 tokens per day")
    print(f"  • ~1-4 credits per image depending on model and settings")
    print(f"  • Can generate ~40-150 images daily on free tier")
    print(f"\nFor 7 categories × 10 prompts = 70 images:")
    print(f"  • Standard (Vision XL): 70-140 credits")
    print(f"  • PhotoReal v2: 140-280 credits")
    print("=" * 80)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Generate AI prompts and images for synthetic product images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate prompts only (no API key needed)
  uv run generate-synthetic

  # Generate prompts for specific categories
  uv run generate-synthetic --categories electronics,jewelry

  # Generate prompts AND images via Leonardo.ai
  uv run generate-synthetic --generate-images --api-key YOUR_KEY

  # Estimate cost without generating
  uv run generate-synthetic --generate-images --dry-run

  # Generate with PhotoReal v2 mode
  uv run generate-synthetic --generate-images --photo-real

  # Generate with custom model
  uv run generate-synthetic --generate-images --model leonardo-kino-xl

  # Use API key from environment variable
  export LEONARDO_API_KEY=your_key
  uv run generate-synthetic --generate-images
        """,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory (default: current directory)",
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

    # Image generation flags
    parser.add_argument(
        "--generate-images",
        action="store_true",
        help="Generate images via Leonardo.ai API (requires API key)",
    )

    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Leonardo.ai API key (or set LEONARDO_API_KEY env var)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="leonardo-vision-xl",
        choices=list(LEONARDO_MODELS.keys()),
        help="Leonardo.ai model to use (default: leonardo-vision-xl)",
    )

    parser.add_argument(
        "--photo-real",
        action="store_true",
        help="Enable PhotoReal v2 mode for realistic product shots (more credits)",
    )

    parser.add_argument(
        "--alchemy",
        action="store_true",
        help="Enable Alchemy mode for better detail (more credits)",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Image width in pixels (default: 1024)",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1024,
        help="Image height in pixels (default: 1024)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show cost estimate without actually generating images",
    )

    args = parser.parse_args()

    if args.examples:
        show_examples()
        return

    if args.categories.lower() == "all":
        categories = None
    else:
        categories = [c.strip() for c in args.categories.split(",")]
        invalid = [c for c in categories if c not in CATEGORY_CONFIG]
        if invalid:
            print(f"Error: Invalid categories: {', '.join(invalid)}")
            print(f"Available categories: {', '.join(CATEGORY_CONFIG.keys())}")
            return

    all_prompts = generate_all_prompts(
        args.output_dir, args.prompts_per_category, categories
    )

    if all_prompts and args.generate_images:
        api_key = args.api_key or os.environ.get("LEONARDO_API_KEY")
        if not api_key and not args.dry_run:
            print("\nError: API key required for image generation.")
            print("Set LEONARDO_API_KEY environment variable or use --api-key")
            print("Get your key at: https://app.leonardo.ai/api-access")
            return

        model_id = LEONARDO_MODELS.get(args.model, {}).get("model_id")

        run_image_generation(
            all_prompts=all_prompts,
            output_dir=args.output_dir,
            api_key=api_key,
            model_id=model_id,
            photo_real=args.photo_real,
            alchemy=args.alchemy,
            width=args.width,
            height=args.height,
            dry_run=args.dry_run,
        )
    elif all_prompts and not args.generate_images:
        print("\nLeonardo.ai Usage Tips:")
        for tip in LEONARDO_SETTINGS["tips"]:
            print(f"  • {tip}")
        print("\nNext steps:")
        print("  1. Sign up at https://leonardo.ai (free tier: 150 credits/day)")
        print("  2. Use prompts from the generated JSON files")
        print("  3. Or generate images automatically:")
        print("     uv run generate-synthetic --generate-images --api-key YOUR_KEY")


if __name__ == "__main__":
    main()
