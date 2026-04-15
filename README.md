# Image Dataset Generator Toolkit

A toolkit for building diverse, high-quality product image datasets for background removal testing.

## Scripts

| Script | Purpose | Key Features |
|--------|---------|--------------|
| `download_dataset.py` | Download images from ABO, Kaggle, or local sources | ABO (public S3, no auth), Kaggle (API key), local import |
| `generate_synthetic.py` | Generate AI prompts for synthetic images | 7 categories, 160+ items, Leonardo.ai prompts |
| `filter_quality.py` | Quality filtering with lenient/strict modes | Background analysis, blur detection, occupancy checks |
| `validate_dataset.py` | Dataset validation and coverage assessment | Challenge detection, difficulty scoring, source filtering |

## Quick Start

```bash
# Install dependencies
uv sync

# Download from ABO (default, no auth needed)
python download_dataset.py --categories all --max-images 50

# Download smaller ABO images (3GB vs 110GB)
python download_dataset.py --source abo --abo-resolution small --categories all

# Download from Kaggle (requires ~/.kaggle/kaggle.json)
python download_dataset.py --source kaggle --categories apparel --max-images 50

# Use both sources
python download_dataset.py --source abo,kaggle --categories all

# Import from local directory
python download_dataset.py --source local --source-path /path/to/images --categories all
```

## Sources

### ABO (Amazon Berkeley Objects) — Primary

- 147,702 products, 398,212 catalog images on white backgrounds
- Public S3 bucket — no AWS account needed
- CC BY 4.0 license
- Covers all 7 categories
- Can download original (high quality) or small (256px) images

### Kaggle — Optional Secondary

Requires API key at `~/.kaggle/kaggle.json`. Good for:
- Apparel/fashion (`paramaggarwal/fashion-product-images-dataset`)
- Furniture (`udaysankarmukherjee/furniture-image-dataset`)
- Jewelry (`sapnilpatel/tanishq-jewellery-dataset`)

### Local — Fallback

Import images from any local directory into the dataset structure.

## Script Details

### download_dataset.py

```bash
# Core options
python download_dataset.py --source abo --categories electronics,furniture --max-images 50
python download_dataset.py --source kaggle --categories apparel
python download_dataset.py --source abo,kaggle --categories all --max-images 50
python download_dataset.py --source local --source-path /path/to/images --categories all

# ABO resolution
python download_dataset.py --abo-resolution small   # 256px, ~3GB total
python download_dataset.py --abo-resolution original # Full resolution, ~110GB total
```

Categories: `electronics`, `furniture`, `collectibles`, `jewelry`, `school_supplies`, `apparel`, `sports_equipment`, or `all`

### generate_synthetic.py

```bash
# Generate prompts for all categories
python generate_synthetic.py

# Generate for specific categories
python generate_synthetic.py --categories electronics,jewelry

# Show example prompts
python generate_synthetic.py --examples

# Custom output and count
python generate_synthetic.py --output-dir ./dataset --prompts-per-category 20
```

### filter_quality.py

```bash
# Filter all images
python filter_quality.py --input ./dataset --output ./filtered

# Filter only real (public) images
python filter_quality.py --input ./dataset --output ./filtered --source public

# Filter specific categories
python filter_quality.py --input ./dataset --categories electronics,furniture

# Strict mode
python filter_quality.py --input ./dataset --output ./filtered --mode strict
```

### validate_dataset.py

```bash
# Validate all
python validate_dataset.py ./dataset

# Validate only real (public) images
python validate_dataset.py ./dataset --source public

# Validate specific categories
python validate_dataset.py ./dataset --categories electronics,jewelry

# Generate checklist
python validate_dataset.py ./dataset --generate-checklist
```

## Dataset Structure

```
dataset/
├── electronics/
│   ├── public/          # Real images (from ABO, Kaggle, or local)
│   └── synthetic/       # Synthetic prompts + generated images
├── furniture/
│   ├── public/
│   └── synthetic/
├── collectibles/
│   ├── public/
│   └── synthetic/
├── jewelry/
│   ├── public/
│   └── synthetic/
├── school_supplies/
│   ├── public/
│   └── synthetic/
├── apparel/
│   ├── public/
│   └── synthetic/
└── sports_equipment/
    ├── public/
    └── synthetic/
```

## Categories & ABO Product Types

| Category | ABO Product Types | Target |
|----------|-------------------|--------|
| **Electronics** | PHONE, WATCH, SMARTWATCH, LAPTOP, TABLET_COMPUTER, MONITOR, HEADPHONES, CAMERA, SPEAKER | 50+ images |
| **Furniture** | CHAIR, TABLE, SOFA, DESK, BOOKCASE, SHELF, CABINET, BED | 50+ images |
| **Collectibles** | TOY, FIGURINE, MODEL_KIT, ACTION_FIGURE, TRADING_CARD | 50+ images |
| **Jewelry** | RING, NECKLACE, BRACELET, EARRINGS, PENDANT, BROOCH | 50+ images |
| **School Supplies** | PEN, PENCIL, NOTEBOOK, CALCULATOR, BINDER, BACKPACK | 50+ images |
| **Apparel** | SHIRT, PANTS, DRESS, JACKET, SHOES, SWEATER | 50+ images |
| **Sports Equipment** | RACKET, BALL, FRISBEE, FITNESS_EQUIPMENT, HELMET | 50+ images |

## Quality Filter Criteria

### Lenient Mode (Default)
- Min resolution: 512x512
- Background: Light colors allowed (off-white, cream)
- Background ratio: 60%+
- Product size: 25-90% of frame
- Sharpness: Basic quality acceptable

### Strict Mode
- Min resolution: 1024x1024
- Background: Near-white only (240/255+)
- Background ratio: 85%+
- Product size: 40-80% of frame
- Sharpness: High quality required
- Edge quality: Clean edges only
- Text detection: No overlays allowed

## Validation Metrics

- **Image Count**: 50+ per category
- **Challenge Coverage**: 70%+ of category-specific challenges
- **Difficulty Distribution**: Easy/Medium/Hard balance
- **Quality**: <5% background removal failure rate

## Dependencies

Core (installed with `uv sync`):
- numpy, pillow, tqdm, requests, opencv-python, boto3, pandas

Optional:
- `pip install kaggle kagglehub` — for Kaggle source
- `pip install scikit-image` — for advanced metrics

## License

MIT License. Please respect individual dataset licenses:
- ABO: CC BY 4.0
- Kaggle datasets: Varies by dataset