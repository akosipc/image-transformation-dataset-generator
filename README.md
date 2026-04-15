# Image Dataset Generator Toolkit

A toolkit for building diverse, high-quality product image datasets for background removal testing.

## Scripts

| Script | Purpose | Key Features |
|--------|---------|--------------|
| `download_dataset.py` | Download images from ABO, Kaggle, or local sources | ABO (public S3, no auth), Kaggle (API key), local import |
| `generate_synthetic.py` | Generate AI prompts and images via Leonardo.ai | 7 categories, 160+ items, prompt generation + API image generation |
| `filter_quality.py` | Quality filtering with lenient/strict modes | Background analysis, blur detection, occupancy checks |
| `validate_dataset.py` | Dataset validation and coverage assessment | Challenge detection, difficulty scoring, source filtering |

## Quick Start

```bash
# Install dependencies
uv sync

# Download from ABO (default, no auth needed)
uv run download-dataset --categories all --max-images 50

# Download smaller ABO images (3GB vs 110GB)
uv run download-dataset --source abo --abo-resolution small --categories all

# Download from Kaggle (requires ~/.kaggle/kaggle.json)
uv run download-dataset --source kaggle --categories apparel --max-images 50

# Use both sources
uv run download-dataset --source abo,kaggle --categories all

# Import from local directory
uv run download-dataset --source local --source-path /path/to/images --categories all
```

## Sources

### ABO (Amazon Berkeley Objects) — Primary

- 147,702 products, 398,212 catalog images on white backgrounds
- Public S3 bucket — no AWS account needed
- CC BY-NC 4.0 license (non-commercial)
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
uv run download-dataset --source abo --categories electronics,furniture --max-images 50
uv run download-dataset --source kaggle --categories apparel
uv run download-dataset --source abo,kaggle --categories all --max-images 50
uv run download-dataset --source local --source-path /path/to/images --categories all

# ABO resolution
uv run download-dataset --abo-resolution small   # 256px, ~3GB total
uv run download-dataset --abo-resolution original # Full resolution, ~110GB total
```

Categories: `electronics`, `furniture`, `collectibles`, `jewelry`, `school_supplies`, `apparel`, `sports_equipment`, or `all`

### generate_synthetic.py

```bash
# Generate prompts only (no API key needed)
uv run generate-synthetic

# Generate for specific categories
uv run generate-synthetic --categories electronics,jewelry

# Show example prompts
uv run generate-synthetic --examples

# Custom output and count
uv run generate-synthetic --output-dir ./dataset --prompts-per-category 20

# Generate prompts AND images via Leonardo.ai API
uv run generate-synthetic --generate-images --api-key YOUR_KEY

# Estimate cost without generating (--dry-run)
uv run generate-synthetic --generate-images --dry-run

# Generate with PhotoReal v2 for realistic product shots
uv run generate-synthetic --generate-images --photo-real

# Generate with custom model
uv run generate-synthetic --generate-images --model leonardo-kino-xl

# Use API key from environment variable
export LEONARDO_API_KEY=your_key
uv run generate-synthetic --generate-images
```

#### Leonardo.ai Models

| Model | Key | Cost/Image | Best For |
|-------|-----|-----------|----------|
| Leonardo Vision XL | `leonardo-vision-xl` | ~1 credit | General purpose, versatile |
| Leonardo Kino XL | `leonardo-kino-xl` | ~2 credits | Cinematic, good with PhotoReal |
| Leonardo Phoenix | `leonardo-diffusion-xl` | ~1 credit | Latest model, good quality |

Use `--photo-real` flag for realistic product photography (automatically enables alchemy; ~2-3 credits/image).
Use `--alchemy` flag for enhanced detail (~1 credit/image).

### filter_quality.py

```bash
# Filter all images
uv run filter-quality --input ./dataset --output ./filtered

# Filter only real (public) images
uv run filter-quality --input ./dataset --output ./filtered --source public

# Filter specific categories
uv run filter-quality --input ./dataset --categories electronics,furniture

# Strict mode
uv run filter-quality --input ./dataset --output ./filtered --mode strict
```

### validate_dataset.py

```bash
# Validate all
uv run validate-dataset ./dataset

# Validate only real (public) images
uv run validate-dataset ./dataset --source public

# Validate specific categories
uv run validate-dataset ./dataset --categories electronics,jewelry

# Generate checklist
uv run validate-dataset ./dataset --generate-checklist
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

| Category | ABO Product Types (verified) | ABO Listings | Target |
|----------|-------------------|-------------|--------|
| **Electronics** | CELLULAR_PHONE_CASE, HEADPHONES, ELECTRONIC_ADAPTER, BATTERY, etc. | ~42K | 50 public + 10 synthetic |
| **Furniture** | CHAIR, SOFA, TABLE, DESK, BED, CABINET, SHELF, OTTOMAN, etc. | ~5.5K | 50 public + 10 synthetic |
| **Collectibles** | WALL_ART, CANDLE, FIGURINE | ~70 | 50 public + 10 synthetic |
| **Jewelry** | FINERING, FINEEARRING, FINENECKLACEBRACELETANKLET, EARRING, NECKLACE, etc. | ~3.6K | 50 public + 10 synthetic |
| **School Supplies** | OFFICE_PRODUCTS, FILE_FOLDER, STORAGE_BINDER, BACKPACK | ~1K | 50 public + 10 synthetic |
| **Apparel** | SHOES, BOOT, SANDAL, HAT, HANDBAG, WALLET, etc. | ~12K | 50 public + 10 synthetic |
| **Sports Equipment** | SPORTING_GOODS, EXERCISE_BAND, EXERCISE_MAT | ~700 | 50 public + 10 synthetic |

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
- `uv pip install kaggle kagglehub` — for Kaggle source
- `uv pip install leonardo-api` — for Leonardo.ai image generation
- `uv pip install scikit-image` — for advanced metrics

## Setting Up API Keys

### Leonardo.ai (for image generation)

1. Sign up at https://app.leonardo.ai
2. Go to **API Access** in the toolbar
3. Generate a Production API key (you get $5 in free credits)
4. Copy your key and set it:

```bash
# Option 1: Environment variable (recommended)
export LEONARDO_API_KEY=your-key-here

# Option 2: .envrc file (auto-loaded by direnv)
cp .envrc.sample .envrc
# Edit .envrc and add your key

# Option 3: Command-line flag
uv run generate-synthetic --generate-images --api-key YOUR_KEY
```

### Kaggle (for dataset downloads)

1. Go to https://www.kaggle.com/settings → Account → Create New Token
2. Place the downloaded `kaggle.json` at `~/.kaggle/kaggle.json`
3. Or install: `uv pip install kaggle kagglehub`

## License

MIT License. Please respect individual dataset licenses:
- ABO: CC BY-NC 4.0 (non-commercial)
- Kaggle: Varies by dataset