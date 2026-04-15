# Image Dataset Generator Toolkit

A comprehensive Python toolkit for building diverse, high-quality image datasets for machine learning and computer vision tasks. This toolkit provides automated and manual workflows for downloading, validating, filtering, and organizing images from multiple public and synthetic sources.

---

## Table of Contents

1. [Overview](#overview)
2. [Scripts Overview](#scripts-overview)
3. [Quick Start Guide](#quick-start-guide)
4. [Detailed Usage](#detailed-usage)
5. [Dataset Structure](#dataset-structure)
6. [Categories and Sources](#categories-and-sources)
7. [Quality Filter Criteria](#quality-filter-criteria)
8. [Validation Metrics](#validation-metrics)
9. [Manual Download Tips](#manual-download-tips)
10. [Troubleshooting](#troubleshooting)
11. [Resources and License](#resources-and-license)

---

## Overview

The Image Dataset Generator Toolkit is designed to help researchers, developers, and ML practitioners create well-structured, diverse image datasets. It supports multiple image sources including public datasets (Kaggle, Open Images, COCO, etc.) and synthetic generation.

### Key Features

- **Automated downloading** from popular image sources
- **Quality filtering** with configurable criteria (lenient/strict)
- **Duplicate detection** using perceptual hashing
- **Category-wise organization** for structured datasets
- **Validation metrics** and dataset health checks
- **Modular design** for easy extension

---

## Scripts Overview

| Script | Purpose | Key Features |
|--------|---------|--------------|
| `download_dataset.py` | Download from public sources (Kaggle, Open Images, etc.) | Multi-source support, category organization, download instructions |
| `generate_synthetic.py` | Generate AI prompts for synthetic images | Leonardo.ai integration, 7 categories, 160+ items |
| `filter_quality.py` | Quality filtering with lenient/strict modes | Background analysis, blur detection, occupancy checks |
| `validate_dataset.py` | Dataset validation and coverage assessment | Challenge detection, difficulty scoring, gap analysis |

---

## Quick Start Guide

### Prerequisites

- Python 3.8+
- [uv](https://github.com/astral-sh/uv) package manager (recommended)
- 10GB+ free disk space (varies by dataset size)

### Installation

```bash
# Clone or navigate to the toolkit directory
cd /path/to/image-dataset-generator

# Using uv (recommended - faster and more reliable)
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# Or using traditional pip
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Verify installation
python --version
uv pip list | grep -E "(opencv|numpy|PIL)"  # or: pip list | grep -E "(opencv|numpy|PIL)"
```

### Basic Usage Workflow

```bash
# 1. Download images
python download_images.py --source urls.txt --output ./raw_images

# 2. Validate the downloaded dataset
python validate_dataset.py --input ./raw_images --report validation_report.json

# 3. Filter for quality images
python filter_quality.py --input ./raw_images --output ./filtered_images --mode strict

# 4. Organize into train/val/test splits
python organize_dataset.py --input ./filtered_images --output ./dataset --split 0.7 0.15 0.15
```

---

## Detailed Usage

### 1. `download_images.py`

Bulk download images from multiple sources.

```bash
# Download from URL list file (one URL per line)
python download_images.py --source urls.txt --output ./downloads --threads 8

# Download from CSV with metadata
python download_images.py --source data.csv --url-column image_url --label-column category --output ./downloads

# Download with custom timeout and retries
python download_images.py --source urls.txt --output ./downloads --timeout 30 --retries 3 --delay 1.0
```

**Arguments:**
- `--source`: Path to URL list file or CSV
- `--output`: Output directory for downloaded images
- `--threads`: Number of parallel download threads (default: 4)
- `--timeout`: Request timeout in seconds (default: 10)
- `--retries`: Number of retry attempts (default: 3)
- `--delay`: Delay between requests in seconds (default: 0.5)

**Input Format (urls.txt):**
```
https://example.com/image1.jpg
https://example.com/image2.jpg
https://example.com/image3.png
```

---

### 2. `validate_dataset.py`

Validate dataset integrity and generate quality reports.

```bash
# Basic validation
python validate_dataset.py --input ./dataset --report report.json

# Detailed validation with image inspection
python validate_dataset.py --input ./dataset --report report.json --inspect-images --sample-size 100

# Validate specific categories only
python validate_dataset.py --input ./dataset --categories clothing,electronics --report report.json
```

**Arguments:**
- `--input`: Input dataset directory
- `--report`: Path to output JSON report
- `--inspect-images`: Enable deep image inspection (slower)
- `--sample-size`: Number of images to sample for inspection
- `--categories`: Comma-separated list of categories to validate

**Validation Checks:**
- File format verification (jpg, jpeg, png, webp, gif, bmp)
- Corrupt file detection
- Duplicate filename detection
- Metadata consistency
- Category folder structure

---

### 3. `filter_quality.py`

Filter images by quality criteria and remove duplicates.

```bash
# Lenient filtering (keeps more images)
python filter_quality.py --input ./raw --output ./filtered --mode lenient

# Strict filtering (high quality only)
python filter_quality.py --input ./raw --output ./filtered --mode strict

# Custom resolution requirements
python filter_quality.py --input ./raw --output ./filtered --min-width 512 --min-height 512

# Deduplication only
python filter_quality.py --input ./raw --output ./filtered --dedup-only --hash-threshold 8
```

**Arguments:**
- `--input`: Input directory containing images
- `--output`: Output directory for filtered images
- `--mode`: Filter mode: `lenient` or `strict`
- `--min-width`: Minimum image width in pixels
- `--min-height`: Minimum image height in pixels
- `--dedup-only`: Only perform deduplication
- `--hash-threshold`: Perceptual hash difference threshold (default: 10)
- `--remove-blur`: Remove blurry images
- `--blur-threshold`: Blur detection threshold (default: 100)

---

### 4. `organize_dataset.py`

Organize dataset into structured splits and categories.

```bash
# Standard train/val/test split
python organize_dataset.py --input ./filtered --output ./dataset --split 0.7 0.15 0.15

# Organize with category mapping
python organize_dataset.py --input ./raw --output ./dataset --mapping category_map.json

# Copy instead of move
python organize_dataset.py --input ./filtered --output ./dataset --split 0.8 0.1 0.1 --copy

# Custom split names
python organize_dataset.py --input ./filtered --output ./dataset --split 0.6 0.2 0.2 --splits train val test
```

**Arguments:**
- `--input`: Input directory with categorized images
- `--output`: Output directory for organized dataset
- `--split`: Space-separated split ratios (must sum to 1.0)
- `--splits`: Split names (default: train val test)
- `--mapping`: JSON file with category name mappings
- `--copy`: Copy files instead of moving them
- `--seed`: Random seed for reproducible splits

**Category Mapping Format (category_map.json):**
```json
{
  "shirts": "clothing/tops",
  "pants": "clothing/bottoms",
  "phones": "electronics/mobile"
}
```

---

## Dataset Structure

### Recommended Directory Structure

```
dataset/
├── train/
│   ├── category_A/
│   │   ├── img_001.jpg
│   │   ├── img_002.jpg
│   │   └── ...
│   ├── category_B/
│   └── ...
├── val/
│   ├── category_A/
│   ├── category_B/
│   └── ...
├── test/
│   ├── category_A/
│   ├── category_B/
│   └── ...
└── metadata.json
```

### Metadata Format

```json
{
  "created_at": "2024-01-15T10:30:00",
  "total_images": 15000,
  "categories": {
    "clothing": {
      "train": 3500,
      "val": 750,
      "test": 750
    },
    "electronics": {
      "train": 2800,
      "val": 600,
      "test": 600
    }
  },
  "splits": {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
  }
}
```

---

## Categories and Sources

### Supported Categories

| Category | Description | Public Sources | Target |
|----------|-------------|----------------|--------|
| **Electronics** | Gadgets, devices, smart watches, TVs, mobile phones | Kaggle, Open Images, ABO | 50 public + 10 synthetic |
| **Furniture** | Home and office furniture | Kaggle, Open Images | 50 public + 10 synthetic |
| **Collectibles** | Toys, figurines, memorabilia | Kaggle, Open Images | 50 public + 10 synthetic |
| **Jewelry** | Rings, necklaces, watches, accessories | Kaggle, DeepFashion | 50 public + 10 synthetic |
| **School Supplies** | Notebooks, pens, backpacks, calculators | Kaggle, Open Images | 50 public + 10 synthetic |
| **Apparel** | Clothing, fashion items | Kaggle, DeepFashion, COCO | 50 public + 10 synthetic |
| **Sports Equipment** | Rackets, hoops, nets with holes/openings | Kaggle, Open Images | 50 public + 10 synthetic |

### Electronics Subcategories
- **Smart Watches**: Fitness trackers, smartwatches with various bands
- **TVs**: Flat screen TVs, 4K displays, monitors
- **Mobile Phones**: Smartphones, cell phones, tablets with mobile connectivity

### Sports Equipment Details
Sports equipment category specifically includes items with holes/openings to test edge detection:
- **Rackets**: Tennis, badminton, squash rackets with string patterns
- **Hoops & Nets**: Basketball hoops, soccer goals, volleyball nets
- **Rings & Discs**: Frisbees, hula hoops, throwing rings, disc golf discs

### Source Details

| Source | Type | Access | License | Typical Size |
|--------|------|--------|---------|--------------|
| **COCO** | Public | Download/API | CC BY 4.0 | 330K images |
| **Open Images** | Public | Download/TFRecords | CC BY 4.0 | 9M images |
| **DeepFashion** | Public | Request Access | Research Only | 800K images |
| **ABO (Amazon)** | Public | Download | CC BY 4.0 | 398K images |
| **Kaggle Datasets** | Public | API/Download | Varies | Varies |
| **Food-101** | Public | Download | BSD License | 101K images |
| **iNaturalist** | Public | Download | Various | 2.7M images |

---

## Quality Filter Criteria

### Lenient Mode

Recommended for initial dataset building and when quantity is prioritized.

| Criterion | Threshold | Description |
|-----------|-----------|-------------|
| Minimum Resolution | 256×256 px | Accepts smaller images, useful for thumbnails |
| Maximum Resolution | None | No upper limit |
| File Formats | JPG, PNG, WEBP, GIF | Accepts animated GIFs (first frame) |
| Blur Detection | Off | Does not filter blurry images |
| Color Channels | Any | Accepts grayscale and RGBA |
| Aspect Ratio | 0.2 - 5.0 | Very lenient aspect ratio range |
| File Size | > 1KB | Filters empty/corrupt files only |
| Duplicates | Remove exact | Removes only identical files |

### Strict Mode

Recommended for final production datasets and high-quality training data.

| Criterion | Threshold | Description |
|-----------|-----------|-------------|
| Minimum Resolution | 512×512 px | High-resolution requirement |
| Maximum Resolution | 4096×4096 px | Prevents memory issues |
| File Formats | JPG, PNG | High-quality formats only |
| Blur Detection | Laplacian Var > 100 | Filters out-of-focus images |
| Color Channels | RGB only | Full color images required |
| Aspect Ratio | 0.5 - 2.0 | Standard aspect ratios only |
| File Size | 10KB - 50MB | Filters tiny and oversized files |
| Duplicates | Perceptual Hash | Removes visually similar images |
| Corruption Check | Full decode | Validates complete image integrity |
| Metadata Check | Required | Ensures source attribution |

---

## Validation Metrics

### Dataset Health Metrics

| Metric | Description | Target Value |
|--------|-------------|--------------|
| **Integrity Score** | Percentage of valid, uncorrupted files | > 95% |
| **Coverage Score** | Percentage of categories with minimum images | > 90% |
| **Balance Score** | Standard deviation of images per category | < 20% |
| **Quality Score** | Percentage passing strict filters | > 80% |
| **Uniqueness Score** | Percentage of unique (non-duplicate) images | > 95% |

### Per-Image Metrics

```json
{
  "filename": "example.jpg",
  "validation_status": "passed",
  "metrics": {
    "resolution": "1920x1080",
    "file_size_kb": 245,
    "format": "JPEG",
    "blur_score": 156.7,
    "perceptual_hash": "a3f2b8c1",
    "aspect_ratio": 1.78,
    "color_mode": "RGB",
    "is_duplicate": false,
    "corruption_check": "passed"
  }
}
```

### Validation Report Example

```json
{
  "summary": {
    "total_images": 15234,
    "valid_images": 14890,
    "corrupt_images": 45,
    "duplicate_images": 299,
    "integrity_score": 97.7
  },
  "by_category": {
    "clothing": {
      "count": 5243,
      "valid": 5120,
      "average_resolution": "1024x768"
    },
    "electronics": {
      "count": 3891,
      "valid": 3856,
      "average_resolution": "1280x960"
    }
  },
  "recommendations": [
    "299 duplicate images detected - consider deduplication",
    "45 corrupt files found in ./raw/clothing/ - review needed"
  ]
}
```

---

## Manual Download Tips

### Kaggle

1. **Setup:**
   ```bash
   pip install kaggle
   # Place kaggle.json in ~/.kaggle/
   ```

2. **Download Dataset:**
   ```bash
   kaggle datasets download -d user/dataset-name
   unzip dataset-name.zip -d ./kaggle_data/
   ```

3. **API Usage:**
   ```python
   import kaggle
   kaggle.api.dataset_download_files('user/dataset-name', path='./data', unzip=True)
   ```

### Open Images

1. **Browser Download:**
   - Visit https://storage.googleapis.com/openimages/web/index.html
   - Select required classes and splits
   - Download images and annotations separately

2. **Command Line (recommended):**
   ```bash
   git clone https://github.com/cvdfoundation/open-images-dataset.git
   python open-images-dataset/download.py --classes "Cat,Dog" --dataset train
   ```

### ABO (Amazon Berkeley Objects)

1. **Download:**
   ```bash
   wget https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-images-small.tar
   tar -xvf abo-images-small.tar
   ```

2. **Metadata:**
   ```bash
   wget https://amazon-berkeley-objects.s3.amazonaws.com/metadata/abo-listings.tar
   ```

### COCO

1. **Images:**
   ```bash
   wget http://images.cocodataset.org/zips/train2017.zip
   wget http://images.cocodataset.org/zips/val2017.zip
   ```

2. **Annotations:**
   ```bash
   wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
   ```

3. **Python API:**
   ```python
   from pycocotools.coco import COCO
   coco = COCO('./annotations/instances_train2017.json')
   catIds = coco.getCatIds(catNms=['person', 'dog'])
   imgIds = coco.getImgIds(catIds=catIds)
   ```

### DeepFashion

1. **Request Access:**
   - Visit http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html
   - Complete the request form
   - Wait for approval email with download link

2. **Categories:**
   - Category and Attribute Prediction
   - In-shop Clothes Retrieval
   - Consumer-to-shop Clothes Retrieval
   - Fashion Landmark Detection

---

## Troubleshooting

### Common Issues

#### Download Failures

**Issue:** `Connection timeout` or `SSL verification failed`

**Solution:**
```bash
# Increase timeout
python download_images.py --source urls.txt --timeout 30 --retries 5

# Disable SSL verification (not recommended for production)
export PYTHONWARNINGS="ignore:Unverified HTTPS request"
```

#### Out of Memory

**Issue:** `MemoryError` during large dataset processing

**Solution:**
```bash
# Process in batches
python filter_quality.py --input ./raw --output ./filtered --batch-size 1000

# Use memory-efficient mode
python validate_dataset.py --input ./dataset --low-memory
```

#### Permission Errors

**Issue:** `Permission denied` when writing files

**Solution:**
```bash
# Check directory permissions
ls -la ./output/

# Fix permissions
chmod -R 755 ./output/

# Use sudo if necessary (not recommended)
sudo chown -R $USER:$USER ./output/
```

#### Duplicate Detection Slow

**Issue:** Perceptual hashing takes too long

**Solution:**
```bash
# Reduce hash size for faster processing
python filter_quality.py --input ./raw --output ./filtered --hash-size 8

# Use multithreading
python filter_quality.py --input ./raw --output ./filtered --threads 8
```

#### Corrupt ZIP Files

**Issue:** Downloaded datasets have corrupt archives

**Solution:**
```bash
# Verify archive integrity
unzip -t dataset.zip

# Re-download with verification
wget --continue --progress=bar:force dataset.zip
```

### Error Codes

| Code | Description | Resolution |
|------|-------------|------------|
| `E001` | Invalid image format | Check file extension and content |
| `E002` | File not found | Verify input path exists |
| `E003` | Permission denied | Check file/folder permissions |
| `E004` | Network error | Check internet connection, retry |
| `E005` | Out of disk space | Free up disk space or change output location |
| `E006` | Invalid split ratio | Ensure ratios sum to 1.0 |
| `E007` | Category not found | Check category folder names |
| `E008` | Duplicate hash collision | Adjust hash threshold |

### Getting Help

1. Check the `--help` flag for any script:
   ```bash
   python download_images.py --help
   ```

2. Enable verbose logging:
   ```bash
   python validate_dataset.py --input ./dataset --verbose --log-file debug.log
   ```

3. Report issues with sample data and error logs.

---

## Resources and License

### Documentation

- **API Reference:** See inline docstrings in each script
- **Examples:** Check `examples/` directory for sample workflows
- **Wiki:** [Project Wiki](https://github.com/yourusername/image-dataset-generator/wiki)

### Dependencies

```
Pillow>=9.0.0
requests>=2.28.0
pandas>=1.5.0
numpy>=1.21.0
tqdm>=4.64.0
imagehash>=4.3.0
opencv-python>=4.7.0
```

### License

This toolkit is released under the **MIT License**:

```
MIT License

Copyright (c) 2024 Image Dataset Generator Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Attribution

When using datasets created with this toolkit, please cite the original data sources:

```bibtex
@misc{image-dataset-generator,
  title={Image Dataset Generator Toolkit},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/image-dataset-generator}
}
```

### Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Support

- **Issues:** [GitHub Issues](https://github.com/yourusername/image-dataset-generator/issues)
- **Discussions:** [GitHub Discussions](https://github.com/yourusername/image-dataset-generator/discussions)
- **Email:** support@example.com

---

## Changelog

### v1.0.0 (2024-01-15)
- Initial release
- Added 4 core scripts
- Support for 6 major image sources
- Lenient and strict filtering modes

---

**Last Updated:** 2024-01-15  
**Version:** 1.0.0
