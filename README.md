# MRZ Reader

A local single-document web application: upload a passport PDF or a photo of the biodata page, locate the MRZ, preview the cropped region, and return the name in MRZ order (primary identifier first, secondary identifiers next, spaces in place of fillers). No passport expiry, authenticity, nationality eligibility, or application validation is performed.

## macOS setup (Apple Silicon)

Use Python 3.11 or 3.12 for broad compatibility. Open Terminal, navigate into this extracted folder, and run:

```bash
brew install python@3.11 tesseract
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the required Tesseract OCR-B model (`ocrb.traineddata`, Apache-2.0):

```bash
mrz_ocrb_dir="$HOME/Library/Caches/mrz-reader/tessdata"
mkdir -p "$mrz_ocrb_dir"
curl -fL 'https://raw.githubusercontent.com/Shreeshrii/tessdata_ocrb/0daabbebc043922effa111711a5804467bf961d4/ocrb.traineddata' -o "$mrz_ocrb_dir/ocrb.traineddata"
printf '%s  %s\n' 'f4631039e140e674518e8adb39b41751ef62e6338686d5fff6c1c707e591b829' "$mrz_ocrb_dir/ocrb.traineddata" | shasum -a 256 -c -
```

Start the local server with `./start.command` (or `MRZ_OCRB_DIR="$mrz_ocrb_dir" OMP_THREAD_LIMIT=1 .venv/bin/python app.py`) and open http://127.0.0.1:8765. Stop with `Control+C`.

## Usage

1. Choose or drop a PDF (up to 100 pages) or an image (JPEG, PNG, WebP, HEIC/HEIF, TIFF, BMP, GIF) up to 40 MiB.
2. Select **Extract MRZ**.
3. Inspect the cropped MRZ and copy the name. Verify against the crop before recording it in another system.
4. Select **Clear** to remove the displayed result and selected file.

## Architecture

- `app.py`: Python standard-library HTTP server, loopback-only (`127.0.0.1:8765`), single `POST /api/extract` endpoint, static frontend, JSON output, explicit startup verification of Tesseract, `ocrb.traineddata`, and `fastmrz`.
- `pipeline.py`: Input validation (`40 MiB`, `100` pages, `30 s` deadline, `64 MP` decoded image cap), pixel-bounded `2000 px` discovery rendering, `300 DPI` source rendering, perspective rectification, TD3 parsing (including ICAO empty primary identifiers), and extraction entry point.
- `fast_mrz.py`: Single-pass `FastReader` using FastMRZ neural detection/CTC recognition, alternate isotropic geometry retry (`iso=True`), and independent OCR-B verification with targeted background normalization, CLAHE, Otsu, and rescaling retries.
- `static/`: Minimal HTML/CSS/JS frontend.
- `tests/`: Unit, server, and local benchmark suite.

## Test

```bash
OMP_THREAD_LIMIT=1 .venv/bin/python -m unittest discover -s tests -v
```

Run the local benchmark against an evaluation manifest:

```bash
OMP_THREAD_LIMIT=1 .venv/bin/python tests/benchmark.py /path/to/manifest.json --ocrb-dir "$HOME/Library/Caches/mrz-reader/tessdata"
```
