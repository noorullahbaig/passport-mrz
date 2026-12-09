# MRZ Reader

A fast, privacy-first, **100% offline** passport MRZ (Machine-Readable Zone) extraction web application. Upload a passport PDF (up to 100 pages) or a photo of the biodata page to automatically locate the MRZ, rectify it upright, display the cropped MRZ for visual verification, and extract the exact TD3 name in MRZ order.

Built for high-reliability document intake where **exactness and zero silent false accepts** matter more than brute-force heuristics.

---

## Key Capabilities

- **Dual-Engine Independent Verification:** Combines **FastMRZ** (neural line detection + CTC ONNX recognizer) with independent **Tesseract OCR-B** verification. A name is accepted only when both recognizers agree and the TD3 second-line check digits support the identity.
- **Handles Real-World Submissions:** Works on multi-page passport booklets (1–100 pages), A4 scans, rotated PDFs and raster images (`0°`, `90°`, `180°`, `270°`), EXIF-oriented phone photos, photocopies, and dark/patterned security backgrounds.
- **Pixel-Bounded Discovery:** Renders discovery pages once at `~2000 px` on the long side without upscaling, preventing `24 MP` rendering blowups on unscaled `1 pt = 1 px` PDFs while preserving `300 DPI` source crops.
- **Targeted Confirmation Recovery:** Uses fast raw-grayscale OCR-B on ordinary scans (`0 ms` extra overhead) and triggers **Gaussian background normalization**, **CLAHE**, **Otsu binarization**, or **isotropic alternate geometry (`iso=True`)** only when raw confirmation fails.
- **Safety & Ambiguity Guards:** Scans every page before returning a result; rejects multi-passport PDFs (`ambiguous`), incomplete timeouts (`incomplete_search`), visas, and non-passport documents with `0` false accepts.
- **Local-Only & Zero-Framework:** Runs on `127.0.0.1:8765` using Python's standard-library `ThreadingHTTPServer`, in-memory processing (nothing saved to disk), strict CSP/origin checks, and zero cloud calls.

---

## Architecture

```mermaid
flowchart LR
    A["PDF / Image Upload<br/>(≤ 40 MiB, ≤ 100 pages)"] --> B["Input Validation<br/>& Decoding"]
    B --> C["Single-Pass Discovery<br/>(~2000 px long side)"]
    C --> D["FastMRZ Detection<br/>& CTC Recognition"]
    D -->|No / unresolved / edge-clipped| E["Alternate Isotropic<br/>Geometry (iso=True)"]
    D --> F["300 DPI Directional<br/>Perspective Crop"]
    E --> F
    F --> G["OCR-B Verification<br/>(1.0× / 0.85× raw)"]
    G -->|If unconfirmed| H["Targeted Retry:<br/>bg_norm → CLAHE → Otsu → 0.70×"]
    G --> I["Whole-Document<br/>Ambiguity Check"]
    H --> I
    I --> J["Exact MRZ Name,<br/>Upright Crop & Page #"]
```

---

## Measured Benchmark Progression (70 Real Submissions)

Evaluated offline on a confidential local dataset of 70 university submissions (`63` single-passport files including 14–70 page booklets, `6` non-passports, `1` two-passport 104-page PDF):

| Pipeline Stage | Accepted (`ok`) | Non-Passports Rejected | Median Latency | P95 Latency | Max Latency | Total 70-Doc Runtime |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline: Quick → Deep (OpenCV fallback)** | `44 / 70` (`62.9%`) | `6 / 6` | `2.95 s` | `31.61 s` | `48.44 s` | `585.8 s` (`9.8 min`) |
| **Native DOCSAID (`two_stage`, `45 s`)** | `23 / 70` (`32.9%`) | — | `9.95 s` | `45.52 s` | `48.82 s` | `921.6 s` (`15.4 min`) |
| **Streamlined FastMRZ (`2000 px`, 1-pass)** | `52 / 70` (`74.3%`) | `6 / 6` | `2.83 s` | `6.06 s` | `10.36 s` | `198.5 s` (`3.3 min`) |
| **Final Production (+ Targeted Recovery)** | **`61 / 70` (`87.1%`)*** | **`6 / 6` (`100%`)** | **`2.79 s`** | **`5.06 s`** | **`7.39 s`** | **`174.2 s` (`2.9 min`)** |

*\*`61 / 61` (`100%`) of eligible single-passport submissions within the `40 MiB` upload limit (`3` outliers `40.2–71.6 MiB` are rejected by the size policy; `0` cross-engine name or page disagreements).*

---

## Setup (macOS / Apple Silicon)

Requires **Python 3.11 or 3.12** and **Tesseract OCR**.

```bash
brew install python@3.11 tesseract
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download and verify the required Tesseract **OCR-B** model (`ocrb.traineddata`, Apache-2.0):

```bash
mrz_ocrb_dir="$HOME/Library/Caches/mrz-reader/tessdata"
mkdir -p "$mrz_ocrb_dir"
curl -fL 'https://raw.githubusercontent.com/Shreeshrii/tessdata_ocrb/0daabbebc043922effa111711a5804467bf961d4/ocrb.traineddata' \
  -o "$mrz_ocrb_dir/ocrb.traineddata"
printf '%s  %s\n' 'f4631039e140e674518e8adb39b41751ef62e6338686d5fff6c1c707e591b829' "$mrz_ocrb_dir/ocrb.traineddata" | shasum -a 256 -c -
```

### Run Locally

```bash
./start.command
```

Or manually:

```bash
MRZ_OCRB_DIR="$HOME/Library/Caches/mrz-reader/tessdata" OMP_THREAD_LIMIT=1 .venv/bin/python app.py
```

Open **http://127.0.0.1:8765** in your browser. Press `Control+C` in Terminal to stop.

---

## Usage & Supported Formats

1. Drag and drop or select a **PDF** (up to 100 pages) or **Image** (`JPEG`, `PNG`, `WebP`, `HEIC/HEIF`, `TIFF`, `BMP`, `GIF`) up to **40 MiB**.
2. Click **Extract MRZ**.
3. Compare the extracted name against the rectified MRZ crop and click **Copy**.
4. Click **Clear** before processing the next document.

**Sample fixture:** [sample-specimen.pdf](file:///Users/noorullah/Developer/passport_mrz/sample-specimen.pdf) is a synthetic two-page PDF containing a fictional ICAO specimen MRZ on page 2 (`ERIKSSON ANNA MARIA`).

---

## Project Structure

- [app.py](file:///Users/noorullah/Developer/passport_mrz/app.py) — Loopback-only `ThreadingHTTPServer`, `/api/status`, `/api/extract`, single-flight extraction lock, startup dependency checks.
- [pipeline.py](file:///Users/noorullah/Developer/passport_mrz/pipeline.py) — Input validation, pixel-bounded `render_discovery()`, `300 DPI` `render_highres()`, perspective rectification, ICAO TD3 parsing (`read_name_line`, `second_line_evidence`), and `extract()`.
- [fast_mrz.py](file:///Users/noorullah/Developer/passport_mrz/fast_mrz.py) — Single-pass `FastReader` with primary + alternate geometry, candidate-level failure isolation, and targeted OCR-B verification (`bg_norm`, `CLAHE`, `Otsu`, `0.70×`).
- [static/](file:///Users/noorullah/Developer/passport_mrz/static/index.html) — Lightweight HTML/CSS/JS frontend.
- [tests/](file:///Users/noorullah/Developer/passport_mrz/tests/test_pipeline.py) — Automated unit, server, and benchmark suite.

---

## Testing & Benchmarking

Run the full automated regression suite (`26` tests):

```bash
OMP_THREAD_LIMIT=1 .venv/bin/python -m unittest discover -s tests -v
```

Prepare a public/synthetic evaluation suite and run the benchmark:

```bash
.venv/bin/python tests/prepare_benchmark.py /tmp/mrz-evaluation --synthetic-only
OMP_THREAD_LIMIT=1 .venv/bin/python tests/benchmark.py /tmp/mrz-evaluation/manifest.json \
  --ocrb-dir "$HOME/Library/Caches/mrz-reader/tessdata"
```

---

## Dependencies & Licensing Note

Core runtime libraries (`fastmrz`, `opencv-python`, `pytesseract`, `numpy`, `Pillow`, `tessdata_ocrb`) use permissive licenses (Apache-2.0 / BSD / MIT). **PyMuPDF** is dual-licensed under **GNU AGPL-3.0** or an Artifex Commercial License, and **pillow-heif** wraps LGPL-3.0 `libheif`.
