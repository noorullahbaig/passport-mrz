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
python app.py
```

If `brew` is unavailable, install Homebrew from https://brew.sh first. Open http://127.0.0.1:8765 in your browser. Keep Terminal open. Stop with Control+C. Subsequent runs: `source .venv/bin/activate && python app.py` (or `./start.command`).

The base app uses OpenCV morphology and Tesseract OCR. It runs without an API key or internet after dependencies are installed.

### Fast local neural profile

Install the pinned FastMRZ package after installing the base requirements. The base environment already provides the OpenCV API it needs. Installing without dependencies avoids installing two packages that both provide the same `cv2` module.

```bash
.venv/bin/python -m pip install --no-deps 'fastmrz==3.1.1'
./start.command
```

With OCR-B installed, the launcher enables the FastMRZ neural profile. **Extract MRZ** scans for candidates and cross-checks a raw neural reading with OCR-B. An extra region supported only by a weak text match gets a bounded OCR-B check. The quick scan checks a three-second processing budget between operations. **Search more** repeats the FastMRZ search with more time before trying wider recovery. This mode allows up to 32 fallback crops and a 45-second processing budget. The footer shows the running server build. Set `MRZ_FAST=0` to use the standard profile. [Architecture and measured alternatives](ARCHITECTURE.md)

### Optional OCR-B profile for ordinary scans

OCR-B is the typeface used in passport MRZs. The optional profile uses a contributed Tesseract model trained on that typeface and keeps the same ambiguity and cropping checks. Start the app with the local traineddata directory and look for `OCR-B` in the footer. [Tesseract contributed models](https://tesseract-ocr.github.io/tessdoc/Data-Files-Contributions) · [Model source](https://github.com/Shreeshrii/tessdata_ocrb/tree/0daabbebc043922effa111711a5804467bf961d4)

```bash
mrz_ocrb_dir="$HOME/Library/Caches/mrz-reader/tessdata"
mkdir -p "$mrz_ocrb_dir"
curl -fL 'https://raw.githubusercontent.com/Shreeshrii/tessdata_ocrb/0daabbebc043922effa111711a5804467bf961d4/ocrb.traineddata' -o "$mrz_ocrb_dir/ocrb.traineddata"
printf '%s  %s\n' 'f4631039e140e674518e8adb39b41751ef62e6338686d5fff6c1c707e591b829' "$mrz_ocrb_dir/ocrb.traineddata" | shasum -a 256 -c - &&
  MRZ_OCRB_DIR="$mrz_ocrb_dir" python app.py
```

The download is a one-time setup step. On subsequent runs, set `MRZ_OCRB_DIR` to that directory when starting the app. For the focused scan benchmark, pass `--ocrb-dir "$mrz_ocrb_dir"` to `tests/benchmark.py`.

### Enable the pretrained neural detector (optional)

The adapter uses DOCSAID MRZScanner's detection-only API and the 20250222 weights. Install the pinned scanner and Capybara versions in the same virtual environment.

```bash
python -m pip install -r requirements-neural.txt
MRZ_NEURAL=1 python app.py
```

The upstream package may download assets on initialization. Start the app and check that the footer says `DOCSAID + OpenCV` before uploading private documents. Initialization and inference failures fall back to OpenCV and update the footer. The SDK returns at most one polygon per view, so the app also searches with OpenCV. The optional detector was run locally on macOS. See [test-results.txt](test-results.txt) for the benchmark.

## Usage

1. Choose or drop a PDF or an image up to 50 MB. Image formats include JPEG, PNG, WebP, HEIC/HEIF, TIFF, BMP, and GIF. Use a PDF for multiple pages, up to 100 pages.
2. Select Extract MRZ.
3. Inspect the cropped MRZ and copy the name. Verify against the crop before recording it in another system.
4. Clear to remove the displayed result and selected file.

`sample-specimen.pdf` is a synthetic two-page test document with a fictional ICAO specimen MRZ on page 2. The standard Tesseract English profile returns `ERIKSSON ANNA MARIA`. The OCR-B profile returns review for this digital fixture. Use the ordinary-scan suite to test OCR-B with raster inputs. The specimen's date is intentionally expired, which does not affect extraction.

## Architecture

- `app.py`: Python standard library HTTP server, localhost only, raw PDF or image upload, static frontend, JSON output. One extraction runs at a time. The server continues to answer page and status requests during extraction. Uploads stay in memory and have size and time limits.
- `pipeline.py`: PDF page rendering, detector adapter, multiscale morphology, rotation/strip fallback, normalized polygons, polygon IoU deduplication, high-resolution rectification, Tesseract recognition, TD3 parsing, per-region OCR evidence and ambiguity checks.
- `static/`: HTML/CSS/JS frontend with upload, status, crop and copy.
- `tests/`: synthetic integration and unit tests.

`Candidate.quad` uses displayed-page coordinates normalized by the page image dimensions. The app maps the quadrilateral to the high-resolution render, expands it for the crop, and rectifies the result. The success payload contains `status`, `name`, and `image` (a PNG data URL). PDF results also include the source `page`. Review responses use `status: review` with a `reason` of `unreadable` or `ambiguous`. They return no name. An unreadable result may include a preview if the pipeline found passport evidence and the readings agree. The crop itself shows the visible MRZ fields. The identity discriminator is used internally.

## Reliability and limitations

- TD3 passports only. The first line must begin with P. The reader preserves MRZ spelling and identifier order. It can normalize the length of a substantial trailing filler run. It checks multiple OCR scales and uses contrast preprocessing when more evidence is needed. These passes use the same OCR engine and can share errors. The second line corroborates structure and identity, and also records the optional-data check digit as a diagnostic state (passed, failed, or not-applicable) that does not change acceptance. The name field has no checksum, and expiry is irrelevant to extraction.
- Search covers full-page views and overlapping strips and tiles on nonblank pages. The reader examines distinct candidate regions and cross-checks materially different crops of the same region. A credible unresolved region beside a readable one triggers review. Repeated pages can succeed when the encoded name and supported identity agree. Detection can still miss obscured or very small regions.
- Image uploads must contain one frame. Large images are downscaled before OCR, and inputs over 64 megapixels are rejected.
- The app rejects encrypted PDFs, PDFs opened in repair mode, and content decoding errors detected during rendering. The processing deadline is checked between operations, and OCR subprocesses have timeouts. Heavy graphics, low contrast, glare, clipping, and projective distortion can reduce coverage or exhaust the processing budget.
- Passport processing stays on the computer. The app does not persist uploads or crops. Tesseract's Python wrapper creates temporary files and normally removes them. Use the server on localhost.
- The public benchmark covers a published passport specimen in a multipage PDF and licensed photographs of mock passport designs. It also includes generated edge cases. See [test-results.txt](test-results.txt) for the measured coverage and the remaining real-document evaluation gap.

## Test

```bash
python -m unittest discover -s tests -v
```

The benchmark prepares an annotated local suite from a published Australian Electoral Commission specimen, selected DLC-2021 capture frames, and synthetic PDFs. Install `remotezip` in the test environment to prepare the public cases. The preparation script uses HTTP ranges to fetch the selected frames. Add `--synthetic-only` to prepare the generated cases alone. [AEC specimen](https://aec.gov.au/about_aec/cea-notices/files/2021/approved-form-producing-alternative-witness-statements-instrument.pdf) · [DLC-2021 captures](https://doi.org/10.5281/zenodo.6466767)

```bash
python -m pip install remotezip
python tests/prepare_benchmark.py /tmp/mrz-evaluation
OMP_THREAD_LIMIT=1 python tests/benchmark.py /tmp/mrz-evaluation/manifest.json
OMP_THREAD_LIMIT=1 python tests/benchmark.py /tmp/mrz-evaluation/manifest.json --full-page-only
OMP_THREAD_LIMIT=1 python tests/benchmark.py /tmp/mrz-evaluation/manifest.json --neural
```

For the usual scanning workflow, prepare the same raster biodata page on its own and inside four-page booklets. The focused suite covers booklet pages 1, 2, and 3, using generated scans and three rectified public specimen captures.

```bash
python tests/prepare_benchmark.py /tmp/mrz-evaluation --ordinary-scans
OMP_THREAD_LIMIT=1 python tests/benchmark.py /tmp/mrz-evaluation/ordinary-scans.json
```

Pass `--pipeline /path/to/baseline/pipeline.py` to benchmark a saved version. For an authorized local suite, supply a JSON manifest with case IDs, local PDF paths, expected MRZ names, and annotated page polygons. Use `null` for the expected name when the document should never succeed. `zones` uses one-based page numbers and four vertices in normalized displayed-page coordinates. Each labelled zone can carry a `name` for the separate crop recognition check. The benchmark outputs counts and statuses by case ID and omits names, other fields, and image data.

References: [ICAO Doc 9303](https://www.icao.int/publications/doc-series/doc-9303) · [DOCSAID MRZScanner](https://github.com/DocsaidLab/MRZScanner) · [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/page.html) · [Tesseract](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
