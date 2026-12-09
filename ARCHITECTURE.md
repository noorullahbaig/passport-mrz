# Local MRZ Extraction Architecture

The production application extracts the exact TD3 MRZ name, upright MRZ crop, and 1-based PDF page number from single-document passport submissions using a single-pass **Streamlined FastMRZ + Targeted OCR-B Confirmation** architecture.

## Request Flow

1. **Input decoding & validation (`pipeline.py`):** Enforces `40 MiB` max file size, `100` max PDF pages, `64 MP` max decoded image size, `24 MP` max rendered page pixels, and `30 s` processing deadline. Rejects encrypted PDFs, truncated/corrupt PDFs, and hard stream decode errors while allowing benign xref-offset repairs and partial flate warnings when pages render intact.
2. **Pixel-bounded discovery (`render_discovery`):** Renders each page once at `~2000 px` on the long side without upscaling, skipping blank pages.
3. **FastMRZ localization & neural CTC (`fast_mrz.py`):** Runs `find_candidates` + `refine_candidate` + `Recognizer` (`mrz_rec.onnx`). Retries `alternate` (`iso=True, smear=9`) geometry when primary proposals are empty, have unresolved regions, or fail edge/confirmation checks.
4. **Targeted OCR-B verification (`FastReader._confirm`):** Warps the `300 DPI` source crop using the detected reading direction and confirms both the name and checksum-supported TD3 identity with Tesseract `ocrb` (`1.0×` and `0.85×` raw grayscale first; conditional Gaussian background normalization, CLAHE, Otsu, and `0.70×` retries only when raw fails).
5. **Candidate isolation & ambiguity checks:** Individual crop errors do not erase previously confirmed readings. All pages are scanned before returning `ok` so multiple distinct passports or unresolved credible passport candidates return `review` (`ambiguous`), and deadline expiration before full page coverage returns `review` (`incomplete_search`).
