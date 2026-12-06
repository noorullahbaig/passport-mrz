# Local MRZ extraction architecture

The common input is a clear biodata scan, either on its own or on any page of a passport PDF. The output is the MRZ crop, the literal TD3 name, and the PDF page number when available. A result goes to review when there is conflicting or incomplete evidence.

## Diagnosis

The original error covered every Tesseract runtime failure. A single subprocess had at most eight seconds, and its failure stopped the whole document. The failing passport was unavailable for this investigation, so the particular invocation and its cause are unknown.

The original search proposes candidates from full-page views and 16 overlapping recovery windows on each nonblank page. Every candidate can trigger Tesseract in both orientations at several scales. The ordinary Latvian specimen launched 60 Tesseract processes in 4.93 seconds. The five-page AEC document launched 660 in 81.76 seconds, spending 73.40 seconds in OCR. Turning on the existing DOCSAID detector adds inference to these views. It only localizes the MRZ. In the previous full-document benchmark it raised recall from 13/19 to 17/19 labelled regions, while median latency went from 4.69 to 13.93 seconds, with the same two exact names.

## Alternatives tested

| Approach | Local result | Decision |
| --- | --- | --- |
| FastMRZ 3.1.1 standalone | 10/10 ordinary PDFs exact, median 0.74 s. On the mixed 22-PDF set it returned 13 exact names and four wrong or otherwise ineligible outputs. | Use its geometry proposals and raw neural character reads. Keep our own PDF handling, TD3 parsing, and rejection rules. |
| DOCSAID raw recognition | On 16 pre-cropped inputs, 12 exact, three wrong, one no-read. Median 0.45 s for recognition alone. | Keep its established detector opt-in. Raw neural text needs corroboration. |
| Persistent Tesseract via tesserocr | On those same crops, 11 exact, zero wrong. Recognition median 0.65 s versus 0.85 s for the existing CLI path. | Candidate for a future isolated worker. The gain is smaller than reducing OCR calls, and native calls require process isolation to retain a hard timeout. |
| FastMRZ raw proposal plus independent OCR-B | The prototype confirmed four ordinary inputs in 0.39–0.77 s and seven mixed-set inputs, with no wrong names. The remaining inputs fell through to the existing path. | Use this as the primary path and preserve the existing OCR-B fallback within a bounded budget. |

## Request flow

1. Decode the upload in memory and apply the existing PDF, image, size, and corruption checks.
2. Examine every available page for two-line MRZ proposals. Use FastMRZ's neural character model for raw observations and retain source-space geometry. Accept a fast result only with a checksum-supported TD3 identity, independent OCR-B agreement on the name and identity, and no other credible unresolved passport candidate.
3. Run the existing multi-view search for documents that the fast path cannot confirm. Treat a per-crop timeout as incomplete evidence and continue within the document budget. Keep one extraction active at a time. If the search reaches its budget, return a clear review or processing result without a name.
4. Serve the crop from the source image and retain the PDF page marker. Neither an OCR repair nor a change to a name character can create a successful reading.

## TD3 second-line field checks

The second line's identity and expiry check digits, plus the composite check digit, drive the `strong`/identity evidence that feeds crop voting and acceptance. The second line now also validates the ICAO Doc 9303 optional-data check digit (0-based index 42, computed over the optional-data field at indices 28 to 42) as a third discrete field-level state: passed, failed, or not-applicable. The state is not-applicable when the optional-data field is all filler (no alphanumeric character), because its check digit is then legitimately a filler character rather than a mismatch; it is passed when the field has alphanumerics and the digit matches, and failed when it has alphanumerics and the digit does not match.

This state is diagnostic evidence only. It is deliberately excluded from the `strong` decision and does not change acceptance: a reading that was accepted or rejected before stays accepted or rejected, and the `second_line_evidence()` return contract (the `(identity, strong)` pair unpacked by every call site) is unchanged. The ICAO specimen's optional-data field (`ZE184226B<<<<<`, check digit `1`) reports passed and remains strong and accepted exactly as before.

The primary use case is now tested first with a separate clear-scan suite. The stress suite keeps rotated and corrupt inputs, different MRZ geometries, visas, and multiple passports. Compare coverage, wrong successes, latency, and candidate count before raising or removing any search budget.

## Integrated profile results

| Local suite | Exact names, standard → fast | Incorrect successes | Median, standard → fast | p95, standard → fast |
| --- | --- | --- | --- | --- |
| Ordinary biodata scans and booklets | 10/10 → 10/10 | 0 → 0 | 5.00 s → 3.42 s | 8.20 s → 5.70 s |
| 22 mixed PDFs, 16 eligible for extraction | 5/16 → 8/16 | 0 → 0 | 3.91 s → 2.95 s | 7.58 s → 6.66 s |

The ordinary suite includes standalone pages and booklets with the biodata page at positions 1 through 3. Four ordinary inputs completed through the corroborated neural path. The slowest mixed-set PDF improved from 79.71 to 18.55 seconds and reached the fallback crop limit with a review result. The fast benchmark's candidate and polygon metrics instrument the fallback only. The live server returned the exact name and an image for a JPEG and a booklet with biodata on page 3, and withheld the name for a two-passport document.

The mixed suite is small and includes public specimens and generated cases. It does not establish accuracy for the user's passport scans.

## Quick default

The earlier profile still invoked the expensive search automatically. Six ordinary fixtures paid that cost. Four needed a second geometry proposal because the first neural reading had an unreadable identity. In the other two, refinement expanded a good candidate beyond the scan edge. The quick path now retries geometry only for an unresolved region, keeps the original geometry when refinement crosses the image edge, and retries OCR-B at a second scale only when the initial result is incomplete. It uses the same agreement check and sends genuine disagreement to review.

The quick endpoint checks a three-second processing budget and returns a review without a name if it cannot complete a verified reading. The browser offers the existing deeper search as a separate action. This keeps the latency of a hard document out of the normal path while retaining a way to check it.

| Suite | Exact names | Incorrect successes | Median | p95 | Slowest |
| --- | --- | --- | --- | --- | --- |
| 10 ordinary scans | 10/10 | 0 | 0.47 s | 0.57 s | 0.60 s |
| 22 mixed PDFs, 16 eligible | 6/16 | 0 | 0.28 s | 0.70 s | 0.73 s |

The quick mixed run returned 14 review results and rejected the corrupted and encrypted inputs. Running the deeper search on those 14 review results recovered three additional exact names with zero incorrect successes. Its slowest input reached the fallback crop limit and returned review after 17.92 seconds. These measurements cover local extraction after upload on the same specimen-based suite. Chrome also verified JPEG and PDFs with the exact source page, plus the separate deeper search on a two-passport PDF.

The alternate geometry check now also runs when the first search yields no plausible proposal on a page. This fixed a real ten-page scan with the MRZ sideways on page 2. The two local recognizers agreed on the printed name order and document identity. Two repeat HTTP tests on that scan took 1.25 and 1.37 seconds. After the change, the ordinary suite remained at 10/10 exact names with a median of 0.52 seconds, and the mixed quick suite improved from 6/16 to 7/16 exact names. Neither suite recorded an incorrect success.

The recognizer's text direction now controls the perspective transform of the returned MRZ. Previously, sorting a sideways rectangle's corners could turn the crop upside down before OCR-B even when the neural read was correct. Quarter-turn tests cover both rotation of the raster pixels and PDF page rotation metadata. A live retest of the supplied PDF returned the exact name on page 2 in 1.61 seconds. The ordinary and mixed suites retained their exact-name counts after this change.

Run an end-to-end timing comparison with the same set and OCR-B data:

```bash
OMP_THREAD_LIMIT=1 .venv/bin/python tests/benchmark.py /path/to/manifest.json --ocrb-dir "$HOME/Library/Caches/mrz-reader/tessdata"
OMP_THREAD_LIMIT=1 .venv/bin/python tests/benchmark.py /path/to/manifest.json --ocrb-dir "$HOME/Library/Caches/mrz-reader/tessdata" --fast --quick
```

## Sources

- [FastMRZ 3.x source and architecture](https://github.com/sivakumar-mahalingam/fastmrz)
- [DOCSAID model and hand-timed inference benchmarks](https://docsaid.org/en/models/mrzscanner)
- [Tesseract native API examples](https://github.com/tesseract-ocr/tessdoc/blob/main/APIExample.md)
- [ONNX Runtime CPU thread settings](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [Apple Vision recognition controls](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)
- [ICAO Doc 9303 TD3 formats](https://www.icao.int/publications/doc-series/doc-9303)
