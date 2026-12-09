"""Run the production FastMRZ + OCR-B pipeline against a local evaluation manifest.

Outputs strictly anonymous metrics (by case ID only); never prints names, MRZ text, or image data.
"""

import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pipeline
from fast_mrz import FastReader


def decode_data_url_png(data_url: str) -> np.ndarray | None:
    if not data_url or not data_url.startswith('data:image/png;base64,'):
        return None
    raw = base64.b64decode(data_url.split(',', 1)[1])
    arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _line_count(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    projection = (binary > 0).mean(axis=1)
    active = projection > max(0.025, projection.max() * 0.18)
    transitions = np.diff(np.r_[False, active, False].astype(int))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return int(np.count_nonzero(ends - starts >= max(2, gray.shape[0] * 0.09)))


def inspect_returned_crop(data_url: str, ocrb_dir: str | Path) -> dict:
    """Programmatically verify whether a returned MRZ crop is upright and complete (no PII output)."""
    rgb = decode_data_url_png(data_url)
    if rgb is None:
        return {'present': False, 'two_lines': False, 'upright_0deg': False, 'complete_44chars': False}
    h, w = rgb.shape[:2]
    rows = _line_count(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = max(1.0, min(3.0, 120.0 / max(1, h)))
    base = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    sigma = max(15.0, base.shape[0] * 0.15)
    bg = cv2.GaussianBlur(base, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg_norm = np.clip(base.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 225.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(base)
    _, otsu = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    candidates = [
        base,
        cv2.resize(gray, None, fx=scale * 0.85, fy=scale * 0.85, interpolation=cv2.INTER_CUBIC),
        bg_norm,
        clahe,
        otsu,
        cv2.resize(gray, None, fx=scale * 0.70, fy=scale * 0.70, interpolation=cv2.INTER_CUBIC),
    ]

    upright_valid = False
    full_length_lines = False
    for img in candidates:
        try:
            txt = pipeline.ocr_text(img, time.monotonic() + 3.0, str(ocrb_dir), max_seconds=2.0)
        except Exception:
            continue
        lines = pipeline.compact_lines(txt.splitlines())
        pairs = list(pipeline.passport_pairs(lines))
        if any(p[2] is not None for p in pairs):
            upright_valid = True
            for l1, l2 in zip(lines, lines[1:]):
                if pipeline.read_name_line(l1) and pipeline.second_line_evidence(l2):
                    if 43 <= len(l1) <= 45 and len(l2) == 44:
                        full_length_lines = True
            if full_length_lines:
                break
    return {
        'present': True,
        'crop_w': int(w),
        'crop_h': int(h),
        'detected_rows': rows,
        'two_lines': rows == 2,
        'upright_0deg': upright_valid,
        'complete_44chars': bool(upright_valid and full_length_lines and rows >= 2),
    }


def warmup_models(fast: FastReader, ocrb_dir: str | Path):
    """Warm up ONNX/DNN and Tesseract caches before measuring document latencies."""
    import pymupdf as fitz
    a = 'P<UTOERIKSSON<<ANNA<MARIA'.ljust(44, '<')
    b = 'L898902C36UTO7408122F1204159ZE184226B<<<<<10'
    with fitz.open() as doc:
        p = doc.new_page(width=595, height=842)
        p.insert_text((90, 500), a, fontname='cour', fontsize=15)
        p.insert_text((90, 518), b, fontname='cour', fontsize=15)
        pix = p.get_pixmap(dpi=220).tobytes('png')
    with fitz.open() as raster_doc:
        rp = raster_doc.new_page(width=595, height=842)
        rp.insert_image(rp.rect, stream=pix)
        sample = raster_doc.tobytes()
    cfg = pipeline.Config(ocrb_dir=str(ocrb_dir), max_seconds=10)
    try:
        pipeline.extract(sample, fast, cfg)
    except Exception:
        pass


def evaluate(manifest_path: Path, ocrb_dir: Path, *, max_seconds: int | None = None, repeats: int = 1, save_private_outputs: Path | None = None):
    cfg = pipeline.Config(
        ocrb_dir=str(ocrb_dir),
        **({'max_seconds': max_seconds} if max_seconds is not None else {}),
    )
    t_init0 = time.perf_counter()
    fast = FastReader()
    init_sec = time.perf_counter() - t_init0

    t_warm0 = time.perf_counter()
    warmup_models(fast, ocrb_dir)
    warmup_sec = time.perf_counter() - t_warm0

    totals = Counter()
    case_results = []
    elapsed = []
    private_outputs = {}

    manifest_cases = json.loads(manifest_path.read_text())
    for case in manifest_cases:
        rel_file = case.get('file') or case['pdf']
        data = (manifest_path.parent / rel_file).read_bytes()

        run_durations = []
        final_result = None
        for rep in range(max(1, repeats)):
            t0 = time.perf_counter()
            try:
                res = pipeline.extract(data, fast, cfg)
            except pipeline.InputError as exc:
                res = {'status': 'input_error', 'reason': 'input_error', 'name': None, 'image': None, 'message': str(exc)}
            except pipeline.ProcessingError as exc:
                res = {'status': 'processing_error', 'reason': 'processing_error', 'name': None, 'image': None, 'message': str(exc)}
            run_durations.append(time.perf_counter() - t0)
            if rep == 0:
                final_result = res

        med_sec = float(np.median(run_durations))
        elapsed.append(med_sec)

        status = final_result['status']
        reason = final_result.get('reason')
        is_verified = bool(case.get('verified', False))
        expected_name = case.get('name')
        expected_page = case.get('expected_page')
        expected_outcome = case.get('expected_outcome')

        totals['documents'] += 1
        totals[f'doc_{status}'] += 1
        if reason:
            totals[f'reason_{reason}'] += 1

        if is_verified:
            totals['verified_cases'] += 1
            if expected_name is not None:
                totals['verified_eligible_passports'] += 1
                exact = status == 'ok' and final_result.get('name') == expected_name
                totals['verified_exact_names'] += int(exact)
                totals['incorrect_accepted_names'] += int(status == 'ok' and not exact)
                if expected_page is not None and status == 'ok':
                    totals['correct_source_pages'] += int(final_result.get('page', 1) == expected_page)
            else:
                exact = status == (expected_outcome or status)
                totals['verified_non_passports'] += 1
                totals['verified_non_passports_rejected'] += int(status != 'ok')
                totals['incorrect_accepted_names'] += int(status == 'ok')
        else:
            exact = None
            totals['unverified_cases'] += 1

        crop_quality = None
        if status == 'ok' and final_result.get('image'):
            crop_quality = inspect_returned_crop(final_result['image'], ocrb_dir)
            totals['returned_ok_crops'] += 1
            totals['complete_upright_crops'] += int(crop_quality['complete_44chars'])
            totals['upright_crops'] += int(crop_quality['upright_0deg'])

        if save_private_outputs is not None:
            private_outputs[case['id']] = {
                'status': status,
                'reason': reason,
                'name': final_result.get('name'),
                'page': final_result.get('page', 1 if status == 'ok' else None),
            }

        case_results.append({
            'id': case['id'],
            'status': status,
            'reason': reason,
            'returned_page': final_result.get('page'),
            'verified': is_verified,
            'exact': exact,
            'seconds': round(med_sec, 4),
            'crop_quality': crop_quality,
        })

    if save_private_outputs is not None:
        save_private_outputs.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(save_private_outputs.parent, 0o700)
        save_private_outputs.write_text(json.dumps(private_outputs, indent=2))
        os.chmod(save_private_outputs, 0o600)

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 ** 2 if sys.platform == 'darwin' else 1024)

    return {
        'documents': len(case_results),
        'engine': 'FastMRZ + OCR-B',
        'limits': {
            'discovery_long_side_px': cfg.discovery_long_side,
            'crop_dpi': cfg.crop_dpi,
            'max_pages': cfg.max_pages,
            'max_bytes': cfg.max_bytes,
            'max_pixels': cfg.max_pixels,
            'max_image_pixels': cfg.max_image_pixels,
            'max_seconds': cfg.max_seconds,
        },
        'initialization': {
            'fast_reader_init_seconds': round(init_sec, 4),
            'warmup_seconds': round(warmup_sec, 4),
        },
        'repeats': repeats,
        'totals': dict(totals),
        'median_seconds': round(float(np.median(elapsed)), 4) if elapsed else 0.0,
        'p95_seconds': round(float(np.percentile(elapsed, 95)), 4) if elapsed else 0.0,
        'max_seconds_observed': round(float(max(elapsed)), 4) if elapsed else 0.0,
        'total_wall_seconds': round(float(sum(elapsed)), 4),
        'peak_python_rss_mib': round(peak_mib, 1),
        'cases': case_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--ocrb-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--save-private-outputs', type=Path, default=None)
    args = parser.parse_args()

    report = evaluate(
        args.manifest, args.ocrb_dir,
        max_seconds=args.max_seconds,
        repeats=args.repeats,
        save_private_outputs=args.save_private_outputs,
    )
    rendered = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered)
    print(rendered)


if __name__ == '__main__':
    main()
