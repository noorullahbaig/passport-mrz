"""Run one MRZ pipeline configuration against local, labelled evaluation PDFs."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf as fitz


def load_pipeline(path):
    spec = importlib.util.spec_from_file_location('evaluated_pipeline', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def padded_polygon(pipeline, quad):
    quad = pipeline.ordered_quad(quad)
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    width, height = max(sides[::2]), max(sides[1::2])
    if height < 4 or not 2.5 <= width / height <= 40:
        return None
    xpad, ypad = max(6, int(width * .025)), max(5, int(height * .18))
    target = np.float32([[xpad, ypad], [xpad + width, ypad],
                        [xpad + width, ypad + height], [xpad, ypad + height]])
    output_width, output_height = int(width) + 2 * xpad, int(height) + 2 * ypad
    corners = np.float32([[0, 0], [output_width, 0], [output_width, output_height],
                         [0, output_height]])
    return cv2.perspectiveTransform(corners[None], cv2.getPerspectiveTransform(target, quad))[0]

def contains_characters(pipeline, candidate, truth):
    polygon = padded_polygon(pipeline, candidate)
    return polygon is not None and all(
        cv2.pointPolygonTest(polygon, tuple(point), False) >= 0 for point in truth
    )

def localise(pipeline, candidates, zones, page_size):
    truth = [np.float32(zone['quad']) for zone in zones]
    overlaps = [[pipeline.iou(candidate.quad, quad) for candidate in candidates] for quad in truth]
    best_iou = [max(row, default=0) for row in overlaps]
    false_candidates = sum(
        all(row[index] < .5 for row in overlaps) for index in range(len(candidates))
    )
    contained = 0
    for quad, row in zip(truth, overlaps):
        pixels = quad * page_size
        contained += any(
            overlap >= .5 and contains_characters(pipeline, candidate.quad * page_size, pixels)
            for candidate, overlap in zip(candidates, row)
        )
    return best_iou, contained, false_candidates


def evaluate(pipeline, manifest_path, neural, full_page_only, ocrb_dir=None, fast=None, quick=False):
    ocr_options = {'ocrb_dir': str(ocrb_dir)} if ocrb_dir else {}
    profile = {'max_seconds': 45, 'max_ocr_crops': 32} if fast else {}
    if quick:
        profile['max_seconds'] = 3
    config = pipeline.Config(**ocr_options, **profile)
    detector = pipeline.NeuralDetector()
    if neural and detector.model is None:
        raise SystemExit(detector.status)
    original_detect = pipeline.detect_page
    original_warp = pipeline.warp
    original_read_crop = pipeline.read_crop
    original_png = pipeline.png
    totals = Counter()
    case_results = []
    elapsed = []
    all_ious = []

    for case in json.loads(manifest_path.read_text()):
        data = (manifest_path.parent / case['pdf']).read_bytes()
        zones_by_page = {}
        for zone in case.get('zones', []):
            zones_by_page.setdefault(zone['page'] - 1, []).append(zone)
        stats = Counter(expected_pages=len(zones_by_page), expected_regions=len(case.get('zones', [])))
        maximum_ious = []
        page_sizes = {}
        detected_pages = {}
        reading_quads = {}
        output_zone = None
        last_crop_quad = None
        original_fast_read = fast.read if fast else None

        def fast_read(*args):
            reading = original_fast_read(*args)
            stats['fast_success'] += reading is not None
            return reading

        def detect(image, page, adapter, cfg, deadline):
            options = {'include_recovery': False} if full_page_only else {}
            candidates = original_detect(image, page, adapter, cfg, deadline, **options)
            detected_pages[page] = candidates
            return candidates

        def warp(image, quad, pad=True):
            nonlocal last_crop_quad
            crop = original_warp(image, quad, pad)
            if pad:
                last_crop_quad = quad.copy()
            return crop

        def read_crop(crop, page, deadline, signals=None, **options):
            read = original_read_crop(crop, page, deadline, signals, **options)
            if read is not None:
                reading_quads[id(read.crop)] = page, last_crop_quad
            return read

        def png(image):
            nonlocal output_zone
            output_zone = reading_quads.get(id(image))
            return original_png(image)

        if zones_by_page:
            with fitz.open(stream=data, filetype='pdf') as doc:
                for page_index in zones_by_page:
                    height, width = pipeline.render(doc[page_index], config.crop_dpi, config).shape[:2]
                    page_sizes[page_index] = np.float32([width, height])

        start = time.monotonic()
        try:
            with patch.multiple(pipeline, detect_page=detect, warp=warp, read_crop=read_crop, png=png):
                options = {'fast': fast, 'quick': quick} if fast else {}
                if fast:
                    with patch.object(fast, 'read', fast_read):
                        result = pipeline.extract(data, detector, config, **options)
                else:
                    result = pipeline.extract(data, detector, config)
        except pipeline.InputError:
            result = {'status': 'input_error'}
        except pipeline.ProcessingError:
            result = {'status': 'processing_error'}
        elapsed.append(time.monotonic() - start)

        for page, candidates in detected_pages.items():
            zones = zones_by_page.get(page, [])
            if zones:
                ious, contained, false = localise(pipeline, candidates, zones, page_sizes[page])
                maximum_ious.extend(ious)
                stats['page_hits'] += any(overlap >= .5 for overlap in ious)
                stats['region_hits'] += sum(overlap >= .5 for overlap in ious)
                stats['candidate_character_containment'] += contained
                stats['false_candidates'] += false
            else:
                stats['false_candidates'] += len(candidates)

        expected_name = case.get('name')
        status = result['status']
        exact = status == 'ok' and expected_name is not None and result.get('name') == expected_name
        stats['exact_successes'] += exact
        stats['incorrect_successes'] += status == 'ok' and not exact
        stats['eligible_pdfs'] += expected_name is not None
        stats[f'pdf_{status}'] += 1
        if status == 'ok' and output_zone:
            stats['measured_output_crops'] += 1
            page, quad = output_zone
            if page in page_sizes:
                stats['output_character_containment'] += any(
                    contains_characters(pipeline, quad, np.float32(zone['quad']) * page_sizes[page])
                    for zone in zones_by_page[page]
                )

        if zones_by_page:
            with fitz.open(stream=data, filetype='pdf') as doc:
                for page_index, zones in zones_by_page.items():
                    crop_image = pipeline.render(doc[page_index], config.crop_dpi, config)
                    for zone in zones:
                        if 'name' not in zone:
                            continue
                        stats['labelled_crops'] += 1
                        crop = pipeline.warp(crop_image, np.float32(zone['quad']) * page_sizes[page_index])
                        try:
                            read = pipeline.read_crop(crop, page_index, time.monotonic() + 30, **ocr_options)
                        except pipeline.ProcessingError:
                            stats['crop_processing_errors'] += 1
                            continue
                        stats['crop_exact'] += read is not None and read.name == zone['name']
                        stats['crop_incorrect'] += read is not None and read.name != zone['name']
                        stats['crop_no_read'] += read is None
        totals.update(stats)
        all_ious.extend(maximum_ious)
        case_results.append({'id': case['id'], 'status': status, 'reason': result.get('reason'),
                             'exact': exact, 'seconds': round(elapsed[-1], 3), **stats})

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    return {
        'documents': len(case_results), 'detector': detector.status,
        'ocr': 'OCR-B' if ocrb_dir else 'Tesseract English', 'totals': totals,
        'localisation_scope': 'fallback search only' if fast else 'all searched pages',
        'mean_best_polygon_iou': round(float(np.mean(all_ious)), 3) if all_ious else None,
        'median_seconds': round(float(np.median(elapsed)), 3),
        'p95_seconds': round(float(np.percentile(elapsed, 95)), 3),
        'peak_python_rss_mib': round(peak_mib, 1), 'cases': case_results,
    }


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--pipeline', type=Path, default=Path(__file__).resolve().parents[1] / 'pipeline.py')
    parser.add_argument('--neural', action='store_true')
    parser.add_argument('--full-page-only', action='store_true')
    parser.add_argument('--ocrb-dir', type=Path)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    os.environ['MRZ_NEURAL'] = '1' if args.neural else '0'
    fast = None
    if args.quick and not args.fast:
        parser.error('--quick requires --fast')
    if args.fast:
        if not args.ocrb_dir:
            parser.error('--fast requires --ocrb-dir')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from fast_mrz import FastReader
        fast = FastReader()
    print(json.dumps(evaluate(load_pipeline(args.pipeline), args.manifest, args.neural,
                              args.full_page_only, args.ocrb_dir, fast, args.quick),
                     indent=2))


if __name__ == '__main__':
    main()
