"""Generate or update a strictly local, Git-ignored manifest for confidential passport files.

Preserves any existing human-verified ground truth entries when re-run.
Never prints filenames, extracted text, or personal information to stdout.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageOps


def classify_document(rec):
    fmt = rec['format']
    pages = rec.get('pages', 1)
    obs = []
    unusual = []

    if rec['size_bytes'] > 50 * 1024 * 1024:
        obs.append('exceeds_50mb_upload_limit')
    if pages > 100:
        obs.append('exceeds_100_page_limit')
    if rec.get('repaired'):
        obs.append('pdf_opened_in_repaired_mode')

    if fmt != 'PDF':
        info = rec.get('image_info', {})
        w, h = info.get('px_w', 0), info.get('px_h', 0)
        if max(w, h) < 900:
            obs.append('low_resolution_image')
            quality = 'low_resolution'
        elif info.get('lap_var_norm', 100) < 60:
            obs.append('soft_or_compressed_focus')
            quality = 'moderate_soft'
        else:
            quality = 'good'
        if info.get('exif_orientation', 1) != 1:
            unusual.append(f"exif_orientation_{info['exif_orientation']}")
        category = 'single_page_image'
        orient = 'upright_exif_1' if info.get('exif_orientation', 1) == 1 else f"exif_{info['exif_orientation']}"
        return category, orient, quality, obs, unusual

    pinfos = rec.get('page_infos', [])
    rots = sorted({p['pdf_rot'] for p in pinfos})
    if any(r != 0 for r in rots):
        unusual.append(f'pdf_page_rotation_{rots}')
    orient = 'pdf_rot_0' if rots == [0] else f"pdf_rot_{'_'.join(map(str, rots))}"

    p0 = pinfos[0] if pinfos else {}
    max_pt = max(p0.get('pt_w', 0), p0.get('pt_h', 0))
    if max_pt > 1000:
        unusual.append('unscaled_pixel_point_canvas_gt_1000pt')
    elif max_pt > 860:
        unusual.append('oversized_a3_point_canvas')

    dpis = [p['est_dpi'] for p in pinfos if p.get('est_dpi') is not None]
    bilevel_count = sum(1 for p in pinfos if 1 in p.get('bpc', []))
    gray_count = sum(1 for p in pinfos if p.get('color_diff', 10) < 2.0)
    laps = [p['lap_var_120dpi'] for p in pinfos]
    max_px_long = max(
        (max(p['max_img_px']) for p in pinfos if p.get('max_img_px')),
        default=0,
    )

    if bilevel_count > 0:
        obs.append(f'bilevel_1bit_pages_{bilevel_count}')
    if gray_count > 0:
        obs.append(f'grayscale_photocopy_pages_{gray_count}')
    if any(p.get('has_text_layer') for p in pinfos):
        obs.append('contains_pdf_text_layer')

    if max_px_long and max_px_long < 1000:
        quality = 'low_resolution'
        obs.append(f'low_pixel_dimension_{max_px_long}px')
    elif dpis and min(dpis) < 115 and max_pt <= 900:
        quality = 'low_dpi'
        obs.append(f'low_effective_dpi_{min(dpis):.0f}')
    elif bilevel_count >= max(1, pages // 2) or gray_count >= max(1, pages // 2):
        quality = 'photocopy_or_bilevel'
    elif laps and max(laps) < 40:
        quality = 'blurry_or_low_contrast'
        obs.append('low_laplacian_sharpness')
    else:
        quality = 'standard_scan'

    if pages >= 10:
        if bilevel_count >= pages // 3 or gray_count >= pages // 2:
            category = 'multipage_booklet_photocopy'
        else:
            category = 'multipage_booklet_scan'
    elif pages > 1:
        category = 'short_multipage_pdf'
    else:
        white_frac = p0.get('white_frac', 0)
        pt_w, pt_h = p0.get('pt_w', 0), p0.get('pt_h', 0)
        a4_like = 530 <= min(pt_w, pt_h) <= 620 and 780 <= max(pt_w, pt_h) <= 860
        if a4_like and white_frac >= 0.35:
            category = 'single_page_a4_sheet_scan'
        elif p0.get('dark_border_frac', 0) >= 0.10 or not a4_like:
            category = 'single_page_cropped_or_photo_pdf'
        else:
            category = 'single_page_full_bleed_pdf'

    return category, orient, quality, obs, unusual


def inspect_file(cid, path, manifest_dir):
    data = path.read_bytes()
    rel_from_manifest = os.path.relpath(path, manifest_dir)
    rec = {
        'id': cid,
        'file': rel_from_manifest,
        'pdf': rel_from_manifest,
        'size_bytes': len(data),
        'ext': path.suffix.lower(),
    }
    if data.startswith(b'%PDF-') or rec['ext'] == '.pdf':
        with fitz.open(stream=data, filetype='pdf') as doc:
            rec['format'] = 'PDF'
            rec['encrypted'] = bool(doc.needs_pass or doc.is_encrypted)
            rec['repaired'] = bool(doc.is_repaired)
            rec['pages'] = len(doc)
            pinfos = []
            for pno, page in enumerate(doc, 1):
                rect = page.rect
                imgs = page.get_images(full=True)
                max_img_px = None
                bpc_set = set()
                for im in imgs:
                    w_px, h_px, bpc = im[2], im[3], im[4]
                    bpc_set.add(bpc)
                    if max_img_px is None or (w_px * h_px) > (max_img_px[0] * max_img_px[1]):
                        max_img_px = [w_px, h_px]
                est_dpi = None
                if max_img_px and rect.width > 0 and rect.height > 0:
                    est_dpi = round(max(max_img_px) / (max(rect.width, rect.height) / 72.0), 1)
                scale = 120 / 72.0
                area = rect.width * rect.height * scale * scale
                if area > 12_000_000:
                    scale *= (12_000_000 / area) ** 0.5
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                rg = float(np.mean(np.abs(arr[:, :, 0].astype(np.int16) - arr[:, :, 1].astype(np.int16))))
                rb = float(np.mean(np.abs(arr[:, :, 0].astype(np.int16) - arr[:, :, 2].astype(np.int16))))
                border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
                pinfos.append({
                    'page': pno,
                    'pt_w': round(rect.width, 1),
                    'pt_h': round(rect.height, 1),
                    'pdf_rot': page.rotation,
                    'img_count': len(imgs),
                    'max_img_px': max_img_px,
                    'est_dpi': est_dpi,
                    'bpc': sorted(bpc_set),
                    'has_text_layer': bool(page.get_text('text').strip()),
                    'lap_var_120dpi': round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
                    'color_diff': round(max(rg, rb), 2),
                    'white_frac': round(float(np.mean(gray > 242)), 3),
                    'dark_border_frac': round(float(np.mean(border < 100)), 3),
                })
            rec['page_infos'] = pinfos
            p0 = pinfos[0] if pinfos else {}
            rec['dimensions'] = {
                'page1_points': [p0.get('pt_w'), p0.get('pt_h')],
                'page1_embedded_px': p0.get('max_img_px'),
            }
    else:
        with Image.open(path) as im:
            rec['format'] = im.format or 'IMAGE'
            rec['pages'] = getattr(im, 'n_frames', 1)
            exif = im.getexif()
            exif_orient = exif.get(274, 1) if exif else 1
            has_cam = bool(exif and any(k in exif for k in (271, 272, 36867, 34853)))
            arr = np.array(ImageOps.exif_transpose(im).convert('RGB'))
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            s = min(1.0, 1400 / max(gray.shape))
            g_small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
            rg = float(np.mean(np.abs(arr[:, :, 0].astype(np.int16) - arr[:, :, 1].astype(np.int16))))
            rb = float(np.mean(np.abs(arr[:, :, 0].astype(np.int16) - arr[:, :, 2].astype(np.int16))))
            border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            rec['image_info'] = {
                'px_w': arr.shape[1],
                'px_h': arr.shape[0],
                'exif_orientation': exif_orient,
                'has_camera_exif': has_cam,
                'lap_var_norm': round(float(cv2.Laplacian(g_small, cv2.CV_64F).var()), 1),
                'color_diff': round(max(rg, rb), 2),
                'white_frac': round(float(np.mean(gray > 242)), 3),
                'dark_border_frac': round(float(np.mean(border < 100)), 3),
            }
            rec['dimensions'] = {'pixels': [arr.shape[1], arr.shape[0]]}

    cat, orient, qual, obs, unusual = classify_document(rec)
    return {
        'id': cid,
        'file': rel_from_manifest,
        'pdf': rel_from_manifest,
        'name': None,
        'expected_page': None,
        'expected_outcome': None,
        'verified': False,
        'submission_category': cat,
        'format': rec['format'],
        'pages': rec['pages'],
        'size_bytes': rec['size_bytes'],
        'dimensions': rec['dimensions'],
        'orientation': orient,
        'scan_quality': qual,
        'unusual_geometry': unusual,
        'quality_observations': obs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('passport data'))
    parser.add_argument('--manifest', type=Path, default=Path('.local-eval/manifest.json'))
    args = parser.parse_args()

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(args.manifest.parent, 0o700)

    existing_by_file = {}
    if args.manifest.exists():
        for entry in json.loads(args.manifest.read_text()):
            existing_by_file[entry.get('file') or entry.get('pdf')] = entry

    files = sorted(
        [p for p in args.data_dir.iterdir() if p.is_file() and not p.name.startswith('.')],
        key=lambda p: (p.name.casefold(), p.name),
    )

    manifest_entries = []
    for idx, path in enumerate(files, 1):
        cid = f'P{idx:03d}'
        entry = inspect_file(cid, path, args.manifest.parent)
        prev = existing_by_file.get(entry['file'])
        if prev and prev.get('verified'):
            entry['name'] = prev.get('name')
            entry['expected_page'] = prev.get('expected_page')
            entry['expected_outcome'] = prev.get('expected_outcome')
            entry['verified'] = True
            if 'verification_notes' in prev:
                entry['verification_notes'] = prev['verification_notes']
        manifest_entries.append(entry)

    args.manifest.write_text(json.dumps(manifest_entries, indent=2))
    os.chmod(args.manifest, 0o600)

    cats = Counter(e['submission_category'] for e in manifest_entries)
    quals = Counter(e['scan_quality'] for e in manifest_entries)
    verified_count = sum(1 for e in manifest_entries if e['verified'])
    print(f'Manifest written: {args.manifest} ({len(manifest_entries)} cases, {verified_count} verified)')
    print('Categories:', dict(cats))
    print('Quality tiers:', dict(quals))


if __name__ == '__main__':
    main()
