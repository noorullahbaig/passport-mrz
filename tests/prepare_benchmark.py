"""Build a local benchmark suite from public specimens and synthetic PDFs."""

import argparse
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_pipeline import A, B, EXPECTED, OTHER_A, OTHER_B, fixture, same_page
import cv2
import numpy as np
import pymupdf as fitz


def _render_dpi(page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


AEC_PDF = ('https://aec.gov.au/about_aec/cea-notices/files/2021/'
           'approved-form-producing-alternative-witness-statements-instrument.pdf')
DLC_ZIP = 'https://zenodo.org/api/records/7467028/files/or.zip/content'

# Vertices were annotated on the printed MRZ lines, in fractions of the source image.
DLC_LABELS = [
    ('aze_passport', '00.or0002', 'ABDULLAYEV DIL', [(0.14824, 0.67175), (0.88870, 0.65775), (0.89202, 0.69135), (0.14824, 0.70909)]),
    ('aze_passport', '01.or0001', 'ABRAMOV ADNAN', [(0.17185, 0.46600), (0.75325, 0.46216), (0.75325, 0.48903), (0.17185, 0.49350)]),
    ('aze_passport', '02.or0001', 'AGALAROV AFIQ', [(0.23827, 0.62171), (0.85345, 0.61543), (0.85717, 0.64195), (0.24075, 0.65242)]),
    ('grc_passport', '00.or0001', 'PAPAGO GABRIEL', [(0.37945, 0.60925), (0.86443, 0.60983), (0.86443, 0.63540), (0.37945, 0.63599)]),
    ('grc_passport', '00.or0003', 'PAPAGO GABRIEL', [(0.14530, 0.63751), (0.72715, 0.63576), (0.72818, 0.66668), (0.14426, 0.66784)]),
    ('grc_passport', '00.or0004', None, [(0.14965, 0.65164), (0.78399, 0.63827), (0.78399, 0.66970), (0.14965, 0.68575)]),
    ('lva_passport', '00.or0001', 'ALKSNIS AINARS', [(0.06710, 0.53729), (0.82154, 0.53563), (0.82154, 0.57387), (0.06710, 0.57553)]),
    ('lva_passport', '00.or0002', 'ALKSNIS AINARS', [(0.09751, 0.63188), (0.89140, 0.62245), (0.89140, 0.66233), (0.09493, 0.67320)]),
    ('lva_passport', '01.or0002', 'APINIS AIVARS', [(0.07898, 0.45732), (0.90532, 0.48158), (0.90532, 0.52265), (0.07566, 0.50212)]),
    ('srb_passport', '00.or0002', 'VELIMIROVIC KRSTO', [(0.11233, 0.56496), (0.90849, 0.56363), (0.90849, 0.60696), (0.11233, 0.60829)]),
    ('srb_passport', '01.or0001', 'POPADIC PRIBISLAV', [(0.17435, 0.53341), (0.65910, 0.50401), (0.66672, 0.52974), (0.17979, 0.55914)]),
    ('srb_passport', '01.or0003', 'POPADIC PRIBISLAV', [(0.14254, 0.57755), (0.79363, 0.57185), (0.79363, 0.60687), (0.14109, 0.61420)]),
]


def zone(page, quad, name=None):
    result = {'page': page, 'quad': quad}
    if name:
        result['name'] = name
    return result


def ensure_capture_frames(directory, captures):
    from remotezip import RemoteZip

    missing = [(doc, clip) for doc, clip in captures if not (directory / f'{doc}-{clip}.jpg').exists()]
    if missing:
        # HTTP range requests fetch the labelled frames from the published ZIP.
        with RemoteZip(DLC_ZIP, initial_buffer_size=262144, timeout=30) as archive:
            for doc, clip in missing:
                entry = f'or/clips/images/{doc}/{clip}/000025.jpg'
                (directory / f'{doc}-{clip}.jpg').write_bytes(archive.read(entry))


def specimen_cases(directory):
    aec = directory / 'aec.pdf'
    if not aec.exists():
        with urlopen(AEC_PDF, timeout=30) as response:
            aec.write_bytes(response.read())
    name = 'CITIZEN JANE'
    quad = [(114 / 596, 280 / 842), (405 / 596, 280 / 842),
            (405 / 596, 302 / 842), (114 / 596, 302 / 842)]
    yield {'id': 'aec-multipage-specimen', 'pdf': aec.name, 'name': name,
           'zones': [zone(5, quad, name)]}

    ensure_capture_frames(directory, [(doc, clip) for doc, clip, *_ in DLC_LABELS])
    for doc, clip, name, quad in DLC_LABELS:
        stem = f'{doc}-{clip}'
        photo = directory / f'{stem}.jpg'
        pixmap = fitz.Pixmap(str(photo))
        filename = f'{stem}.pdf'
        with fitz.open() as pdf:
            pdf.new_page(width=595, height=842)
            page = pdf.new_page(width=550, height=550 * pixmap.height / pixmap.width)
            page.insert_image(page.rect, filename=str(photo))
            (directory / filename).write_bytes(pdf.tobytes())
        yield {'id': stem, 'pdf': filename, 'name': name, 'zones': [zone(2, quad, name)]}


def printed_zone(y, size=15, page=2, name=EXPECTED):
    left, right = 90 / 595, (90 + 44 * size * .6) / 595
    top, bottom = (y - .66 * size) / 842, (y + 1.24 * size) / 842
    return zone(page, [(left, top), (right, top), (right, bottom), (left, bottom)], name)


def perspective_case():
    with fitz.open(stream=fixture(), filetype='pdf') as source:
        pixels = _render_dpi(source[1], 144)
    h, w = pixels.shape[:2]
    bounds = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    warp = cv2.getPerspectiveTransform(bounds, np.float32([[24, 62], [w-50, 26],
                                                          [w-100, h-60], [70, h-30]]))
    distorted = cv2.warpPerspective(pixels, warp, (w, h), borderValue=(245, 245, 245))
    encoded, png = cv2.imencode('.png', distorted)
    if not encoded:
        raise RuntimeError('Could not prepare the perspective test image.')
    quad = np.float32(printed_zone(500)['quad']) * np.float32([w, h])
    quad = cv2.perspectiveTransform(quad[None], warp)[0] / [w, h]
    with fitz.open() as pdf:
        cover = pdf.new_page(width=595, height=842)
        cover.insert_text((110, 130), 'PASSPORT SPECIMEN', fontsize=30)
        cover.draw_circle((180, 500), 46, color=(.4, .15, .2), width=3)
        page = pdf.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=png.tobytes())
        return pdf.tobytes(), zone(2, quad.tolist(), EXPECTED)


def synthetic_cases(directory):
    def save(stem, data, expected=None, zones=()):
        filename = f'synthetic-{stem}.pdf'
        (directory / filename).write_bytes(data)
        return {'id': f'synthetic-{stem}', 'pdf': filename, 'name': expected, 'zones': list(zones)}

    yield save('upright', fixture(), EXPECTED, [printed_zone(500)])
    yield save('small', fixture('small'), EXPECTED, [printed_zone(500, 9)])
    rotated = [(1-y, x) for x, y in printed_zone(500)['quad']]
    yield save('rotation', fixture('rotated'), EXPECTED, [zone(2, rotated, EXPECTED)])
    yield save('distinct-same-page', same_page((A, B), (OTHER_A, OTHER_B)), zones=[
        printed_zone(215, page=1), printed_zone(500, page=1, name='EXAMPLE JANE')])
    yield save('visa-only', same_page(('V' + A[1:], B)))
    yield save('empty', fixture('empty'))
    yield save('corrupt', fixture()[:-80])
    yield save('locked', fixture('locked'))
    data, annotation = perspective_case()
    yield save('perspective-with-cover', data, EXPECTED, [annotation])


def ordinary_scans(directory, synthetic_only):
    """Generate biodata-only PDFs and booklets with the same raster on different pages."""
    def scan_cases(stem, image, annotation, locations, page_points):
        encoded, png = cv2.imencode('.png', image)
        if not encoded:
            raise RuntimeError('Could not prepare the ordinary scan.')
        for page_no, page_count in locations:
            layout = 'single' if page_count == 1 else f'booklet-page-{page_no}'
            identifier = f'ordinary-{stem}-{layout}'
            filename = f'{identifier}.pdf'
            with fitz.open() as doc:
                for index in range(1, page_count + 1):
                    if index == page_no:
                        page = doc.new_page(width=page_points[0], height=page_points[1])
                        page.insert_image(page.rect, stream=png.tobytes())
                    else:
                        page = doc.new_page(width=595, height=842)
                        if index == 1:
                            page.insert_text((165, 250), 'PASSPORT', fontname='hebo', fontsize=32)
                        else:
                            page.draw_circle((170, 240), 48, color=(.25, .30, .45), width=2)
                            page.insert_text((150, 245), 'ENTRY', fontsize=12)
                (directory / filename).write_bytes(doc.tobytes())
            yield {'id': identifier, 'pdf': filename, 'name': annotation['name'],
                   'zones': [zone(page_no, annotation['quad'], annotation['name'])]}

    with fitz.open(stream=fixture(), filetype='pdf') as source:
        rgb = _render_dpi(source[1], 300)
    raster = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    yield from scan_cases('generated', raster, printed_zone(500),
                          [(1, 1), (1, 4), (2, 4), (3, 4)], (595, 842))
    if synthetic_only:
        return

    # Outer passport corners measured on a 540 × 960 view of each public frame.
    specimen_corners = {
        ('lva_passport', '00.or0001'): (2, [(31, 275), (450, 273), (465, 572), (17, 572)]),
        ('srb_passport', '00.or0002'): (3, [(58, 309), (490, 300), (504, 604), (45, 604)]),
        ('grc_passport', '00.or0001'): (1, [(198, 432), (468, 429), (477, 626), (195, 626)]),
    }
    ensure_capture_frames(directory, specimen_corners)
    for document, clip, name, mrz in DLC_LABELS:
        metadata = specimen_corners.get((document, clip))
        if metadata is None:
            continue
        page_no, corners = metadata
        image = cv2.imread(str(directory / f'{document}-{clip}.jpg'))
        if image is None:
            raise RuntimeError('Could not load a labelled capture frame.')
        height, width = image.shape[:2]
        pixels = np.float32([width, height])
        source = np.float32(corners) / np.float32([540, 960]) * pixels
        output_size = (1250, 880)
        w, h = output_size
        bounds = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        matrix = cv2.getPerspectiveTransform(source, bounds)
        scan = cv2.warpPerspective(image, matrix, output_size, flags=cv2.INTER_CUBIC)
        normalized = cv2.perspectiveTransform((np.float32(mrz) * pixels)[None], matrix)[0] / [w, h]
        annotation = zone(1, normalized.tolist(), name)
        yield from scan_cases(document, scan, annotation, [(1, 1), (page_no, 4)], (354, 249))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--synthetic-only', action='store_true')
    parser.add_argument('--ordinary-scans', action='store_true')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.ordinary_scans:
        cases = list(ordinary_scans(args.directory, args.synthetic_only))
        manifest = args.directory / 'ordinary-scans.json'
    else:
        cases = [] if args.synthetic_only else list(specimen_cases(args.directory))
        cases.extend(synthetic_cases(args.directory))
        manifest = args.directory / 'manifest.json'
    manifest.write_text(json.dumps(cases, indent=2))
    print(manifest)


if __name__ == '__main__':
    main()
