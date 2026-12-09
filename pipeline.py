"""Local TD3 MRZ extraction, rectification, and OCR-B verification. No persistent document storage."""
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import base64
import re
import shutil
import shlex
import time

import cv2
import numpy as np
import pymupdf as fitz
import pytesseract
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener(thumbnails=False)
IMAGE_FORMATS = ('JPEG', 'PNG', 'WEBP', 'TIFF', 'BMP', 'GIF', 'HEIF')


@dataclass(frozen=True)
class Config:
    discovery_long_side: int = 2000
    crop_dpi: int = 300
    max_pages: int = 100
    max_pixels: int = 24_000_000
    max_bytes: int = 40 * 1024 * 1024
    max_seconds: int = 30
    ocrb_dir: str | None = None
    max_image_pixels: int = 64_000_000


@dataclass
class Reading:
    name: str
    encoded: str
    crop: np.ndarray
    page: int
    # Internal only: discriminate multiple passports without returning their numbers.
    identity: str
    strong: bool


class InputError(Exception):
    pass


class ProcessingError(Exception):
    pass


class AmbiguousMRZ(Exception):
    pass


def has_detail(image: np.ndarray) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    darkest, lightest, _, _ = cv2.minMaxLoc(gray)
    return lightest - darkest >= 12


def _render_pdf_page(page, scale: float) -> np.ndarray:
    fitz.TOOLS.reset_mupdf_warnings()
    display_errors = fitz.TOOLS.mupdf_display_errors()
    fitz.TOOLS.mupdf_display_errors(False)
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
    finally:
        fitz.TOOLS.mupdf_display_errors(display_errors)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    diagnostics = fitz.TOOLS.mupdf_warnings().lower()
    if re.search(r'zlib error|read error|cannot decode|syntax error', diagnostics):
        raise InputError('This PDF is damaged. Submit a complete copy.')
    if re.search(r'premature end|truncated', diagnostics) and not has_detail(rgb):
        raise InputError('This PDF is damaged. Submit a complete copy.')
    return rgb


def render_discovery(page, cfg: Config) -> np.ndarray:
    """Render a PDF page or image once, bounded to ~2000 px on the long side without upscaling."""
    if isinstance(page, np.ndarray):
        height, width = page.shape[:2]
        long_side = max(height, width, 1)
        if long_side <= cfg.discovery_long_side:
            return page
        scale = cfg.discovery_long_side / long_side
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv2.resize(page, size, interpolation=cv2.INTER_AREA)
    long_pt = max(page.rect.width, page.rect.height, 1.0)
    scale = cfg.discovery_long_side / long_pt
    area = page.rect.width * page.rect.height * (scale ** 2)
    if area > cfg.max_pixels:
        scale *= (cfg.max_pixels / area) ** 0.5
    return _render_pdf_page(page, scale)


def render_highres(page, cfg: Config) -> np.ndarray:
    """Render a PDF page at crop DPI (capped at max_pixels), or return source image."""
    if isinstance(page, np.ndarray):
        return page
    scale = cfg.crop_dpi / 72.0
    area = page.rect.width * page.rect.height * (scale ** 2)
    if area > cfg.max_pixels:
        scale *= (cfg.max_pixels / area) ** 0.5
    return _render_pdf_page(page, scale)


def ordered_quad(q) -> np.ndarray:
    q = np.asarray(q, np.float32).reshape(4, 2)
    if not np.isfinite(q).all():
        raise ValueError('Invalid polygon')
    center = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
    if abs(cv2.contourArea(q)) < 10 or not cv2.isContourConvex(q):
        raise ValueError('Invalid polygon')
    lens = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if lens[0] + lens[2] < lens[1] + lens[3]:
        q = np.roll(q, -1, axis=0)
    if q[1, 0] < q[0, 0]:
        q = np.roll(q, 2, axis=0)
    return q


def warp(image: np.ndarray, q, pad: bool = True, *, reading_direction=None) -> np.ndarray:
    q = ordered_quad(q)
    if reading_direction is not None and np.dot(q[1] - q[0], reading_direction) < 0:
        q = np.roll(q, 2, axis=0)
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if h < 4 or w / h < 2.5 or w / h > 40:
        raise ValueError('Invalid MRZ geometry')
    px, py = (max(6, int(w * 0.025)), max(5, int(h * 0.18))) if pad else (0, 0)
    W, H = int(w) + 2 * px + 1, int(h) + 2 * py + 1
    dest = np.array([[px, py], [px + w, py], [px + w, py + h], [px, py + h]], np.float32)
    return cv2.warpPerspective(
        image, cv2.getPerspectiveTransform(q, dest), (W, H),
        flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255),
    )


def iou(a, b) -> float:
    a = cv2.convexHull(a.astype(np.float32))
    b = cv2.convexHull(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / max(cv2.contourArea(a) + cv2.contourArea(b) - inter, 1e-12)


def same_region(a, b) -> bool:
    area_a = cv2.contourArea(a)
    area_b = cv2.contourArea(b)
    overlap = iou(a, b)
    intersection = overlap * (area_a + area_b) / (1 + overlap)
    return overlap > 0.45 or intersection > 0.85 * min(area_a, area_b)


def checkdigit(s: str) -> str:
    values = lambda c: 0 if c == '<' else int(c) if c.isdigit() else ord(c) - 55
    return str(sum(values(c) * (7, 3, 1)[i % 3] for i, c in enumerate(s)) % 10)


def read_name_line(line: str):
    # Only the count of a substantial trailing filler run may vary.
    core = line.rstrip('<')
    if 40 <= len(line) <= 48 and len(line) - len(core) >= 3 and len(core) <= 41:
        line = core.ljust(44, '<')
    if not re.fullmatch(r'P[A-Z<][A-Z<]{3}[A-Z<]{39}', line):
        return None
    encoded = line[5:].rstrip('<')
    if not encoded or '<<<' in encoded:
        return None
    # Support both `SURNAME<<GIVEN` and ICAO Doc 9303 empty primary identifier `<<GIVEN`.
    if not (encoded[0].isalpha() or (encoded.startswith('<<') and len(encoded) > 2 and encoded[2].isalpha())):
        return None
    return ' '.join(encoded.replace('<', ' ').split()), encoded


def compact_lines(lines) -> list[str]:
    return [re.sub(r'\s+', '', line) for line in lines if line.strip()]


def second_line_evidence(second: str):
    if not re.fullmatch(r'[A-Z0-9<]{44}', second):
        return None
    if (not re.fullmatch(r'[A-Z<]{3}[0-9<]{6}[0-9][MFX<][0-9]{7}', second[10:28])
            or not any(char.isalnum() for char in second[:9])):
        return None
    identity_supported = (
        checkdigit(second[:9]) == second[9]
        and checkdigit(second[13:19]) == second[19]
    )
    identity = second[:9] + second[13:19] if identity_supported else None
    strong = (
        identity_supported
        and checkdigit(second[21:27]) == second[27]
        and checkdigit(second[:10] + second[13:20] + second[21:43]) == second[43]
    )
    return identity, strong


def passport_pairs(lines):
    for first, second in zip(lines, lines[1:]):
        name = read_name_line(first)
        evidence = second_line_evidence(second) if name else None
        if evidence is not None:
            identity, strong = evidence
            yield (*name, first[2:5] + identity if identity else None, strong)


def parse_lines(lines):
    """Parse the name and assess document identity separately from name confidence."""
    return next(passport_pairs(compact_lines(lines)), None)


def ocr_text(image: np.ndarray, deadline: float, ocrb_dir: str | None = None, *, max_seconds: float = 2.0) -> str:
    if time.monotonic() >= deadline:
        raise TimeoutError('Processing deadline reached.')
    image = cv2.copyMakeBorder(image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    options = ('--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
               ' -c load_system_dawg=0 -c load_freq_dawg=0')
    if ocrb_dir:
        options += ' --tessdata-dir ' + shlex.quote(str(ocrb_dir))
    try:
        return pytesseract.image_to_string(
            image, lang='ocrb' if ocrb_dir else 'eng', config=options,
            timeout=max(0.001, min(max_seconds, deadline - time.monotonic())),
        )
    except RuntimeError as exc:
        if str(exc) == 'Tesseract process timeout':
            raise TimeoutError('OCR pass timed out.') from exc
        raise ProcessingError('Tesseract could not read the image. Check the OCR setup.') from exc


def png(image: np.ndarray) -> str:
    ok, data = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ProcessingError('Could not encode MRZ image.')
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def decode_image(data: bytes, cfg: Config) -> np.ndarray:
    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > cfg.max_image_pixels:
                raise InputError('This image is too large to process. Upload a smaller copy.')
            if getattr(source, 'n_frames', 1) != 1:
                raise InputError('Upload a single image. Use a PDF for multiple pages.')
            image = ImageOps.exif_transpose(source)
            if image.width * image.height > cfg.max_pixels:
                scale = (cfg.max_pixels / (image.width * image.height)) ** 0.5
                image.thumbnail((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            if 'A' in image.getbands() or 'transparency' in image.info:
                foreground = image.convert('RGBA')
                image = Image.new('RGB', image.size, 'white')
                image.paste(foreground, mask=foreground.getchannel('A'))
            return np.array(image.convert('RGB'))
    except Image.DecompressionBombError:
        raise InputError('This image is too large to process. Upload a smaller copy.') from None
    except (OSError, ValueError, SyntaxError, EOFError, RuntimeError):
        raise InputError('This file cannot be opened as a PDF or supported image.') from None


def open_input(data: bytes, cfg: Config):
    if not data.startswith(b'%PDF-'):
        try:
            return nullcontext([decode_image(data, cfg)]), False
        except InputError:
            if b'%PDF-' not in data[:1024]:
                raise
    fitz.TOOLS.reset_mupdf_warnings()
    display_errors = fitz.TOOLS.mupdf_display_errors()
    fitz.TOOLS.mupdf_display_errors(False)
    try:
        doc = fitz.open(stream=data, filetype='pdf')
    except (RuntimeError, ValueError):
        raise InputError('This PDF cannot be opened.') from None
    finally:
        fitz.TOOLS.mupdf_display_errors(display_errors)
    open_warnings = fitz.TOOLS.mupdf_warnings().lower()
    if doc.is_repaired and (
        len(doc) == 0 or re.search(r'cannot find startxref|syntax error|unexpected end', open_warnings)
    ):
        doc.close()
        raise InputError('This PDF is damaged. Submit a complete copy.')
    return doc, True


def reading_result(reading: Reading, is_pdf: bool) -> dict:
    result = {'status': 'ok', 'name': reading.name, 'image': png(reading.crop)}
    if is_pdf:
        result['page'] = reading.page + 1
    return result


def ambiguous_result() -> dict:
    return {
        'status': 'review', 'reason': 'ambiguous', 'image': None, 'name': None,
        'message': 'Conflicting or additional passport MRZs found. Submit one passport per file.',
    }


def extract(data: bytes, fast, cfg: Config = Config()) -> dict:
    """Validate and extract the TD3 passport MRZ name and crop in a single continuous pass."""
    if not data or len(data) > cfg.max_bytes:
        raise InputError('Choose a nonempty PDF or image no larger than 40 MiB.')
    deadline = time.monotonic() + cfg.max_seconds
    document, is_pdf = open_input(data, cfg)
    with document as pages:
        if is_pdf:
            if pages.needs_pass or pages.is_encrypted:
                raise InputError('Password-protected PDF. Submit an unlocked copy.')
            if not 1 <= len(pages) <= cfg.max_pages:
                raise InputError('PDF must contain 1 to 100 pages.')
        if not shutil.which('tesseract'):
            raise ProcessingError('Tesseract is not installed. See setup instructions.')
        if not cfg.ocrb_dir or not Path(cfg.ocrb_dir, 'ocrb.traineddata').is_file():
            raise ProcessingError('The OCR-B model file was not found. Check MRZ_OCRB_DIR.')
        if fast is None:
            raise ProcessingError('FastMRZ recognition engine is not initialized.')
        try:
            outcome = fast.read(pages, cfg, deadline)
        except AmbiguousMRZ:
            return ambiguous_result()

    if outcome is None:
        return {
            'status': 'not_found', 'name': None, 'image': None,
            'message': 'No MRZ region found. Check that the full biodata page is included.',
        }
    if outcome == 'incomplete':
        return {
            'status': 'review', 'reason': 'incomplete_search', 'name': None, 'image': None,
            'message': 'Processing time limit reached before all pages could be checked. Upload just the biodata page.',
        }
    if outcome == 'unconfirmed':
        return {
            'status': 'review', 'reason': 'unconfirmed', 'name': None, 'image': None,
            'message': 'A possible MRZ could not be confirmed consistently. Try a clearer scan.',
        }
    return reading_result(outcome, is_pdf)
