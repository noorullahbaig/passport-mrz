"""Local TD3 MRZ detection and name reading. No persistent document storage."""
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import os, re, shlex, shutil, time, base64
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
    discovery_dpi: int = 180
    crop_dpi: int = 300
    max_pages: int = 100
    max_pixels: int = 24_000_000
    max_bytes: int = 50 * 1024 * 1024
    max_seconds: int = 180
    ocrb_dir: str | None = None
    max_image_pixels: int = 64_000_000
    max_ocr_crops: int | None = None

@dataclass
class Candidate:
    page: int
    # Coordinates are fractions of the displayed, PDF-rotation-aware page.
    quad: np.ndarray
    method: str
    score: float

@dataclass
class Reading:
    name: str
    encoded: str
    crop: np.ndarray
    page: int
    # Internal only: discriminate multiple passports without returning their numbers.
    identity: str
    strong: bool

class InputError(Exception): pass
class ProcessingError(Exception): pass
class DeadlineError(ProcessingError): pass
class AmbiguousMRZ(Exception): pass

class NeuralDetector:
    def __init__(self):
        self.model = None
        self.status = 'OpenCV only (neural model not enabled)'
        if os.environ.get('MRZ_NEURAL', '0') != '1': return
        try:
            from mrzscanner import MRZScanner, ModelType
            self.model = MRZScanner(model_type=ModelType.detection, detection_cfg='20250222')
            self.status = 'DOCSAID + OpenCV'
        except Exception as exc:
            self.status = 'OpenCV only (neural model unavailable: ' + type(exc).__name__ + ')'
    def detect(self, rgb):
        if self.model is None: return []
        try:
            result = self.model(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), do_center_crop=False)
            q = result.get('mrz_polygon')
            if q is None: return []
            q = np.asarray(q, np.float32)
            return [(q, 0.95, 'segmentation')] if q.shape == (4,2) else []
        except Exception:
            self.status = 'OpenCV only (neural inference failed; restart to retry)'
            self.model = None
            return []

def render(page, dpi, cfg):
    if isinstance(page, np.ndarray):
        height, width = page.shape[:2]
        scale = min(1, max(dpi / cfg.crop_dpi, 1200 / max(width, height)))
        if scale == 1:
            return page
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv2.resize(page, size, interpolation=cv2.INTER_AREA)
    scale = dpi / 72
    area = page.rect.width * page.rect.height * scale**2
    if area > cfg.max_pixels: scale *= (cfg.max_pixels / area)**0.5
    # MuPDF can return a partial pixmap after logging a damaged content stream.
    fitz.TOOLS.reset_mupdf_warnings()
    display_errors = fitz.TOOLS.mupdf_display_errors()
    fitz.TOOLS.mupdf_display_errors(False)
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
    finally:
        fitz.TOOLS.mupdf_display_errors(display_errors)
    diagnostics = fitz.TOOLS.mupdf_warnings().lower()
    if re.search(r'zlib error|read error|cannot decode|premature end|truncated|syntax error', diagnostics):
        raise InputError('This PDF is damaged. Submit a complete copy.')
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)

def ordered_quad(q):
    q = np.asarray(q, np.float32).reshape(4,2)
    if not np.isfinite(q).all(): raise ValueError('Invalid polygon')
    center = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:,1]-center[1], q[:,0]-center[0]))]
    if abs(cv2.contourArea(q)) < 10 or not cv2.isContourConvex(q): raise ValueError('Invalid polygon')
    lens = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
    if lens[0]+lens[2] < lens[1]+lens[3]: q = np.roll(q,-1,axis=0)
    if q[1,0] < q[0,0]: q = np.roll(q,2,axis=0)
    return q

def warp(image, q, pad=True, *, reading_direction=None):
    q = ordered_quad(q)
    if reading_direction is not None and np.dot(q[1] - q[0], reading_direction) < 0:
        q = np.roll(q, 2, axis=0)
    w = max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3]))
    h = max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))
    if h < 4 or w/h < 2.5 or w/h > 40: raise ValueError('Invalid MRZ geometry')
    # Expand the destination instead of clipping source corners or painting over text.
    px,py = (max(6,int(w*.025)), max(5,int(h*.18))) if pad else (0,0)
    W,H = int(w)+2*px+1,int(h)+2*py+1
    dest = np.array([[px,py],[px+w,py],[px+w,py+h],[px,py+h]],np.float32)
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(q,dest),(W,H),flags=cv2.INTER_CUBIC,borderValue=(255,255,255))

def line_count(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    projection = (binary > 0).mean(axis=1)
    active = projection > max(.025, projection.max() * .18)
    transitions = np.diff(np.r_[False, active, False].astype(int))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return np.count_nonzero(ends - starts >= max(2, gray.shape[0] * .09))

def classical(rgb):
    """Generate candidates from horizontally aligned character strokes, no OCR."""
    g = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    H,W=g.shape
    if min(H,W)<25 or np.std(g)<2: return []
    out=[]
    # Work at several estimated character heights. The second closing joins rows.
    for char in sorted(set(max(5,int(min(H,W)*f)) for f in (.006,.012,.024,.045))):
        k=cv2.getStructuringElement(cv2.MORPH_RECT,(max(5,char*2+1),max(3,char//2*2+1)))
        b=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,k)
        grad=cv2.convertScaleAbs(cv2.Sobel(b,cv2.CV_32F,1,0,ksize=-1))
        _,mask=cv2.threshold(grad,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((max(2,char//3),max(7,char*3)),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((max(5,int(char*1.8)),max(3,char)),np.uint8))
        cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            rect=cv2.minAreaRect(c); a,b=rect[1]; w,h=max(a,b),min(a,b)
            if h<max(7,char*.8) or w<max(90,W*.09) or not 4.0<=w/h<=30: continue
            if cv2.contourArea(c)/(w*h+1)<.23: continue
            q=cv2.boxPoints(rect)
            # Prefer regions with two visible text rows. Single rows remain candidates.
            try: crop=warp(rgb,q,pad=False)
            except ValueError: continue
            score=(.65 if line_count(crop)==2 else .25)+min(w/W,.9)*.2
            out.append((q,score,'morphology'))
    return out

def rotated_view(img,k):
    h,w=img.shape[:2]
    matrices=[[[1,0,0],[0,1,0],[0,0,1]],[[0,1,0],[-1,0,w-1],[0,0,1]],[[-1,0,w-1],[0,-1,h-1],[0,0,1]],[[0,-1,h-1],[1,0,0],[0,0,1]]]
    return np.ascontiguousarray(np.rot90(img,k)),np.array(matrices[k],np.float64)

def iou(a,b):
    a=cv2.convexHull(a.astype(np.float32)); b=cv2.convexHull(b.astype(np.float32))
    inter,_=cv2.intersectConvexConvex(a,b)
    return inter/max(cv2.contourArea(a)+cv2.contourArea(b)-inter,1e-12)

def ensure_time(deadline):
    if time.monotonic() >= deadline:
        raise DeadlineError('Processing time limit reached. No complete result returned.')

def has_detail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    darkest, lightest, _, _ = cv2.minMaxLoc(gray)
    return lightest - darkest >= 12

def recovery_views(image):
    for turn in range(2):
        view, matrix = rotated_view(image, turn)
        height, width = view.shape[:2]
        xs = [(0, int(width * .65)), (int(width * .35), width)]
        ys = [(0, int(height * .65)), (int(height * .35), height)]
        windows = [(x0, 0, x1, height) for x0, x1 in xs]
        windows += [(0, y0, width, y1) for y0, y1 in ys]
        windows += [(x0, y0, x1, y1) for x0, x1 in xs for y0, y1 in ys]
        for x0, y0, x1, y1 in windows:
            shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
            yield view[y0:y1, x0:x1], shift @ matrix

def detect_page(rgb,page,neural,cfg,deadline,*,include_recovery=True):
    ensure_time(deadline)
    if not has_detail(rgb):
        return []
    height, width = rgb.shape[:2]
    page_size = np.array([width, height], np.float32)
    found = []

    def add(view, matrix, recovery=False, morphology=True):
        ensure_time(deadline)
        view_h, view_w = view.shape[:2]
        if min(view_h, view_w) < 25 or (recovery and not has_detail(view)):
            return
        detections = neural.detect(view)
        if morphology:
            detections += classical(view)
        ensure_time(deadline)
        inverse = np.linalg.inv(matrix)
        view_size = np.array([view_w, view_h], np.float32)
        for quad, score, method in detections:
            try:
                quad = ordered_quad(quad)
                if method == 'segmentation' and line_count(warp(view, quad, pad=False)) != 2:
                    score = .45
            except ValueError:
                continue
            if recovery and (np.any(quad < 3) or np.any(quad > view_size - 4)):
                continue
            quad = cv2.perspectiveTransform(quad.reshape(1, 4, 2), inverse)[0]
            if np.any(quad < -3) or np.any(quad > page_size + 3):
                continue
            found.append(Candidate(page, quad / page_size, method, score))

    # Morphology needs both axes; the neural detector can benefit from all four turns.
    for turn in range(4 if neural.model is not None else 2):
        view, matrix = rotated_view(rgb, turn)
        add(view, matrix, morphology=turn < 2)
    if include_recovery:
        for view, matrix in recovery_views(rgb):
            add(view, matrix, recovery=True)
    keep = []
    for candidate in sorted(found, key=lambda c: c.score, reverse=True):
        # Preserve alternative crops whenever they cover meaningfully different pixels.
        if not any(iou(candidate.quad, other.quad) > .88 for other in keep):
            keep.append(candidate)
    ensure_time(deadline)
    return keep

def same_region(a, b):
    area_a = cv2.contourArea(a)
    area_b = cv2.contourArea(b)
    overlap = iou(a, b)
    intersection = overlap * (area_a + area_b) / (1 + overlap)
    return overlap > .45 or intersection > .85 * min(area_a, area_b)

def group_regions(candidates):
    groups = []
    for candidate in candidates:
        for group in groups:
            if same_region(candidate.quad, group[0].quad):
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    return groups

def checkdigit(s):
    values=lambda c: 0 if c=='<' else int(c) if c.isdigit() else ord(c)-55
    return str(sum(values(c)*(7,3,1)[i%3] for i,c in enumerate(s))%10)

def read_name_line(line):
    # Only the count of a substantial trailing filler run may vary.
    core = line.rstrip('<')
    if 40 <= len(line) <= 48 and len(line) - len(core) >= 3 and len(core) <= 41:
        line = core.ljust(44, '<')
    if not re.fullmatch(r'P[A-Z<][A-Z<]{3}[A-Z<]{39}', line):
        return None
    encoded = line[5:].rstrip('<')
    if not encoded or not encoded[0].isalpha() or '<<<' in encoded:
        return None
    return ' '.join(encoded.replace('<', ' ').split()), encoded

def compact_lines(lines):
    return [re.sub(r'\s+', '', line) for line in lines if line.strip()]

# Three-valued state for the TD3 optional-data check digit (ICAO Doc 9303).
OPTIONAL_DATA_PASSED = 'passed'
OPTIONAL_DATA_FAILED = 'failed'
OPTIONAL_DATA_NOT_APPLICABLE = 'not_applicable'

def optional_data_check(second):
    """Classify the TD3 optional-data check digit (index 42 over field 28-42).

    Diagnostic only: an all-filler optional-data field carries a filler check
    digit, so it is NOT-APPLICABLE rather than a failure. This state never
    affects acceptance; it is surfaced as additional field-level evidence.
    """
    field = second[28:42]
    if not any(char.isalnum() for char in field):
        return OPTIONAL_DATA_NOT_APPLICABLE
    return OPTIONAL_DATA_PASSED if checkdigit(field) == second[42] else OPTIONAL_DATA_FAILED

def second_line_evidence(second):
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
    # Optional-data check digit is validated as a discrete diagnostic state and
    # deliberately excluded from `strong`, so acceptance is unchanged.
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

def ocr_text(image, deadline, ocrb_dir=None, *, max_seconds=8):
    ensure_time(deadline)
    image = cv2.copyMakeBorder(image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    options = ('--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
               ' -c load_system_dawg=0 -c load_freq_dawg=0')
    if ocrb_dir:
        options += ' --tessdata-dir ' + shlex.quote(str(ocrb_dir))
    try:
        text = pytesseract.image_to_string(
            image, lang='ocrb' if ocrb_dir else 'eng', config=options,
            timeout=max(.001, min(max_seconds, deadline - time.monotonic())),
        )
    except RuntimeError as exc:
        if str(exc) == 'Tesseract process timeout':
            ensure_time(deadline)
            raise TimeoutError('OCR pass timed out.') from exc
        raise ProcessingError('Tesseract could not read the image. Check the OCR setup.') from exc
    ensure_time(deadline)
    return text

def read_crop(crop,page,deadline,signals=None,*,ocrb_dir=None):
    """Read the name conservatively and retain weak passport evidence for review."""
    if signals is None:
        signals = {}
    evidence_names = set()
    identities = set()
    signals['names'] = evidence_names
    signals['identities'] = identities
    needs_crosscheck = False

    def run_ocr(image):
        nonlocal needs_crosscheck
        try:
            text = ocr_text(image, deadline, ocrb_dir)
        except TimeoutError:
            signals['ocr_timeout'] = True
            return None
        lines = compact_lines(text.splitlines())
        previous = ''
        for line in lines:
            if 20 <= len(line) <= 52 and line.count('<') >= 5:
                needs_crosscheck = True
            if re.fullmatch(r'P[A-Z<][A-Z<]{3}[A-Z0-9<]{25,48}', line):
                signals['passport_like'] = True
                needs_crosscheck = True
                name = read_name_line(line)
                if name:
                    evidence_names.add(name)
            elif not re.fullmatch(r'V[A-Z<][A-Z<]{3}[A-Z0-9<]{25,48}', previous):
                evidence = second_line_evidence(line)
                if evidence and evidence[1]:
                    signals['passport_like'] = True
                    needs_crosscheck = True
            previous = line
        pairs = list(passport_pairs(lines))
        identities.update(pair[2] for pair in pairs if pair[2] is not None)
        if len(identities) > 1:
            signals['identity_conflict'] = True
        if len(evidence_names) > 1 or len(identities) > 1:
            signals['conflict'] = True
        # Count at most one observation per OCR pass.
        return next(iter(pairs), None)

    def accepted(readings, turned):
        if not readings or signals.get('conflict'):
            return None
        name, encoded = next(iter(evidence_names))
        identity = next(iter(identities), None)
        supporting = [r for r in readings if r[:2] == (name, encoded) and r[2] == identity]
        strong = any(r[3] for r in supporting)
        if identity and len(supporting) >= (2 if strong else 3):
            return Reading(name, encoded, turned, page, identity, strong)
        return None

    for turned in (crop, cv2.rotate(crop, cv2.ROTATE_180)):
        needs_crosscheck = False
        gray = cv2.cvtColor(turned, cv2.COLOR_RGB2GRAY)
        scale = max(1, min(3, 120 / gray.shape[0]))
        if scale > 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        readings = []
        clahe = None
        if result := run_ocr(gray):
            readings.append(result)
        if not needs_crosscheck:
            clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
            if result := run_ocr(clahe):
                readings.append(result)
            if not needs_crosscheck:
                continue
        for factor in (.70, .85, 1.20):
            image = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            if result := run_ocr(image):
                readings.append(result)
        if signals.get('conflict'):
            return None
        if result := accepted(readings, turned):
            return result

        # Apply contrast transformations only when the baseline cross-checks need help.
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
            if result := run_ocr(clahe):
                readings.append(result)
        if signals.get('passport_like') and not signals.get('conflict'):
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            if result := run_ocr(binary):
                readings.append(result)
        if signals.get('conflict'):
            return None
        if result := accepted(readings, turned):
            return result
    return None

def png(image):
    ok,data=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    if not ok: raise ProcessingError('Could not encode MRZ image.')
    return 'data:image/png;base64,'+base64.b64encode(data).decode('ascii')

def decode_image(data, cfg):
    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > cfg.max_image_pixels:
                raise InputError('This image is too large to process. Upload a smaller copy.')
            if getattr(source, 'n_frames', 1) != 1:
                raise InputError('Upload a single image. Use a PDF for multiple pages.')
            image = ImageOps.exif_transpose(source)
            if image.width * image.height > cfg.max_pixels:
                scale = (cfg.max_pixels / (image.width * image.height)) ** .5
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

def open_input(data, cfg):
    if not data.startswith(b'%PDF-'):
        try:
            return nullcontext([decode_image(data, cfg)]), False
        except InputError:
            if b'%PDF-' not in data[:1024]:
                raise
    try:
        return fitz.open(stream=data, filetype='pdf'), True
    except (RuntimeError, ValueError):
        raise InputError('This PDF cannot be opened.') from None

def reading_result(reading, is_pdf):
    result = {'status': 'ok', 'name': reading.name, 'image': png(reading.crop)}
    if is_pdf:
        result['page'] = reading.page + 1
    return result


def ambiguous_result():
    return {
        'status': 'review', 'reason': 'ambiguous', 'image': None, 'name': None,
        'message': 'Conflicting or additional passport MRZs found. Submit one passport per file.',
    }

def extract(data, neural, cfg=Config(), *, fast=None, quick=False):
    if not data or len(data)>cfg.max_bytes:
        raise InputError('Choose a nonempty PDF or image no larger than 50 MB.')
    deadline=time.monotonic()+cfg.max_seconds
    document, is_pdf = open_input(data, cfg)
    accepted_keys = set()
    best_read = None
    preview = None
    best_score = -1
    had_candidate = False
    credible_regions = 0
    unresolved = False
    conflict = False
    identity_conflict = False
    unresolved_timeout = False
    crops_read = 0
    with document as pages:
        if is_pdf:
            if pages.needs_pass or pages.is_encrypted:
                raise InputError('Password-protected PDF. Submit an unlocked copy.')
            if pages.is_repaired:
                raise InputError('This PDF is damaged. Submit a complete copy.')
            if not 1 <= len(pages) <= cfg.max_pages:
                raise InputError('PDF must contain 1 to 100 pages.')
        if not shutil.which('tesseract'): raise ProcessingError('Tesseract is not installed. See setup instructions.')
        if cfg.ocrb_dir and not Path(cfg.ocrb_dir, 'ocrb.traineddata').is_file():
            raise ProcessingError('The OCR-B model file was not found in the configured directory.')
        if fast and cfg.ocrb_dir:
            try:
                reading = fast.read(pages, cfg, deadline)
                if reading:
                    ensure_time(deadline)
                    return reading_result(reading, is_pdf)
            except AmbiguousMRZ:
                return ambiguous_result()
            except DeadlineError:
                if not quick:
                    raise
        if quick:
            return {
                'status': 'review', 'reason': 'needs_deep_search', 'name': None, 'image': None,
                'message': 'The quick scan could not confirm the name. Search more or try a clearer biodata scan.',
            }
        for i,page in enumerate(pages):
            ensure_time(deadline)
            try:
                low=render(page,cfg.discovery_dpi,cfg)
                candidates=detect_page(low,i,neural,cfg,deadline)
                del low
                if not candidates: continue
                hi=render(page,cfg.crop_dpi,cfg); h,w=hi.shape[:2]
                for group in group_regions(candidates):
                    passport_like = False
                    group_conflict = False
                    region_read = None
                    region_names = set()
                    region_ids = set()
                    region_timeout = False
                    for candidate in group:
                        ensure_time(deadline)
                        quad = candidate.quad * np.array([w, h], np.float32)
                        try:
                            crop = warp(hi, quad)
                        except ValueError:
                            continue
                        if cfg.max_ocr_crops is not None and crops_read >= cfg.max_ocr_crops:
                            return {
                                'status': 'review', 'reason': 'search_limit', 'name': None, 'image': None,
                                'message': 'Too many possible MRZ regions. Try uploading just the biodata page.',
                            }
                        crops_read += 1
                        had_candidate = True
                        signals = {}
                        read = read_crop(crop, i, deadline, signals, ocrb_dir=cfg.ocrb_dir)
                        passport_like |= bool(signals.get('passport_like'))
                        region_timeout |= bool(signals.get('ocr_timeout'))
                        if signals.get('passport_like') and candidate.score > best_score:
                            preview, best_score = crop, candidate.score
                        region_names.update(signals.get('names', ()))
                        region_ids.update(signals.get('identities', ()))
                        identity_conflict |= len(region_ids) > 1 or bool(signals.get('identity_conflict'))
                        group_conflict |= len(region_names) > 1 or bool(signals.get('conflict'))
                        # A candidate touching the source edge may have missing characters.
                        edge = np.any(quad <= 1) or np.any(quad >= [w - 2, h - 2])
                        if group_conflict:
                            break
                        if read and not edge and (region_read is None or (read.strong and not region_read.strong)):
                            region_read = read
                    if region_read and not group_conflict:
                        accepted_keys.add((region_read.encoded, region_read.identity))
                        if best_read is None or (region_read.strong and not best_read.strong):
                            best_read = region_read
                    else:
                        unresolved |= passport_like
                        unresolved_timeout |= region_timeout
                    credible_regions += int(passport_like)
                    conflict |= group_conflict
            except (InputError, ProcessingError): raise
            except Exception as exc:
                raise ProcessingError('A page could not be processed. No complete result returned.') from exc
    ensure_time(deadline)
    if (identity_conflict or len(accepted_keys) > 1
            or (credible_regions > 1 and unresolved) or (best_read and conflict)):
        return ambiguous_result()
    if unresolved_timeout:
        return {
            'status': 'review', 'reason': 'ocr_timeout', 'name': None, 'image': None,
            'message': 'Some MRZ regions could not be checked in time. Try a clear scan of the biodata page.',
        }
    if best_read:
        return reading_result(best_read, is_pdf)
    if had_candidate:
        return {
            'status': 'review', 'reason': 'unreadable', 'name': None,
            'message': 'A possible MRZ could not be read consistently. Try a clearer scan.',
            'image': png(preview) if preview is not None and not conflict else None,
        }
    return {'status':'not_found','message':'No MRZ region found. Check that the full biodata page is included.','name':None,'image':None}
