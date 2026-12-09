from io import BytesIO
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image

from fast_mrz import FastReader
from pipeline import (
    Config,
    InputError,
    ProcessingError,
    checkdigit,
    extract,
    parse_lines,
    read_name_line,
    render_discovery,
    warp,
)

A = 'P<UTOERIKSSON<<ANNA<MARIA'.ljust(44, '<')
B = 'L898902C36UTO7408122F1204159ZE184226B<<<<<10'  # ICAO specimen, expired by design
EXPECTED = 'ERIKSSON ANNA MARIA'
OTHER_A = 'P<UTOEXAMPLE<<JANE'.ljust(44, '<')
OTHER_NUMBER = 'A12345678'
OTHER_B = OTHER_NUMBER + checkdigit(OTHER_NUMBER) + B[10:43]
OTHER_B += checkdigit(OTHER_B[:10] + OTHER_B[13:20] + OTHER_B[21:43])

OCRB_DIR = Path.home() / 'Library/Caches/mrz-reader/tessdata'


def same_page(*pairs):
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        for y, (first, second) in zip((215, 500), pairs):
            page.insert_text((90, y), first, fontname='cour', fontsize=15)
            page.insert_text((90, y + 18), second, fontname='cour', fontsize=15)
        return doc.tobytes()


def fixture(mode='upright'):
    doc = fitz.open()
    doc.new_page(width=595, height=842)
    page = doc.new_page(width=595, height=842)
    if mode != 'empty':
        size = 9 if mode == 'small' else 15
        page.insert_text((90, 500), A, fontname='cour', fontsize=size)
        page.insert_text((90, 500 + size * 1.2), B, fontname='cour', fontsize=size)
        if mode == 'rotated':
            page.set_rotation(90)
        if mode in ('raster', 'skew'):
            pix = page.get_pixmap(dpi=150, colorspace=fitz.csRGB, alpha=False)
            im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            h, w = im.shape[:2]
            if mode == 'skew':
                im = cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1), (w, h), borderValue=(255, 255, 255))
            _, buf = cv2.imencode('.png', cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            doc.delete_page(1)
            page = doc.new_page(width=595, height=842)
            page.insert_image(page.rect, stream=buf.tobytes())
        if mode == 'multiple':
            page = doc.new_page(width=595, height=842)
            page.insert_text((90, 500), OTHER_A, fontname='cour', fontsize=15)
            page.insert_text((90, 518), OTHER_B, fontname='cour', fontsize=15)
    kwargs = {'encryption': fitz.PDF_ENCRYPT_AES_256, 'user_pw': 'test', 'owner_pw': 'owner'} if mode == 'locked' else {}
    data = doc.tobytes(**kwargs)
    doc.close()
    return data


@unittest.skipUnless((OCRB_DIR / 'ocrb.traineddata').is_file(), 'OCR-B model not installed')
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fast = FastReader()
        cls.cfg = Config(ocrb_dir=str(OCRB_DIR))

    def check_fixture(self, mode):
        r = extract(fixture(mode), self.fast, self.cfg)
        self.assertEqual(r['status'], 'ok', r.get('message'))
        self.assertEqual(r['name'], EXPECTED)
        self.assertEqual(r['page'], 2)
        self.assertTrue(r['image'].startswith('data:image/png;base64,'))

    def test_multipage_raster_and_rotated_and_skew(self):
        for mode in ('raster', 'rotated', 'skew'):
            with self.subTest(mode=mode):
                self.check_fixture(mode)

    def test_jpeg_upload_reads_mrz_without_pdf_page(self):
        with fitz.open(stream=fixture('raster'), filetype='pdf') as source:
            jpeg = source[1].get_pixmap(dpi=300).tobytes('jpeg', jpg_quality=96)
        result = extract(jpeg, self.fast, self.cfg)
        self.assertEqual((result['status'], result['name']), ('ok', EXPECTED))
        self.assertNotIn('page', result)
        self.assertTrue(result['image'].startswith('data:image/png;base64,'))

    def test_other_image_formats_read_the_same_mrz(self):
        with fitz.open(stream=fixture('raster'), filetype='pdf') as source:
            image = Image.fromarray(render_discovery(source[1], self.cfg))
        for format_name in ('PNG', 'WEBP', 'TIFF', 'BMP', 'GIF', 'HEIF'):
            with self.subTest(format=format_name):
                buffer = BytesIO()
                image.save(buffer, format=format_name, quality=95)
                result = extract(buffer.getvalue(), self.fast, self.cfg)
                self.assertEqual((result['status'], result['name']), ('ok', EXPECTED))
                self.assertNotIn('page', result)

    def test_jpeg_uses_exif_orientation(self):
        with fitz.open(stream=fixture('raster'), filetype='pdf') as source:
            upright = Image.fromarray(render_discovery(source[1], self.cfg))
        mirrored = upright.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        exif = Image.Exif()
        exif[274] = 2
        buffer = BytesIO()
        mirrored.save(buffer, format='JPEG', exif=exif, quality=96)
        self.assertEqual(extract(buffer.getvalue(), self.fast, self.cfg)['name'], EXPECTED)

    def test_corrupt_image_and_multiframe_and_size_limits(self):
        with self.assertRaisesRegex(InputError, 'image'):
            extract(b'\xff\xd8\xff\xe0bad JPEG', self.fast, self.cfg)

        first = Image.new('RGB', (32, 32), 'white')
        second = Image.new('RGB', (32, 32), 'black')
        buffer = BytesIO()
        first.save(buffer, format='TIFF', save_all=True, append_images=[second])
        with self.assertRaisesRegex(InputError, 'single image'):
            extract(buffer.getvalue(), self.fast, self.cfg)

        png_buf = BytesIO()
        Image.new('RGB', (40, 40), 'white').save(png_buf, format='PNG')
        with self.assertRaisesRegex(InputError, 'image is too large'):
            extract(png_buf.getvalue(), self.fast, Config(ocrb_dir=str(OCRB_DIR), max_image_pixels=1000))

        with self.assertRaisesRegex(InputError, '40 MiB'):
            extract(b'x' * 20, self.fast, Config(ocrb_dir=str(OCRB_DIR), max_bytes=10))

    def test_biodata_only_and_biodata_on_each_of_the_first_three_pages(self):
        with fitz.open(stream=fixture('raster'), filetype='pdf') as source:
            raster = source[1].get_pixmap(dpi=240).tobytes('png')
        for expected_page, count in ((1, 1), (1, 4), (2, 4), (3, 4)):
            with self.subTest(page=expected_page, page_count=count), fitz.open() as document:
                for page_index in range(1, count + 1):
                    page = document.new_page(width=595, height=842)
                    if page_index == expected_page:
                        page.insert_image(page.rect, stream=raster)
                result = extract(document.tobytes(), self.fast, self.cfg)
                self.assertEqual((result['status'], result['name'], result['page']), ('ok', EXPECTED, expected_page))

    def test_empty_and_multiple_and_locked_and_invalid(self):
        self.assertEqual(extract(fixture('empty'), self.fast, self.cfg)['status'], 'not_found')
        self.assertEqual(extract(fixture('multiple'), self.fast, self.cfg)['status'], 'review')
        self.assertEqual(extract(fixture('multiple'), self.fast, self.cfg)['reason'], 'ambiguous')
        with self.assertRaises(InputError):
            extract(fixture('locked'), self.fast, self.cfg)
        with self.assertRaises(InputError):
            extract(b'not a pdf', self.fast, self.cfg)

    def test_distinct_and_repeated_passports(self):
        amb = extract(same_page((A, B), (OTHER_A, OTHER_B)), self.fast, self.cfg)
        self.assertEqual((amb['status'], amb.get('reason'), amb['name']), ('review', 'ambiguous', None))

        with fitz.open(stream=fixture('raster'), filetype='pdf') as doc:
            doc.fullcopy_page(1)
            rep = extract(doc.tobytes(), self.fast, self.cfg)
        self.assertEqual((rep['status'], rep['name']), ('ok', EXPECTED))

    def test_visa_only_cannot_return_a_passport_name(self):
        result = extract(same_page(('V' + A[1:], B)), self.fast, self.cfg)
        self.assertIsNone(result['name'])

    def test_repairable_truncated_pdf_and_bad_stream_are_input_errors(self):
        corrupted = fixture()[:-80]
        with self.assertRaises(InputError):
            extract(corrupted, self.fast, self.cfg)

        with fitz.open(stream=fixture(), filetype='pdf') as doc:
            doc[0].insert_text((40, 50), 'Cover')
            stream = doc[0].get_contents()[0]
            doc.update_stream(stream, b'BAD STREAM', compress=False)
            doc.xref_set_key(stream, 'Filter', '/FlateDecode')
            bad_stream = doc.tobytes()
        with self.assertRaises(InputError):
            extract(bad_stream, self.fast, self.cfg)

    def test_incomplete_search_deadline_returns_review(self):
        res = extract(fixture('raster'), self.fast, Config(ocrb_dir=str(OCRB_DIR), max_seconds=0))
        self.assertEqual((res['status'], res.get('reason'), res['name']), ('review', 'incomplete_search', None))

    def test_missing_ocrb_or_fast_engine_raises_explicit_processing_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ProcessingError, 'OCR-B model'):
                extract(fixture('raster'), self.fast, Config(ocrb_dir=directory))
        with self.assertRaisesRegex(ProcessingError, 'FastMRZ'):
            extract(fixture('raster'), None, self.cfg)

    def test_parser_and_icao_empty_primary_identifier(self):
        self.assertEqual(parse_lines([A, B])[0], EXPECTED)
        self.assertEqual(parse_lines(['P<UTOSINGLE'.ljust(44, '<'), B])[0], 'SINGLE')
        self.assertEqual(read_name_line('P<UTO<<GIVEN<NAMES'.ljust(44, '<')), ('GIVEN NAMES', '<<GIVEN<NAMES'))
        self.assertIsNone(read_name_line('P<UTO<GIVEN'.ljust(44, '<')))
        self.assertIsNone(parse_lines(['V' + A[1:], B]))
        self.assertIsNone(parse_lines([A.replace('ANNA', 'AN1A'), B]))
        self.assertIsNone(parse_lines(['P<UTOEXAMPLE<<JANE<<<K'.ljust(44, '<'), B]))

    def test_crop_follows_text_direction_at_every_quarter_turn(self):
        image = np.full((90, 280, 3), 255, np.uint8)
        image[30:45, 38:72] = [255, 0, 0]
        image[48:62, 208:242] = [0, 0, 255]
        quad = np.float32([[20, 20], [260, 20], [260, 70], [20, 70]])
        expected = warp(image, quad, pad=False)
        direction = np.float32([1, 0])
        for k in range(4):
            with self.subTest(degrees=k * 90):
                rotated = np.ascontiguousarray(np.rot90(image, k))
                h, w = image.shape[:2]
                matrices = [
                    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]],
                    [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
                    [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]],
                ]
                matrix = np.array(matrices[k], np.float64)
                source_quad = cv2.perspectiveTransform(quad[None], matrix)[0]
                source_direction = matrix[:2, :2] @ direction
                crop = warp(rotated, source_quad, pad=False, reading_direction=source_direction)
                np.testing.assert_array_equal(crop, expected)


if __name__ == '__main__':
    unittest.main()
