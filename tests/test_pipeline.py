import os, shlex, sys, tempfile, unittest, time
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pymupdf as fitz
from PIL import Image
from pipeline import (
    Config, NeuralDetector, checkdigit, detect_page, extract, render, parse_lines,
    InputError, ProcessingError, read_crop, rotated_view, warp,
    optional_data_check, second_line_evidence,
    OPTIONAL_DATA_PASSED, OPTIONAL_DATA_FAILED, OPTIONAL_DATA_NOT_APPLICABLE,
)

A='P<UTOERIKSSON<<ANNA<MARIA'.ljust(44,'<')
B='L898902C36UTO7408122F1204159ZE184226B<<<<<10' # ICAO specimen, expired by design
EXPECTED='ERIKSSON ANNA MARIA'
OTHER_A='P<UTOEXAMPLE<<JANE'.ljust(44, '<')
OTHER_NUMBER='A12345678'
OTHER_B=OTHER_NUMBER+checkdigit(OTHER_NUMBER)+B[10:43]
OTHER_B+=checkdigit(OTHER_B[:10]+OTHER_B[13:20]+OTHER_B[21:43])

def same_page(*pairs):
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        for y, (first, second) in zip((215, 500), pairs):
            page.insert_text((90, y), first, fontname='cour', fontsize=15)
            page.insert_text((90, y + 18), second, fontname='cour', fontsize=15)
        return doc.tobytes()

def fixture(mode='upright'):
    doc=fitz.open(); doc.new_page(width=595,height=842)
    page=doc.new_page(width=595,height=842)
    if mode!='empty':
        size=9 if mode=='small' else 15
        page.insert_text((90,500),A,fontname='cour',fontsize=size)
        page.insert_text((90,500+size*1.2),B,fontname='cour',fontsize=size)
        if mode=='rotated': page.set_rotation(90)
        if mode in ('raster','skew'):
            im=render(page,150,Config()); h,w=im.shape[:2]
            if mode=='skew': im=cv2.warpAffine(im,cv2.getRotationMatrix2D((w/2,h/2),8,1),(w,h),borderValue=(255,255,255))
            _,buf=cv2.imencode('.png',im); doc.delete_page(1); page=doc.new_page(width=595,height=842); page.insert_image(page.rect,stream=buf.tobytes())
        if mode=='multiple':
            page=doc.new_page(width=595,height=842)
            page.insert_text((90,500),'P<UTOEXAMPLE<<JANE'.ljust(44,'<'),fontname='cour',fontsize=15)
            page.insert_text((90,518),B,fontname='cour',fontsize=15)
    kwargs={'encryption':fitz.PDF_ENCRYPT_AES_256,'user_pw':'test','owner_pw':'owner'} if mode=='locked' else {}
    data=doc.tobytes(**kwargs); doc.close(); return data

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['MRZ_NEURAL']='0'; cls.neural=NeuralDetector()
    def check_fixture(self,mode):
        r=extract(fixture(mode),self.neural)
        self.assertEqual(r['status'],'ok',r.get('message'));self.assertEqual(r['name'],EXPECTED);self.assertEqual(r['page'],2);self.assertTrue(r['image'].startswith('data:image/png;base64,'))
    def test_multipage_expired(self): self.check_fixture('upright')

    def test_jpeg_upload_reads_mrz_without_pdf_page(self):
        with fitz.open(stream=fixture(), filetype='pdf') as source:
            jpeg = source[1].get_pixmap(dpi=300).tobytes('jpeg', jpg_quality=96)
        result = extract(jpeg, self.neural)
        self.assertEqual((result['status'], result['name']), ('ok', EXPECTED))
        self.assertNotIn('page', result)
        self.assertTrue(result['image'].startswith('data:image/png;base64,'))

    def test_other_image_formats_read_the_same_mrz(self):
        with fitz.open(stream=fixture(), filetype='pdf') as source:
            image = Image.fromarray(render(source[1], 240, Config()))
        for format_name in ('PNG', 'WEBP', 'TIFF', 'BMP', 'GIF', 'HEIF'):
            with self.subTest(format=format_name):
                buffer = BytesIO()
                image.save(buffer, format=format_name, quality=95)
                result = extract(buffer.getvalue(), self.neural)
                self.assertEqual((result['status'], result['name']), ('ok', EXPECTED))
                self.assertNotIn('page', result)

    def test_jpeg_uses_exif_orientation(self):
        with fitz.open(stream=fixture(), filetype='pdf') as source:
            upright = Image.fromarray(render(source[1], 240, Config()))
        mirrored = upright.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        exif = Image.Exif()
        exif[274] = 2
        buffer = BytesIO()
        mirrored.save(buffer, format='JPEG', exif=exif, quality=96)
        self.assertEqual(extract(buffer.getvalue(), self.neural)['name'], EXPECTED)

    def test_corrupt_image_has_an_image_input_error(self):
        with self.assertRaisesRegex(InputError, 'image'):
            extract(b'\xff\xd8\xff\xe0bad JPEG', self.neural)

    def test_multiple_image_frames_are_rejected(self):
        first = Image.new('RGB', (32, 32), 'white')
        second = Image.new('RGB', (32, 32), 'black')
        buffer = BytesIO()
        first.save(buffer, format='TIFF', save_all=True, append_images=[second])
        with self.assertRaisesRegex(InputError, 'single image'):
            extract(buffer.getvalue(), self.neural)

    def test_image_dimensions_are_checked_before_ocr(self):
        buffer = BytesIO()
        Image.new('RGB', (40, 40), 'white').save(buffer, format='PNG')
        with self.assertRaisesRegex(InputError, 'image is too large'):
            extract(buffer.getvalue(), self.neural, Config(max_image_pixels=1000))

    def test_biodata_only_and_biodata_on_each_of_the_first_three_pages(self):
        with fitz.open(stream=fixture(), filetype='pdf') as source:
            raster = source[1].get_pixmap(dpi=240).tobytes('png')
        for expected_page, count in ((1, 1), (1, 4), (2, 4), (3, 4)):
            with self.subTest(page=expected_page, page_count=count), fitz.open() as document:
                for page_index in range(1, count + 1):
                    page = document.new_page(width=595, height=842)
                    if page_index == expected_page:
                        page.insert_image(page.rect, stream=raster)
                result = extract(document.tobytes(), self.neural)
                self.assertEqual((result['status'], result['name'], result['page']),
                                 ('ok', EXPECTED, expected_page))

    def test_rotated(self): self.check_fixture('rotated')
    def test_raster(self): self.check_fixture('raster')
    def test_skew(self): self.check_fixture('skew')
    def test_small_no_wrong_name(self):
        r=extract(fixture('small'),self.neural);self.assertIn(r['status'],('ok','review'));self.assertIn(r.get('name'),(None,EXPECTED))
    def test_empty(self): self.assertEqual(extract(fixture('empty'),self.neural)['status'],'not_found')
    def test_multiple(self): self.assertEqual(extract(fixture('multiple'),self.neural)['status'],'review')
    def test_locked(self):
        with self.assertRaises(InputError): extract(fixture('locked'),self.neural)
    def test_invalid(self):
        with self.assertRaises(InputError): extract(b'not a pdf',self.neural)
    def test_parser(self):
        self.assertEqual(parse_lines([A,B])[0],EXPECTED)
        self.assertEqual(parse_lines(['P<UTOSINGLE'.ljust(44,'<'),B])[0],'SINGLE')
        self.assertIsNone(parse_lines(['V'+A[1:],B]))
        self.assertIsNone(parse_lines([A.replace('ANNA','AN1A'),B]))
        self.assertIsNone(parse_lines(['P<UTOEXAMPLE<<JANE<<<K'.ljust(44,'<'),B]))
    def test_rotation_coordinates(self):
        image=np.zeros((7,11,3),np.uint8);image[2,3]=255
        for k in range(4):
            view,mat=rotated_view(image,k);x,y,_=mat@np.array([3,2,1]);self.assertTrue((view[int(y),int(x)]==255).all())

    def test_crop_follows_text_direction_at_every_quarter_turn(self):
        image = np.full((90, 280, 3), 255, np.uint8)
        image[30:45, 38:72] = [255, 0, 0]
        image[48:62, 208:242] = [0, 0, 255]
        quad = np.float32([[20, 20], [260, 20], [260, 70], [20, 70]])
        expected = warp(image, quad, pad=False)
        direction = np.float32([1, 0])
        for k in range(4):
            with self.subTest(degrees=k * 90):
                rotated, matrix = rotated_view(image, k)
                source_quad = cv2.perspectiveTransform(quad[None], matrix)[0]
                source_direction = matrix[:2, :2] @ direction
                crop = warp(rotated, source_quad, pad=False, reading_direction=source_direction)
                np.testing.assert_array_equal(crop, expected)

    def test_distinct_passports_on_same_page_require_review(self):
        result = extract(same_page((A, B), (OTHER_A, OTHER_B)), self.neural)
        self.assertEqual((result['status'], result.get('reason'), result['name']),
                         ('review', 'ambiguous', None))

    def test_unreadable_second_passport_on_same_page_requires_review(self):
        result = extract(same_page((A, B), (OTHER_A, OTHER_B[:30])), self.neural)
        self.assertEqual((result['status'], result.get('reason'), result['name']),
                         ('review', 'ambiguous', None))

    def test_second_passport_with_obscured_prefix_requires_review(self):
        result = extract(same_page((A, B), ('   ' + OTHER_A[3:], OTHER_B)), self.neural)
        self.assertEqual((result['status'], result.get('reason'), result['name']),
                         ('review', 'ambiguous', None))

    def test_two_unresolved_passport_regions_are_ambiguous(self):
        result = extract(same_page((A, B[:30]), (OTHER_A, OTHER_B[:30])), self.neural)
        self.assertEqual((result['status'], result.get('reason'), result['name']),
                         ('review', 'ambiguous', None))

    def test_repeated_passport_with_resolved_identity_succeeds(self):
        with fitz.open(stream=same_page((A, B)), filetype='pdf') as doc:
            doc.fullcopy_page(0)
            result = extract(doc.tobytes(), self.neural)
        self.assertEqual((result['status'], result['name']), ('ok', EXPECTED))

    def test_late_disagreement_after_two_matching_reads(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        good = A + '\n' + B
        wrong = A.replace('ANNA', 'ANMA') + '\n' + B
        with patch('pipeline.pytesseract.image_to_string',
                   side_effect=[good, good, good, wrong] + [good] * 12):
            self.assertIsNone(read_crop(crop, 0, time.monotonic() + 15))

    def test_two_identities_in_one_ocr_crop_are_ambiguous(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        signals = {}
        text = '\n'.join((A, B, A, OTHER_B))
        with patch('pipeline.pytesseract.image_to_string', return_value=text):
            self.assertIsNone(read_crop(crop, 0, time.monotonic() + 15, signals))
        self.assertTrue(signals['identity_conflict'])

    def test_unreadable_first_line_is_detected_from_valid_second_line(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        signals = {}
        with patch('pipeline.pytesseract.image_to_string', return_value=B):
            self.assertIsNone(read_crop(crop, 0, time.monotonic() + 15, signals))
        self.assertTrue(signals['passport_like'])

    def test_explicit_visa_does_not_supply_passport_evidence(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        signals = {}
        with patch('pipeline.pytesseract.image_to_string', return_value='V' + A[1:] + '\n' + B):
            self.assertIsNone(read_crop(crop, 0, time.monotonic() + 15, signals))
        self.assertFalse(signals.get('passport_like'))

    def test_contrast_screening_can_recover_a_candidate(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        text = A + '\n' + B
        with patch('pipeline.pytesseract.image_to_string', side_effect=[''] + [text] * 8):
            result = read_crop(crop, 0, time.monotonic() + 15)
        self.assertEqual(result.name, EXPECTED)

    def test_noise_does_not_trigger_the_full_ocr_schedule(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        with patch('pipeline.pytesseract.image_to_string', return_value='STAMPS') as engine:
            self.assertIsNone(read_crop(crop, 0, time.monotonic() + 15))
        self.assertEqual(engine.call_count, 4)

    def test_configured_ocrb_is_used_by_extraction(self):
        with tempfile.TemporaryDirectory(prefix='mrz model ') as directory:
            Path(directory, 'ocrb.traineddata').touch()
            with patch('pipeline.pytesseract.image_to_string', return_value=A + '\n' + B) as engine:
                result = extract(fixture(), self.neural, Config(ocrb_dir=directory))
            self.assertEqual(result['name'], EXPECTED)
            self.assertTrue(engine.called)
            for call in engine.call_args_list:
                self.assertEqual(call.kwargs['lang'], 'ocrb')
                options = shlex.split(call.kwargs['config'])
                self.assertEqual(options[options.index('--tessdata-dir') + 1], directory)

    def test_missing_configured_ocrb_model_is_a_processing_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ProcessingError, 'OCR-B model'):
                extract(fixture(), self.neural, Config(ocrb_dir=directory))

    def test_ranked_decoy_does_not_prevent_recovery(self):
        image = np.full((200, 320, 3), 255, np.uint8)
        image[5:65, 5:80] = 0
        decoy = np.array([[25, 20], [230, 20], [230, 45], [25, 45]], np.float32)
        recovered = np.array([[40, 75], [185, 75], [185, 100], [40, 100]], np.float32)
        responses = [[(decoy, .70, 'decoy')], [], [(recovered, .55, 'recovered')]] + [[]] * 20
        with patch('pipeline.classical', side_effect=responses):
            found = detect_page(image, 0, self.neural, Config(), time.monotonic() + 10)
        self.assertIn('recovered', {candidate.method for candidate in found})

    def test_short_second_line_has_unreadable_reason(self):
        result = extract(same_page((A, B[:30])), self.neural)
        self.assertEqual((result['status'], result.get('reason'), result['name']),
                         ('review', 'unreadable', None))

    def test_repairable_pdf_is_an_input_error(self):
        corrupted = fixture()[:-80]
        with fitz.open(stream=corrupted, filetype='pdf') as doc:
            self.assertTrue(doc.is_repaired)
        with self.assertRaises(InputError):
            extract(corrupted, self.neural)

    def test_bad_stream_with_valid_xref_is_an_input_error(self):
        with fitz.open(stream=fixture(), filetype='pdf') as doc:
            doc[0].insert_text((40, 50), 'Cover')
            stream = doc[0].get_contents()[0]
            doc.update_stream(stream, b'BAD STREAM', compress=False)
            doc.xref_set_key(stream, 'Filter', '/FlateDecode')
            corrupted = doc.tobytes()
        with fitz.open(stream=corrupted, filetype='pdf') as doc:
            self.assertFalse(doc.is_repaired)
        with self.assertRaises(InputError):
            extract(corrupted, self.neural)

    def test_exhausted_search_or_ocr_cannot_return_success(self):
        with self.assertRaises(ProcessingError):
            extract(fixture(), self.neural, Config(max_seconds=0))
        crop = np.full((80, 700, 3), 255, np.uint8)
        with patch('pipeline.pytesseract.image_to_string', side_effect=RuntimeError('timeout')):
            with self.assertRaises(ProcessingError):
                read_crop(crop, 0, time.monotonic() + 10)

    def test_visa_only_cannot_return_a_passport_name(self):
        result = extract(same_page(('V' + A[1:], B)), self.neural)
        self.assertIsNone(result['name'])

    def test_one_ocr_timeout_can_recover_on_later_passes(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        output = A + '\n' + B
        signals = {}
        with patch('pipeline.pytesseract.image_to_string',
                   side_effect=[RuntimeError('Tesseract process timeout')] + [output] * 8):
            result = read_crop(crop, 0, time.monotonic() + 15, signals)
        self.assertEqual(result.name, EXPECTED)
        self.assertTrue(signals['ocr_timeout'])

    def test_crop_budget_cannot_return_an_unverified_name(self):
        result = extract(same_page((A, B), (OTHER_A, OTHER_B)), self.neural,
                         Config(max_ocr_crops=1))
        self.assertEqual((result['status'], result['reason'], result['name']),
                         ('review', 'search_limit', None))

    def test_quick_read_defers_the_exhaustive_search(self):
        fast = type('UnconfirmedReader', (), {'read': lambda *_: None})()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'ocrb.traineddata').touch()
            with patch('pipeline.detect_page') as search:
                result = extract(fixture(), self.neural, Config(ocrb_dir=directory),
                                 fast=fast, quick=True)
        self.assertEqual((result['status'], result['reason'], result['name']),
                         ('review', 'needs_deep_search', None))
        search.assert_not_called()

    def test_seventh_distinct_region_remains_searchable(self):
        image = np.zeros((500, 500, 3), np.uint8)
        image[:, :250] = 255
        box = np.float32([[30, 20], [350, 20], [350, 42], [30, 42]])
        regions = [(box + [0, 58 * i], .7, 'morphology') for i in range(7)]
        with patch('pipeline.classical', side_effect=[regions] + [[]] * 30):
            candidates = detect_page(image, 0, self.neural, Config(), time.monotonic() + 10)
        self.assertEqual(len(candidates), 7)

    def test_tile_coordinates_round_trip_for_both_axes(self):
        from pipeline import recovery_views

        image = np.zeros((91, 141, 3), np.uint8)
        image[40, 62] = 255
        views_with_marker = 0
        for view, matrix in recovery_views(image):
            u, v, _ = matrix @ [62, 40, 1]
            height, width = view.shape[:2]
            if 0 <= u < width and 0 <= v < height:
                views_with_marker += 1
                np.testing.assert_array_equal(view[int(v), int(u)], [255, 255, 255])
                np.testing.assert_allclose(np.linalg.inv(matrix) @ [u, v, 1], [62, 40, 1])
        self.assertGreater(views_with_marker, 2)

    def test_cross_checks_can_accept_weak_second_line_with_valid_identity(self):
        crop = np.full((80, 700, 3), 255, np.uint8)
        weak_b = B[:27] + ('0' if B[27] != '0' else '1') + B[28:]
        self.assertFalse(parse_lines([A, weak_b])[-1])
        with patch('pipeline.pytesseract.image_to_string', return_value=A + '\n' + weak_b):
            result = read_crop(crop, 0, time.monotonic() + 15)
        self.assertEqual(result.name, EXPECTED)
        self.assertFalse(result.strong)

    def test_optional_data_check_passes_for_icao_specimen_without_changing_acceptance(self):
        # Fixture B has a valid optional-data field 'ZE184226B<<<<<' with digit '1'.
        self.assertEqual(B[28:42], 'ZE184226B<<<<<')
        self.assertEqual(optional_data_check(B), OPTIONAL_DATA_PASSED)
        # Acceptance is unchanged: the specimen still parses and stays strong.
        self.assertEqual(parse_lines([A, B])[0], EXPECTED)
        self.assertTrue(parse_lines([A, B])[-1])
        self.assertEqual(second_line_evidence(B), ('L898902C3740812', True))

    def test_optional_data_check_is_not_applicable_for_all_filler_field(self):
        filler = B[:28] + '<' * 14 + '<' + B[43]
        self.assertEqual(len(filler), 44)
        # Keep the composite check digit consistent so `strong` is unaffected.
        filler = (filler[:43]
                  + checkdigit(filler[:10] + filler[13:20] + filler[21:43]))
        self.assertEqual(filler[28:42], '<' * 14)
        self.assertEqual(optional_data_check(filler), OPTIONAL_DATA_NOT_APPLICABLE)
        # Not-applicable must never reject: identity still holds and acceptance stands.
        identity, strong = second_line_evidence(filler)
        self.assertEqual(identity, 'L898902C3740812')
        self.assertTrue(strong)
        self.assertEqual(parse_lines([A, filler])[0], EXPECTED)
        self.assertTrue(parse_lines([A, filler])[-1])

    def test_optional_data_check_is_not_applicable_when_digit_is_filler(self):
        # All-filler field with a '<' check digit is legitimate filler, not a failure.
        filler = B[:28] + '<' * 14 + '<'
        filler = filler[:43] + checkdigit(filler[:10] + filler[13:20] + filler[21:43])
        self.assertEqual(filler[42], '<')
        self.assertEqual(optional_data_check(filler), OPTIONAL_DATA_NOT_APPLICABLE)

    def test_corrupted_optional_data_check_is_failed_but_acceptance_is_unchanged(self):
        # Keep the real alphanumeric optional data but break only its check digit.
        wrong_digit = '0' if B[42] != '0' else '2'
        corrupted = B[:42] + wrong_digit + B[43]
        # Recompute the composite so the only defect is the optional-data digit.
        corrupted = (corrupted[:43]
                     + checkdigit(corrupted[:10] + corrupted[13:20] + corrupted[21:43]))
        self.assertTrue(any(ch.isalnum() for ch in corrupted[28:42]))
        self.assertEqual(optional_data_check(corrupted), OPTIONAL_DATA_FAILED)
        # The failed optional-data state is observable yet does NOT flip acceptance:
        # identity and strong match the baseline evidence for this line.
        self.assertEqual(second_line_evidence(corrupted), second_line_evidence(B))
        self.assertEqual(parse_lines([A, corrupted])[0], EXPECTED)
        self.assertTrue(parse_lines([A, corrupted])[-1])

    def test_encoded_truncation_and_single_name_are_preserved(self):
        truncated = 'P<UTO' + 'A' * 21 + '<<' + 'B' * 16
        self.assertEqual(parse_lines([truncated, B])[0], 'A' * 21 + ' ' + 'B' * 16)
        self.assertEqual(parse_lines(['P<UTOSINGLE'.ljust(44, '<'), B])[0], 'SINGLE')
if __name__=='__main__': unittest.main()
