from importlib.util import find_spec
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pipeline import AmbiguousMRZ, Config, checkdigit, parse_lines, read_name_line, warp


@unittest.skipUnless(find_spec('fastmrz'), 'FastMRZ profile is not installed')
class FastReaderTests(unittest.TestCase):
    def setUp(self):
        from fast_mrz import FastReader, Proposal

        self.Proposal = Proposal
        self.reader = FastReader.__new__(FastReader)
        self.page = np.full((120, 520, 3), 255, np.uint8)
        self.page[40:70, 25:490] = 0
        self.quad = np.float32([[20, 35], [495, 35], [495, 75], [20, 75]])
        self.direction = np.float32([1, 0])
        self.first = 'P<UTOERIKSSON<<ANNA<MARIA'.ljust(44, '<')
        self.second = 'L898902C36UTO7408122F1204159ZE184226B<<<<<10'
        self.info = parse_lines([self.first, self.second])
        self.name_only = read_name_line(self.first)
        self.cfg = Config(ocrb_dir='/tmp/fake-ocrb')

    def test_ocr_disagreement_returns_unconfirmed(self):
        with (
            patch.object(self.reader, '_proposals', return_value=[
                self.Proposal(self.quad, self.direction, self.info, self.name_only, True)
            ]),
            patch('fast_mrz.ocr_text', return_value=self.first.replace('ANNA', 'ANMA') + '\n' + self.second),
        ):
            self.assertEqual(self.reader.read([self.page], self.cfg, time.monotonic() + 10), 'unconfirmed')

    def test_targeted_bgnorm_clahe_otsu_recovers_when_raw_fails(self):
        with (
            patch.object(self.reader, '_proposals', return_value=[
                self.Proposal(self.quad, self.direction, self.info, self.name_only, True)
            ]),
            # 1.0x raw, 0.85x raw fail; bg_norm (3rd call) succeeds
            patch('fast_mrz.ocr_text', side_effect=['', '', self.first + '\n' + self.second]),
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic() + 10)
        self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')

    def test_alternate_geometry_retries_when_primary_is_edge_clipped_or_unconfirmed(self):
        edge_quad = np.float32([[0, 35], [495, 35], [495, 75], [0, 75]])
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [self.Proposal(edge_quad, self.direction, self.info, self.name_only, True)],
                [self.Proposal(self.quad, self.direction, self.info, self.name_only, True)],
            ]) as proposals,
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic() + 10)
        self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')
        self.assertEqual(proposals.call_count, 2)

    def test_credible_line_one_confirms_via_ocrb_when_neural_line_two_fails(self):
        with (
            patch.object(self.reader, '_proposals', return_value=[
                self.Proposal(self.quad, self.direction, None, self.name_only, True)
            ]),
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic() + 10)
        self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')

    def test_second_passport_on_later_page_requires_review(self):
        number = 'A12345678'
        other = number + checkdigit(number) + self.second[10:43]
        other += checkdigit(other[:10] + other[13:20] + other[21:43])
        other_info = parse_lines([self.first, other])
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [self.Proposal(self.quad, self.direction, self.info, self.name_only, True)],
                [self.Proposal(self.quad, self.direction, other_info, self.name_only, True)],
            ]),
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            with self.assertRaises(AmbiguousMRZ):
                self.reader.read([self.page, self.page], self.cfg, time.monotonic() + 10)

    def test_incomplete_search_at_deadline_cannot_return_reading(self):
        current = 90
        visits = 0

        def proposals(page, *, alternate=False):
            nonlocal visits, current
            visits += 1
            if visits == 1:
                return [self.Proposal(self.quad, self.direction, self.info, self.name_only, True)]
            current = 101
            return []

        with (
            patch('fast_mrz.time.monotonic', side_effect=lambda: current),
            patch.object(self.reader, '_proposals', side_effect=proposals),
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            self.assertEqual(self.reader.read([self.page, self.page], self.cfg, 100), 'incomplete')

    def test_reader_normalizes_detected_text_direction_on_page_two(self):
        image = self.page.copy()
        image[40:48, 30:70] = [255, 0, 0]
        image[58:68, 410:460] = [0, 0, 255]
        first_line = np.float32([[25, 35], [490, 35], [490, 53], [25, 53]])
        second_line = np.float32([[25, 56], [490, 56], [490, 75], [25, 75]])
        quad = np.float32([[25, 35], [490, 35], [490, 75], [25, 75]])
        expected = warp(image, quad)

        for turn in range(4):
            with self.subTest(degrees=turn * 90):
                h, w = image.shape[:2]
                matrices = [
                    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]],
                    [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
                    [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]],
                ]
                rotated = np.ascontiguousarray(np.rot90(image, turn))
                matrix = np.array(matrices[turn], np.float64)
                quads = [cv2.perspectiveTransform(line[None], matrix)[0] for line in (first_line, second_line)]
                text = [(self.first,), (self.second,)]
                empty = [('',), ('',)]
                if turn % 2:
                    quads = [np.roll(line, 2, axis=0) for line in reversed(quads)]
                    text, empty = empty, text
                self.reader.recognizer = Mock(return_value=text + empty)
                with (
                    patch('fast_mrz.find_candidates', return_value=[{'quads': quads}]),
                    patch('fast_mrz.refine_candidate', side_effect=lambda img, cand: cand),
                    patch.object(self.reader, '_confirm', return_value=(self.info, False)),
                ):
                    reading = self.reader.read(
                        [np.full_like(rotated, 255), rotated],
                        self.cfg,
                        time.monotonic() + 10,
                    )
                self.assertEqual((reading.page, reading.name), (1, 'ERIKSSON ANNA MARIA'))
                np.testing.assert_array_equal(reading.crop, expected)
