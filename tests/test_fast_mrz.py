from importlib.util import find_spec
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pipeline import AmbiguousMRZ, Config, checkdigit, parse_lines, rotated_view, warp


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
        self.cfg = Config()

    def test_ocr_disagreement_defers_to_the_fallback(self):
        with (
            patch.object(self.reader, '_proposals', return_value=[self.Proposal(self.quad, self.direction, self.info)]),
            patch('fast_mrz.ocr_text', return_value=self.first.replace('ANNA', 'ANMA') + '\n' + self.second),
        ):
            self.assertIsNone(self.reader.read([self.page], self.cfg, time.monotonic()+10))

    def test_second_geometry_resolves_a_visible_mrz_with_an_unreadable_identity(self):
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [self.Proposal(self.quad, self.direction, None)], [self.Proposal(self.quad, self.direction, self.info)],
            ]) as proposals,
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic()+10)
        self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')
        self.assertEqual(proposals.call_count, 2)

    def test_alternate_geometry_can_find_a_passport_when_primary_finds_no_region(self):
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [], [], [], [self.Proposal(self.quad, self.direction, self.info)], [], [],
            ]) as proposals,
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            reading = self.reader.read([self.page] * 3, self.cfg, time.monotonic() + 10)
        self.assertIsNotNone(reading)
        self.assertEqual((reading.page, reading.name), (1, 'ERIKSSON ANNA MARIA'))
        self.assertEqual([call.kwargs for call in proposals.call_args_list],
                         [{}, {'alternate': True}] * 3)

    def test_rescaling_can_confirm_an_initially_incomplete_ocr_read(self):
        with (
            patch.object(self.reader, '_proposals', return_value=[self.Proposal(self.quad, self.direction, self.info)]),
            patch('fast_mrz.ocr_text', side_effect=[self.first, self.first + '\n' + self.second]),
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic()+10)
        self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')

    def test_weak_printed_text_does_not_block_a_confirmed_passport(self):
        decoy = self.quad * [.5, .5] + [20, 5]
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [self.Proposal(self.quad, self.direction, self.info),
                 self.Proposal(decoy.astype(np.float32), self.direction, None)],
                [self.Proposal(self.quad, self.direction, self.info)],
            ]),
            patch('fast_mrz.ocr_text', side_effect=[
                'ORDINARYPRINTEDTEXT', self.first + '\n' + self.second,
            ]) as ocr,
        ):
            reading = self.reader.read([self.page], self.cfg, time.monotonic()+10)
            self.assertIsNotNone(reading)
            self.assertEqual(reading.name, 'ERIKSSON ANNA MARIA')
            self.assertEqual(ocr.call_count, 2)

    def test_confirmation_checks_all_names_in_the_ocr_response(self):
        different = self.first.replace('ANNA', 'ANNE')
        with (
            patch.object(self.reader, '_proposals', return_value=[self.Proposal(self.quad, self.direction, self.info)]),
            patch('fast_mrz.ocr_text', return_value='\n'.join([self.first, self.second, different])),
        ):
            self.assertIsNone(self.reader.read([self.page], self.cfg, time.monotonic()+10))

    def test_unresolved_second_passport_on_the_same_page_requires_review(self):
        other = (self.quad * [.5, .5] + [20, 5]).astype(np.float32)
        for credible in (False, True):
            with (
                self.subTest(credible=credible),
                patch.object(self.reader, '_proposals', side_effect=[
                    [self.Proposal(self.quad, self.direction, self.info),
                     self.Proposal(other, self.direction, None, credible)],
                    [],
                ]),
                patch('fast_mrz.ocr_text', return_value=self.first) as ocr,
            ):
                with self.assertRaises(AmbiguousMRZ):
                    self.reader.read([self.page], self.cfg, time.monotonic()+10)
                self.assertEqual(ocr.call_count, 0 if credible else 1)

    def test_final_page_cannot_finish_after_the_deadline_and_return_a_name(self):
        current = 90
        visits = 0

        def proposals(page, *, alternate=False):
            nonlocal visits, current
            visits += 1
            if visits == 1:
                return [self.Proposal(self.quad, self.direction, self.info)]
            current = 101
            return []

        with (
            patch('fast_mrz.time.monotonic', side_effect=lambda: current),
            patch.object(self.reader, '_proposals', side_effect=proposals),
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            self.assertIsNone(self.reader.read([self.page, self.page], self.cfg, 100))

    def test_second_passport_on_later_page_requires_review(self):
        number = 'A12345678'
        other = number + checkdigit(number) + self.second[10:43]
        other += checkdigit(other[:10] + other[13:20] + other[21:43])
        other_info = parse_lines([self.first, other])
        with (
            patch.object(self.reader, '_proposals', side_effect=[
                [self.Proposal(self.quad, self.direction, self.info)], [self.Proposal(self.quad, self.direction, other_info)],
            ]) as proposals,
            patch('fast_mrz.ocr_text', return_value=self.first + '\n' + self.second),
        ):
            with self.assertRaises(AmbiguousMRZ):
                self.reader.read([self.page, self.page], self.cfg, time.monotonic()+10)
        self.assertEqual(proposals.call_count, 2)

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
                rotated, matrix = rotated_view(image, turn)
                quads = [cv2.perspectiveTransform(line[None], matrix)[0]
                         for line in (first_line, second_line)]
                text = [(self.first,), (self.second,)]
                empty = [('',), ('',)]
                if turn % 2:
                    quads = [np.roll(line, 2, axis=0) for line in reversed(quads)]
                    text, empty = empty, text
                self.reader.recognizer = Mock(return_value=text + empty)
                with (
                    patch('fast_mrz.find_candidates', return_value=[{'quads': quads}]),
                    patch('fast_mrz.refine_candidate', side_effect=lambda image, candidate: candidate),
                    patch.object(self.reader, '_confirm', return_value=(self.info, False)),
                ):
                    reading = self.reader.read([np.full_like(rotated, 255), rotated], self.cfg,
                                               time.monotonic() + 10)
                self.assertEqual((reading.page, reading.name), (1, 'ERIKSSON ANNA MARIA'))
                np.testing.assert_array_equal(reading.crop, expected)
