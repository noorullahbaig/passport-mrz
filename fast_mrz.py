"""FastMRZ proposals and raw neural reads checked against independent OCR-B."""

import time
from typing import NamedTuple

import cv2
import numpy as np
from fastmrz.detector import find_candidates, refine_candidate, warp_line
from fastmrz.recognizer import LINE_H, LINE_W, Recognizer

from pipeline import AmbiguousMRZ, ProcessingError, Reading, compact_lines, has_detail, ocr_text
from pipeline import parse_lines, passport_pairs, read_name_line, render
from pipeline import same_region, second_line_evidence, warp


class Proposal(NamedTuple):
    quad: np.ndarray
    direction: np.ndarray
    info: tuple | None
    credible: bool = False

    @property
    def resolved(self):
        return bool(self.info and self.info[2])


def prepare_ocr(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return gray, max(1, min(3, 120 / gray.shape[0]))


def scale_ocr(gray, factor):
    return gray if factor == 1 else cv2.resize(
        gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    )


class FastReader:
    def __init__(self):
        self.recognizer = Recognizer()

    def _proposals(self, image, *, alternate=False):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        options = {'iso': True, 'smear': 9} if alternate else {}
        height, width = gray.shape
        strips = []
        regions = []
        for candidate in find_candidates(gray, max_candidates=12, **options):
            original = candidate['quads']
            if len(original) != 2:
                continue
            lines = refine_candidate(gray, candidate)['quads']
            # Refinement can extend its padded rectangle past the source edge.
            if len(lines) != 2 or any(np.any(q <= 1) or np.any(q >= [width-2, height-2]) for q in lines):
                lines = original
            region = cv2.boxPoints(cv2.minAreaRect(np.concatenate(lines)))
            for flipped in (False, True):
                ordered = lines[::-1] if flipped else lines
                strips.extend(warp_line(gray, line, LINE_W, LINE_H, flip=flipped) for line in ordered)
                first_line = ordered[0]
                direction = first_line[1] - first_line[0]
                regions.append((region, -direction if flipped else direction))
        observations = self.recognizer(strips)
        for index, (region, direction) in enumerate(regions):
            first, second = (entry[0] for entry in observations[2*index:2*index+2])
            if first.startswith('V'):
                continue
            evidence = parse_lines([first, second])
            line_two = second_line_evidence(second)
            credible = bool(evidence or read_name_line(first) or (line_two and line_two[1]))
            if credible or (first.startswith('P') and len(first) >= 25 and '<' in first):
                yield Proposal(region, direction, evidence, credible)

    @staticmethod
    def _unresolved_regions(proposals):
        resolved = [proposal.quad for proposal in proposals if proposal.resolved]
        regions = []
        # Prefer the strongest evidence among overlapping observations.
        for candidate in sorted(proposals, key=lambda item: item.credible, reverse=True):
            if candidate.resolved or any(same_region(candidate.quad, quad) for quad in resolved):
                continue
            regions.append(candidate)
            resolved.append(candidate.quad)
        return regions

    @staticmethod
    def _corroborates_region(crop, deadline, ocrb_dir):
        gray, scale = prepare_ocr(crop)
        text = ocr_text(scale_ocr(gray, scale), deadline, ocrb_dir, max_seconds=.5)
        for line in compact_lines(text.splitlines()):
            second = second_line_evidence(line)
            if read_name_line(line) or (second and second[1]):
                return True
        return False

    @staticmethod
    def _confirm(crop, info, deadline, ocrb_dir):
        gray, scale = prepare_ocr(crop)
        for factor in (scale, scale * .85):
            try:
                text = ocr_text(scale_ocr(gray, factor), deadline, ocrb_dir, max_seconds=1)
            except TimeoutError:
                continue
            lines = compact_lines(text.splitlines())
            pairs = list(passport_pairs(lines))
            names = {name for line in lines if (name := read_name_line(line))}
            identities = {pair[2] for pair in pairs if pair[2]}
            if identities - {info[2]}:
                raise AmbiguousMRZ
            if names - {info[:2]}:
                return None, True
            if matching := [pair for pair in pairs if pair[:3] == info[:3]]:
                return max(matching, key=lambda pair: pair[3]), False
        return None, False

    def read(self, pages, cfg, deadline):
        """Return a corroborated result after checking the quick proposals on all pages."""
        search_deadline = min(deadline, time.monotonic() + 10)
        chosen = None
        identities = set()
        credible_unresolved = False
        weak_checks = 0
        for page_index, page in enumerate(pages):
            if time.monotonic() >= search_deadline:
                return None
            low = render(page, cfg.discovery_dpi, cfg)
            if not has_detail(low):
                continue
            try:
                proposals = list(self._proposals(low))
                if (not proposals or self._unresolved_regions(proposals)) and time.monotonic() < search_deadline:
                    proposals.extend(self._proposals(low, alternate=True))
            except (cv2.error, ValueError, RuntimeError):
                return None
            unresolved = self._unresolved_regions(proposals)
            resolved = [proposal for proposal in proposals if proposal.resolved]
            identities.update(proposal.info[:3] for proposal in resolved)
            credible_unresolved |= any(proposal.credible for proposal in unresolved)
            if len(identities) > 1 or (identities and credible_unresolved):
                raise AmbiguousMRZ
            weak = [proposal for proposal in unresolved if not proposal.credible]
            if not weak and (chosen is not None or not resolved):
                continue
            high = render(page, cfg.crop_dpi, cfg)
            factors = np.float32(high.shape[:2][::-1]) / np.float32(low.shape[:2][::-1])
            for proposal in weak:
                if weak_checks >= 3 or time.monotonic() >= search_deadline:
                    return None
                weak_checks += 1
                try:
                    crop = warp(high, proposal.quad * factors, reading_direction=proposal.direction * factors)
                    credible_unresolved |= self._corroborates_region(crop, search_deadline, cfg.ocrb_dir)
                except (TimeoutError, ValueError):
                    return None
                if identities and credible_unresolved:
                    raise AmbiguousMRZ
            for quad, direction, info, _ in resolved:
                if time.monotonic() >= search_deadline:
                    return None
                if chosen is not None:
                    continue
                source_quad = quad * factors
                if np.any(source_quad <= 1) or np.any(source_quad >= np.float32(high.shape[:2][::-1]) - 2):
                    continue
                try:
                    crop = warp(high, source_quad, reading_direction=direction * factors)
                    check, conflict = self._confirm(crop, info, search_deadline, cfg.ocrb_dir)
                except ValueError:
                    continue
                except ProcessingError:
                    if time.monotonic() >= deadline:
                        raise
                    return None
                if conflict:
                    return None
                if check:
                    chosen = Reading(info[0], info[1], crop, page_index, info[2], info[3] or check[3])
        return chosen if time.monotonic() < search_deadline else None
