"""Streamlined FastMRZ localization and CTC recognition with targeted OCR-B verification."""

import time
from typing import NamedTuple

import cv2
import numpy as np
from fastmrz.detector import find_candidates, refine_candidate, warp_line
from fastmrz.recognizer import LINE_H, LINE_W, Recognizer

from pipeline import (
    AmbiguousMRZ,
    ProcessingError,
    Reading,
    compact_lines,
    has_detail,
    ocr_text,
    parse_lines,
    passport_pairs,
    read_name_line,
    render_discovery,
    render_highres,
    same_region,
    second_line_evidence,
    warp,
)


class Proposal(NamedTuple):
    quad: np.ndarray
    direction: np.ndarray
    info: tuple | None
    name_only: tuple | None = None
    credible: bool = False

    @property
    def resolved(self) -> bool:
        return bool(self.info and self.info[2])


def prepare_ocr(crop: np.ndarray):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return gray, max(1.0, min(3.0, 120.0 / gray.shape[0]))


def scale_ocr(gray: np.ndarray, factor: float) -> np.ndarray:
    return gray if factor == 1 else cv2.resize(
        gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    )


class FastReader:
    def __init__(self):
        self.recognizer = Recognizer()

    def _proposals(self, image: np.ndarray, *, alternate: bool = False):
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
            if len(lines) != 2 or any(np.any(q <= 1) or np.any(q >= [width - 2, height - 2]) for q in lines):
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
            first, second = (entry[0] for entry in observations[2 * index:2 * index + 2])
            if first.startswith('V'):
                continue
            evidence = parse_lines([first, second])
            name_only = read_name_line(first)
            line_two = second_line_evidence(second)
            credible = bool(evidence or name_only or (line_two and line_two[1]))
            if credible or (first.startswith('P') and len(first) >= 25 and '<' in first):
                yield Proposal(region, direction, evidence, name_only, credible)

    @staticmethod
    def _unresolved_regions(proposals):
        resolved = [proposal.quad for proposal in proposals if proposal.resolved]
        regions = []
        for candidate in sorted(proposals, key=lambda item: item.credible, reverse=True):
            if candidate.resolved or any(same_region(candidate.quad, quad) for quad in resolved):
                continue
            regions.append(candidate)
            resolved.append(candidate.quad)
        return regions

    @staticmethod
    def _confirm(crop: np.ndarray, expected_name: tuple, expected_identity: str | None, deadline: float, ocrb_dir: str):
        gray, scale = prepare_ocr(crop)
        base_img = scale_ocr(gray, scale)

        def try_variant(img):
            text = ocr_text(img, deadline, ocrb_dir, max_seconds=1.2)
            lines = compact_lines(text.splitlines())
            pairs = list(passport_pairs(lines))
            names = {name for line in lines if (name := read_name_line(line))}
            identities = {pair[2] for pair in pairs if pair[2]}
            if expected_identity is not None and any(
                ident != expected_identity and ident[3:] != expected_identity[3:]
                for ident in identities
            ):
                raise AmbiguousMRZ
            if expected_identity is not None and (identities - {expected_identity}):
                return None, True
            if names - {expected_name}:
                return None, True
            if expected_identity is not None:
                matching = [pair for pair in pairs if pair[:3] == (*expected_name, expected_identity)]
            else:
                # Credible neural line-1 name with line-2 miss: require OCR-B valid TD3 identity.
                matching = [pair for pair in pairs if pair[:2] == expected_name and pair[2] is not None]
            if matching:
                return max(matching, key=lambda pair: pair[3]), False
            return None, False

        # Fast path: raw grayscale at nominal and 0.85x scales.
        for factor in (scale, scale * 0.85):
            try:
                match, conflict = try_variant(scale_ocr(gray, factor))
            except TimeoutError:
                continue
            if conflict:
                return None, True
            if match:
                return match, False

        # Targeted recovery path: only executed if raw grayscale fails to confirm.
        sigma = max(15.0, base_img.shape[0] * 0.15)
        bg = cv2.GaussianBlur(base_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg_norm = np.clip(
            base_img.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 225.0,
            0, 255,
        ).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(base_img)
        _, otsu = cv2.threshold(base_img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        for img in (bg_norm, clahe, otsu, scale_ocr(gray, scale * 0.70)):
            if time.monotonic() >= deadline:
                break
            try:
                match, conflict = try_variant(img)
            except TimeoutError:
                continue
            if conflict:
                return None, True
            if match:
                return match, False
        return None, False

    def read(self, pages, cfg, deadline):
        """Scan all pages once and return Reading, 'incomplete', 'unconfirmed', or None."""
        confirmed = []
        identities = set()
        credible_unresolved = False
        localized_any = False
        incomplete = False
        highres_cache = {}

        try:
            for page_index, page in enumerate(pages):
                if time.monotonic() >= deadline:
                    incomplete = True
                    break

                low = render_discovery(page, cfg)
                if not has_detail(low):
                    continue

                try:
                    primary = list(self._proposals(low))
                except (cv2.error, ValueError, RuntimeError):
                    continue

                proposals = list(primary)
                alt_ran = False
                if (not proposals or self._unresolved_regions(proposals)) and time.monotonic() < deadline:
                    try:
                        proposals.extend(self._proposals(low, alternate=True))
                        alt_ran = True
                    except (cv2.error, ValueError, RuntimeError):
                        pass

                def try_confirm(prop_list):
                    nonlocal incomplete
                    confirmable = [p for p in prop_list if p.resolved or p.name_only]
                    if not confirmable:
                        return False
                    if page_index not in highres_cache:
                        highres_cache[page_index] = render_highres(page, cfg)
                    high = highres_cache[page_index]
                    factors = np.float32(high.shape[:2][::-1]) / np.float32(low.shape[:2][::-1])
                    hi_bounds = np.float32(high.shape[:2][::-1]) - 2

                    ordered = sorted(confirmable, key=lambda x: (x.resolved, x.credible), reverse=True)
                    for p in ordered:
                        if time.monotonic() >= deadline:
                            incomplete = True
                            return False
                        source_quad = p.quad * factors
                        if np.any(source_quad <= 1) or np.any(source_quad >= hi_bounds):
                            continue
                        try:
                            crop = warp(high, source_quad, reading_direction=p.direction * factors)
                            exp_name = p.info[:2] if p.info else p.name_only
                            exp_id = p.info[2] if p.info else None
                            check, conflict = self._confirm(crop, exp_name, exp_id, deadline, cfg.ocrb_dir)
                        except AmbiguousMRZ:
                            raise
                        except (ValueError, TimeoutError, ProcessingError):
                            continue
                        if conflict:
                            continue
                        if check:
                            strong = bool((p.info and p.info[3]) or check[3])
                            confirmed.append(Reading(check[0], check[1], crop, page_index, check[2], strong))
                            return True
                    return False

                page_confirmed = try_confirm(proposals)
                if not page_confirmed and not alt_ran and not incomplete and time.monotonic() < deadline:
                    try:
                        alt_props = list(self._proposals(low, alternate=True))
                    except (cv2.error, ValueError, RuntimeError):
                        alt_props = []
                    proposals.extend(alt_props)
                    page_confirmed = try_confirm(alt_props)

                for p in proposals:
                    if p.credible or p.resolved or p.name_only:
                        localized_any = True

                unresolved = self._unresolved_regions(proposals)
                resolved = [p for p in proposals if p.resolved]
                identities.update(p.info[:3] for p in resolved)
                credible_unresolved |= any(p.credible for p in unresolved)

                if len(identities) > 1 or (identities and credible_unresolved and not page_confirmed):
                    raise AmbiguousMRZ
                if incomplete:
                    break
        finally:
            highres_cache.clear()

        if incomplete or time.monotonic() >= deadline:
            return 'incomplete'
        if confirmed:
            if len({(r.encoded, r.identity) for r in confirmed}) > 1:
                raise AmbiguousMRZ
            return max(confirmed, key=lambda r: r.strong)
        if localized_any:
            return 'unconfirmed'
        return None
