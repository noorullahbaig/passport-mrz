import json
from pathlib import Path
import tempfile
import unittest

from tests import benchmark
from tests.test_pipeline import A, B, EXPECTED, OTHER_A, OTHER_B, OCRB_DIR, fixture, same_page


@unittest.skipUnless((OCRB_DIR / 'ocrb.traineddata').is_file(), 'OCR-B model not installed')
class BenchmarkTests(unittest.TestCase):
    def test_benchmark_evaluates_verified_passports_and_ambiguous_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            amb_pdf = tmp_path / 'ambiguous.pdf'
            amb_pdf.write_bytes(same_page((A, B), (OTHER_A, OTHER_B)))
            ok_pdf = tmp_path / 'ok.pdf'
            ok_pdf.write_bytes(fixture('raster'))
            manifest = tmp_path / 'manifest.json'
            manifest.write_text(json.dumps([
                {'id': 'S001', 'pdf': 'ambiguous.pdf', 'name': None, 'expected_outcome': 'review', 'verified': True},
                {'id': 'S002', 'pdf': 'ok.pdf', 'name': EXPECTED, 'expected_page': 2, 'verified': True},
            ]))
            res = benchmark.evaluate(manifest, OCRB_DIR)
            statuses = {c['id']: (c['status'], c['reason'], c['exact']) for c in res['cases']}
            self.assertEqual(statuses['S001'], ('review', 'ambiguous', True))
            self.assertEqual(statuses['S002'], ('ok', None, True))
            self.assertEqual(res['totals']['verified_exact_names'], 1)
            self.assertEqual(res['totals']['incorrect_accepted_names'], 0)
            self.assertEqual(res['totals']['complete_upright_crops'], 1)


if __name__ == '__main__':
    unittest.main()
