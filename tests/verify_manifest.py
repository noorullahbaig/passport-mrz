"""Interactive local CLI for an authorized human to verify MRZ ground-truth labels.

Opens each unverified passport document (or localized MRZ crop preview) locally on macOS
so the reviewer can transcribe the exact printed MRZ name (not the visual biodata name),
source page, and expected outcome into `.local-eval/manifest.json` (`chmod 600`).
No network calls or external services are used.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess


def save_manifest(path: Path, entries: list[dict]):
    path.write_text(json.dumps(entries, indent=2))
    os.chmod(path, 0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('.local-eval/manifest.json'))
    parser.add_argument('--candidates', type=Path, default=Path('.local-eval/verification_candidates.json'))
    parser.add_argument('--case', help='Verify a single anonymous case ID (e.g. P001)')
    parser.add_argument('--open-doc', action='store_true', default=True,
                        help='Open the local document in macOS Quick Look / Preview during review')
    parser.add_argument('--no-open-doc', dest='open_doc', action='store_false')
    args = parser.parse_args()

    if not args.manifest.exists():
        raise SystemExit(f'Manifest not found: {args.manifest}. Run tests/prepare_local_manifest.py first.')

    entries = json.loads(args.manifest.read_text())
    hints = {}
    if args.candidates.exists():
        hints = json.loads(args.candidates.read_text())

    pending = [
        e for e in entries
        if (args.case and e['id'] == args.case) or (not args.case and not e.get('verified'))
    ]
    print(f'Total cases: {len(entries)} | Pending verification: {len(pending)}')
    if not pending:
        return

    print('\nInstructions:')
    print(' - Transcribe the name strictly from the visible TD3 MRZ line 1 (PRIMARY SECONDARY1 SECONDARY2).')
    print(' - Replace `<` fillers with single spaces; do NOT use the visual biodata field if it differs.')
    print(' - Enter `NONE` if the document has no readable passport MRZ (ineligible / unreadable / multi-passport).')
    print(' - Enter `s` to skip for now, or `q` to save and quit.\n')

    for entry in pending:
        cid = entry['id']
        doc_path = (args.manifest.parent / (entry.get('file') or entry['pdf'])).resolve()
        hint = hints.get(cid, {})
        suggested_name = hint.get('candidate_name')
        suggested_page = hint.get('candidate_page')
        crop_path = hint.get('crop_preview_path')

        print(f'=== {cid} ({entry.get("format")}, {entry.get("pages")} pages, {entry.get("submission_category")}) ===')
        ql_proc = None
        target_to_open = Path(crop_path) if (crop_path and Path(crop_path).exists()) else doc_path
        if args.open_doc and target_to_open.exists():
            ql_proc = subprocess.Popen(
                ['qlmanage', '-p', str(target_to_open)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        try:
            prompt_hint = f' [Enter to accept "{suggested_name}"]' if suggested_name else ''
            raw = input(f'  Visible MRZ name{prompt_hint} (or NONE / o=open full doc / s=skip / q=quit): ').strip()
            if raw.lower() == 'o' and doc_path.exists():
                subprocess.run(['open', str(doc_path)], check=False)
                raw = input(f'  Visible MRZ name{prompt_hint} (or NONE / s=skip / q=quit): ').strip()
            if raw.lower() == 'q':
                break
            if raw.lower() == 's':
                continue
            if raw == '' and suggested_name:
                mrz_name = suggested_name
            elif raw.upper() == 'NONE':
                mrz_name = None
            else:
                mrz_name = ' '.join(raw.upper().split())

            if mrz_name is not None:
                if entry.get('format') == 'PDF':
                    page_default = str(suggested_page or 1)
                    p_raw = input(f'  Source PDF page (1-{entry["pages"]}) [{page_default}]: ').strip()
                    entry['expected_page'] = int(p_raw) if p_raw else int(page_default)
                else:
                    entry['expected_page'] = 1
                entry['name'] = mrz_name
                entry['expected_outcome'] = 'ok'
            else:
                out_raw = input('  Expected non-ok outcome (review / not_found / input_error) [review]: ').strip()
                entry['name'] = None
                entry['expected_page'] = None
                entry['expected_outcome'] = out_raw or 'review'

            notes = input('  Optional quality/verification note (Enter for none): ').strip()
            if notes:
                entry['verification_notes'] = notes
            entry['verified'] = True
            save_manifest(args.manifest, entries)
            print(f'  Saved verified entry for {cid}.\n')
        finally:
            if ql_proc is not None and ql_proc.poll() is None:
                ql_proc.terminate()

    verified_now = sum(1 for e in entries if e.get('verified'))
    print(f'Verification session saved ({verified_now}/{len(entries)} verified).')


if __name__ == '__main__':
    main()
