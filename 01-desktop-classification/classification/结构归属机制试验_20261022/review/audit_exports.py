"""Audit actual exported files and actual MiKTeX PDF fonts, without rendering."""
from pathlib import Path
import json
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FONT_TOOL = Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert FONT_TOOL.is_file()
    rows = []
    bases = [ROOT/'review/preflight_visual/preflight_geometry',
             ROOT/'reports/figures/paired_results', ROOT/'reports/figures/fixed_case']
    for base in bases:
        for suffix in ('.png', '.pdf', '.svg', '_gray.png'):
            path = Path(str(base) + suffix)
            assert path.is_file() and path.stat().st_size > 0, path
            record = dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                          sha256=sha(path))
            if path.suffix == '.png':
                with Image.open(path) as im:
                    im.load()
                    record.update(pixels=im.size, mode=im.mode, dpi=im.info.get('dpi'))
                    assert min(im.size) > 1000
                    assert im.info.get('dpi', (0, 0))[0] >= 299
            elif path.suffix == '.svg':
                tree = ET.parse(path)
                record['text_elements'] = len(tree.findall('.//{http://www.w3.org/2000/svg}text'))
                assert record['text_elements'] > 0, 'SVG text must remain editable'
            else:
                run = subprocess.run([str(FONT_TOOL), str(path)], capture_output=True)
                stdout = run.stdout.decode('utf-8', errors='replace')
                stderr = run.stderr.decode('utf-8', errors='replace')
                record.update(pdffonts_exit=run.returncode, pdffonts_stdout=stdout,
                              pdffonts_stderr=stderr)
                assert run.returncode == 0, record
                assert 'Type 3' not in stdout and 'Type3' not in stdout
                lines = [s for s in stdout.splitlines()[2:] if s.strip()]
                assert lines and all('TrueType' in line for line in lines), stdout
                assert all('yes' in line for line in lines), 'Embedded fonts required'
                record['font_type3_present'] = False
            rows.append(record)
    output = dict(status='PASS', scope='File-format and actual font-tool audit, not visual inspection',
                  audit_script_sha256=sha(Path(__file__)), font_tool=str(FONT_TOOL),
                  font_tool_sha256=sha(FONT_TOOL), checked_files=len(rows), files=rows)
    destination = ROOT/'review/export_audit.json'
    assert not destination.exists(), 'Keep earlier audit receipts'
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(status='PASS', checked_files=len(rows), pdfs=3), indent=2))


if __name__ == '__main__':
    main()
