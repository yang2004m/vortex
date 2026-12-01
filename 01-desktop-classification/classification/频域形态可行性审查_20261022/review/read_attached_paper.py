"""Read the user-supplied paper without modifying it or any experiment."""
from pathlib import Path
import hashlib
import json
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'pdf_reader_deps'))
import pypdfium2 as pdfium

SOURCE = Path(r'D:\EndNote\杂读\附件\Ji_Spectral_Scalpel_Amplifying_Adjacent_Action_Discrepancy_via_Frequency-Selective_Filtering_for_CVPR_2026_paper\Ji_Spectral_Scalpel_Amplifying_Adjacent_Action_Discrepancy_via_Frequency-Selective_Filtering_for_CVPR_2026_paper.pdf')
doc = pdfium.PdfDocument(str(SOURCE))
parts = []
for idx in range(len(doc)):
    page = doc[idx]
    textpage = page.get_textpage()
    parts.append(f'\n===== PAGE {idx + 1} =====\n' + textpage.get_text_range())
    textpage.close()
    page.close()
(HERE / 'attached_paper_extracted.txt').write_text('\n'.join(parts), encoding='utf-8')
metadata = dict(source=str(SOURCE), bytes=SOURCE.stat().st_size,
                sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                pages=len(doc), reader='pypdfium2 5.14.0',
                purpose='read-only methodological review; no training')
(HERE / 'attached_paper_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
for idx in (0, 2, 3):
    if idx < len(doc):
        page = doc[idx]
        bitmap = page.render(scale=1.5)
        bitmap.to_pil().save(HERE / f'paper_page_{idx + 1:02d}.png')
        bitmap.close()
        page.close()
doc.close()
print(json.dumps(metadata, ensure_ascii=False))
