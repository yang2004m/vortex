"""Analyze document.xml to map WMF objects to paragraphs and figure positions."""
import zipfile
import os
import json
from xml.etree import ElementTree as ET

MAIN_DOCX = r"D:\Study\Elsevier\PPCAM_1.06.docx"
SUPP_DOCX = r"D:\Study\Elsevier\PPCAM_Supplementary Information (1).docx"

WNS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture',
    'v': 'urn:schemas-microsoft-com:vml',
    'o': 'urn:schemas-microsoft-com:office:office',
    'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
}

def analyze_docx(docx_path, label):
    print(f"\n{'='*60}")
    print(f"Analyzing: {os.path.basename(docx_path)} ({label})")
    print(f"{'='*60}")

    with zipfile.ZipFile(docx_path, 'r') as z:
        doc_xml = z.read('word/document.xml')
        root = ET.fromstring(doc_xml)

    paragraphs = root.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')

    png_mapping = []
    wmf_mapping = []

    for p_idx, p in enumerate(paragraphs):
        # Get paragraph text
        text_runs = []
        for run in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}r'):
            for t in run.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                text_runs.append(t.text or '')
        para_text = ''.join(text_runs).strip()

        # Look for drawings (images)
        drawings = p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing')
        for d_idx, drawing in enumerate(drawings):
            blips = drawing.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
            for blip in blips:
                embed_id = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
                if embed_id:
                    # Check if it's PNG or WMF via naming convention
                    # We need the rels file for exact mapping
                    pass

        # Look for objects (OLE/WMF embeddings)
        objects = p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}object')
        for o_idx, obj in enumerate(objects):
            # Check OLEObject
            ole_elems = obj.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}OLEObject')
            shapes = obj.findall('.//{urn:schemas-microsoft-com:vml}shape')
            imagedatas = obj.findall('.//{urn:schemas-microsoft-com:vml}imagedata')
            for ole in ole_elems:
                ole_id = ole.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
                if ole_id:
                    pass

    # Read rels file
    with zipfile.ZipFile(docx_path, 'r') as z:
        rels_xml = z.read('word/_rels/document.xml.rels')
        rels_root = ET.fromstring(rels_xml)

    rels = {}
    for rel in rels_root:
        rid = rel.get('Id')
        target = rel.get('Target')
        rtype = rel.get('Type')
        rels[rid] = {'target': target, 'type': rtype}

    # Map images to their positions
    # First, let's find all <wp:inline> or <wp:anchor> elements
    drawings_info = []
    for p_idx, p in enumerate(paragraphs):
        # Get text
        text_runs = []
        for run in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}r'):
            for t in run.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                text_runs.append(t.text or '')
        para_text = ''.join(text_runs).strip()

        # Find all drawings with their rId
        for elem in p.iter():
            if elem.tag in ('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing',
                           '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}object'):
                # Look deeper for blip/image references
                for blip in elem.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}blip'):
                    embed = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
                    if embed and embed in rels:
                        target = rels[embed]['target']
                        fname = os.path.basename(target)
                        is_png = fname.lower().endswith('.png')
                        is_wmf = fname.lower().endswith('.wmf')
                        record = {
                            'paragraph_idx': p_idx,
                            'paragraph_text': para_text[:200],
                            'rId': embed,
                            'filename': fname,
                            'full_target': target,
                            'type': 'png' if is_png else 'wmf' if is_wmf else 'other'
                        }
                        drawings_info.append(record)
                        if is_png:
                            print(f"  PNG: p[{p_idx}] rId={embed} -> {fname} | '{para_text[:100]}'")
                        elif is_wmf:
                            print(f"  WMF: p[{p_idx}] rId={embed} -> {fname} | '{para_text[:100]}'")

                # Also check OLEObject references
                for ole in elem.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}OLEObject'):
                    ole_id = ole.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
                    if ole_id and ole_id in rels:
                        target = rels[ole_id]['target']
                        record = {
                            'paragraph_idx': p_idx,
                            'paragraph_text': para_text[:200],
                            'rId': ole_id,
                            'filename': os.path.basename(target),
                            'full_target': target,
                            'type': 'ole'
                        }

    # Now create the mapping summary
    print(f"\n--- Summary for {label} ---")
    png_items = [d for d in drawings_info if d['type'] == 'png']
    wmf_items = [d for d in drawings_info if d['type'] == 'wmf']

    print(f"\nPNG images ({len(png_items)}):")
    for item in png_items:
        print(f"  Paragraph {item['paragraph_idx']}: {item['filename']}")

    print(f"\nWMF objects ({len(wmf_items)}):")
    # Group by paragraph
    from collections import defaultdict
    wmf_by_para = defaultdict(list)
    for item in wmf_items:
        wmf_by_para[item['paragraph_idx']].append(item['filename'])

    for p_idx in sorted(wmf_by_para.keys()):
        fnames = wmf_by_para[p_idx]
        text = wmf_items[0]['paragraph_text'] if wmf_items else ''
        print(f"  Paragraph {p_idx}: {fnames}")

    return drawings_info, wmf_by_para

main_drawings, main_wmf_para = analyze_docx(MAIN_DOCX, "main")
supp_drawings, supp_wmf_para = analyze_docx(SUPP_DOCX, "supplementary")

print("\n\nDone analysis.")
