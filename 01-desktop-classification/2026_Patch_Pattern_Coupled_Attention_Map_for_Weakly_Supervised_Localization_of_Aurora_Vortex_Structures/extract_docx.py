"""Extract DOCX contents: XML, media files, and text."""
import zipfile
import os
import shutil
import json
from xml.etree import ElementTree as ET

MAIN_DOCX = r"D:\Study\Elsevier\PPCAM_1.06.docx"
SUPP_DOCX = r"D:\Study\Elsevier\PPCAM_Supplementary Information (1).docx"
DST = r"D:\Study\Elsevier\converted_latex"

def extract_docx(docx_path, label):
    """Extract media and document.xml from a DOCX file."""
    print(f"\n{'='*60}")
    print(f"Extracting: {os.path.basename(docx_path)} ({label})")
    print(f"{'='*60}")

    with zipfile.ZipFile(docx_path, 'r') as z:
        # List all files
        all_files = z.namelist()
        print(f"Total files in archive: {len(all_files)}")

        # Extract media files
        media_files = [f for f in all_files if f.startswith('word/media/')]
        png_files = [f for f in media_files if f.lower().endswith('.png')]
        wmf_files = [f for f in media_files if f.lower().endswith('.wmf')]
        emf_files = [f for f in media_files if f.lower().endswith('.emf')]
        other_media = [f for f in media_files if not (f.lower().endswith(('.png','.wmf','.emf')))]

        print(f"  PNG files: {len(png_files)}")
        for pf in png_files:
            print(f"    - {os.path.basename(pf)} ({z.getinfo(pf).file_size} bytes)")
        print(f"  WMF files: {len(wmf_files)}")
        for wf in wmf_files:
            print(f"    - {os.path.basename(wf)} ({z.getinfo(wf).file_size} bytes)")
        print(f"  EMF files: {len(emf_files)}")
        for ef in emf_files:
            print(f"    - {os.path.basename(ef)} ({z.getinfo(ef).file_size} bytes)")
        if other_media:
            print(f"  Other media: {other_media}")

        # Copy media to appropriate directories
        wmf_main_dir = os.path.join(DST, "source_equations_wmf", "main")
        wmf_supp_dir = os.path.join(DST, "source_equations_wmf", "supplementary")
        fig_main_dir = os.path.join(DST, "figures", "main")
        fig_supp_dir = os.path.join(DST, "figures", "supplementary")

        # Extract all media
        wmf_dest = wmf_main_dir if label == "main" else wmf_supp_dir
        fig_dest = fig_main_dir if label == "main" else fig_supp_dir

        for f in media_files:
            if f.endswith('/') or f.endswith('\\'):
                continue  # skip directory entries
            bname = os.path.basename(f)
            if not bname:
                continue
            dest_dir = wmf_dest if f.lower().endswith(('.wmf','.emf')) else fig_dest
            dest_path = os.path.join(dest_dir, bname)
            with z.open(f) as src_f:
                with open(dest_path, 'wb') as dst_f:
                    dst_f.write(src_f.read())

        print(f"  Extracted media to {wmf_dest} and {fig_dest}")

        # Parse document.xml
        doc_xml = z.read('word/document.xml')
        root = ET.fromstring(doc_xml)

        # Namespaces
        ns = {
            'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
            'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
            'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
            'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
            'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture',
            'v': 'urn:schemas-microsoft-com:vml',
            'o': 'urn:schemas-microsoft-com:office:office',
            'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
        }

        # Extract all paragraphs with text
        paragraphs = []
        for i, p in enumerate(root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')):
            para_text_parts = []
            # Get all text runs
            for run in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}r'):
                t_elements = run.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')
                for t in t_elements:
                    text = t.text or ''
                    para_text_parts.append(text)

            full_text = ''.join(para_text_parts)

            # Check for embedded objects / drawings
            drawings = p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing')
            objects = p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}object')
            pict_elems = p.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pict')

            if drawings or objects or pict_elems:
                # Check for WMF/EMF references
                for drawing in drawings:
                    # Look for blip elements that reference images
                    blips = drawing.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
                    for blip in blips:
                        embed = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
                        if embed:
                            pass  # Will be linked via rels file

            if full_text.strip() or drawings or objects or pict_elems:
                has_object = bool(drawings) or bool(objects) or bool(pict_elems)
                paragraphs.append({
                    'index': i,
                    'text': full_text.strip(),
                    'has_object': has_object
                })

        # Parse relationships
        rels_xml = z.read('word/_rels/document.xml.rels')
        rels_root = ET.fromstring(rels_xml)
        rels = {}
        for rel in rels_root:
            rel_id = rel.get('Id')
            rel_target = rel.get('Target')
            rel_type = rel.get('Type')
            rels[rel_id] = {'target': rel_target, 'type': rel_type}

        # Save extracted data
        output = {
            'label': label,
            'paragraph_count': len(paragraphs),
            'paragraphs': paragraphs,
            'relationships': {k: v for k, v in rels.items()},
            'png_files': [os.path.basename(f) for f in png_files],
            'wmf_files': [os.path.basename(f) for f in wmf_files],
            'emf_files': [os.path.basename(f) for f in emf_files],
        }

        # Save document.xml for reference
        xml_out = os.path.join(DST, f"document_{label}.xml")
        with open(xml_out, 'wb') as f:
            f.write(doc_xml)
        print(f"  Saved document XML: {xml_out}")

        # Save rels
        rels_out = os.path.join(DST, f"rels_{label}.xml")
        with open(rels_out, 'wb') as f:
            f.write(rels_xml)
        print(f"  Saved rels XML: {rels_out}")

        # Save paragraphs as JSON
        json_out = os.path.join(DST, f"paragraphs_{label}.json")
        with open(json_out, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"  Saved paragraphs: {json_out}")

        return output

# Extract both
main_data = extract_docx(MAIN_DOCX, "main")
supp_data = extract_docx(SUPP_DOCX, "supplementary")

print("\n\nDone extracting both DOCX files.")
print(f"Main: {main_data['paragraph_count']} paragraphs, {len(main_data['wmf_files'])} WMF, {len(main_data['png_files'])} PNG")
print(f"Suppl: {supp_data['paragraph_count']} paragraphs, {len(supp_data['wmf_files'])} WMF, {len(supp_data['png_files'])} PNG")
