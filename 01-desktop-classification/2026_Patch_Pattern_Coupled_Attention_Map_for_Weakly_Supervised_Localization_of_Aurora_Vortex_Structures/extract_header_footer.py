"""Extract headers, footnotes, endnotes from DOCX to find author emails and manuscript ID."""
import zipfile
from xml.etree import ElementTree as ET

MAIN_DOCX = r"D:\Study\Elsevier\PPCAM_1.06.docx"
SUPP_DOCX = r"D:\Study\Elsevier\PPCAM_Supplementary Information (1).docx"

WNS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

def extract_all_text(docx_path, label):
    print(f"\n{'='*60}")
    print(f"Extracting ALL text from: {label}")
    print(f"{'='*60}")

    with zipfile.ZipFile(docx_path, 'r') as z:
        # Check all XML files in word/
        for name in sorted(z.namelist()):
            if name.endswith('.xml') or name.endswith('.rels'):
                continue
            if name.startswith('word/') and not name.startswith('word/media/') and not name.startswith('word/embeddings/'):
                print(f"\n--- {name} ---")
                try:
                    content = z.read(name).decode('utf-8', errors='replace')
                    # Extract all text content
                    root = ET.fromstring(content.encode('utf-8'))
                    for t_elem in root.iter(f'{{{WNS}}}t'):
                        if t_elem.text:
                            print(t_elem.text, end='')
                except Exception as e:
                    print(f"  [Error: {e}]")

        # Specifically check header XMLs
        for name in z.namelist():
            if 'header' in name.lower() or 'footer' in name.lower():
                print(f"\n--- {name} ---")
                try:
                    content = z.read(name).decode('utf-8', errors='replace')
                    root = ET.fromstring(content.encode('utf-8'))
                    for t_elem in root.iter(f'{{{WNS}}}t'):
                        if t_elem.text:
                            print(t_elem.text, end='')
                    # Also check paragraphs
                    print("\n[Paragraph structure:]")
                    for p in root.iter(f'{{{WNS}}}p'):
                        texts = []
                        for t in p.iter(f'{{{WNS}}}t'):
                            if t.text:
                                texts.append(t.text)
                        if texts:
                            print(f"  P: {''.join(texts)}")
                except Exception as e:
                    print(f"  [Error: {e}]")

            if 'footnote' in name.lower() or 'endnote' in name.lower():
                print(f"\n--- {name} ---")
                try:
                    content = z.read(name).decode('utf-8', errors='replace')
                    root = ET.fromstring(content.encode('utf-8'))
                    for p in root.iter(f'{{{WNS}}}p'):
                        texts = []
                        for t in p.iter(f'{{{WNS}}}t'):
                            if t.text:
                                texts.append(t.text)
                        if texts:
                            print(f"  {''.join(texts)}")
                except Exception as e:
                    print(f"  [Error: {e}]")

extract_all_text(MAIN_DOCX, "main")
