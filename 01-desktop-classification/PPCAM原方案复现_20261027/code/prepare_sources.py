"""Read-only source inventory and a reproducible date-separated split proposal."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
import re
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PROJECT = WORKSPACE / "classification"
DATA = PROJECT / "data" / "Aurora-tscam调整后"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def csvout(p, rows):
    assert rows
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    for d in ("source_snapshot/legacy_models", "data", "review", "results", "logs"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    assert not (ROOT / 'review/source_inventory.json').exists(), 'Existing preparation is immutable; make a new attempt.'
    sources = []
    files = {
        PROJECT / "VIT/models/Deit.py": "source_snapshot/legacy_models/Deit.py",
        PROJECT / "VIT/models/VIT.py": "source_snapshot/legacy_models/VIT.py",
        PROJECT / "VIT/1225最新的train.py": "source_snapshot/original_train.py",
        PROJECT / "TS-CAM/lib/models/deit.py": "source_snapshot/historical_ppcam_and_no_psam.py",
        PROJECT / "VIT/result/p2_440_22/trainlog.txt": "source_snapshot/historical_trainlog.txt",
        PROJECT / "VIT/result/p2_440_22/model_best.pth": "source_snapshot/historical_model_best.pth",
        PROJECT / "_docx_review/PPCAM_1.06.pdf": "source_snapshot/PPCAM_1.06.pdf",
        WORKSPACE / "2026_Patch_Pattern_Coupled_Attention_Map_for_Weakly_Supervised_Localization_of_Aurora_Vortex_Structures/main.tex": "source_snapshot/manuscript_main.tex",
        PROJECT / "data/Aurora/box.txt": "source_snapshot/historical_reference_boxes.txt",
    }
    for original, relative in files.items():
        target = ROOT / relative
        before = sha(original)
        shutil.copyfile(original, target)
        assert sha(target) == before
        sources.append({"source": str(original), "snapshot": relative, "sha256": before,
                        "bytes": original.stat().st_size})
    assert sha(ROOT/'source_snapshot/historical_model_best.pth') == 'f82099d596dd2f74b73eb4949aae4602b195e83a7c0e47e4d920043aece1c4e5'
    (ROOT / "source_snapshot/legacy_models/__init__.py").write_text('"""Isolated unmodified legacy source modules."""\n', encoding='utf-8')

    rows = []
    original_counts = defaultdict(Counter)
    frame_splits, date_splits = defaultdict(set), defaultdict(set)
    for split in ('train', 'val'):
        for label in ('0', '1'):
            for p in sorted((DATA/split/label).glob('*.jpg')):
                m = re.search(r'N(\d{8})G\d{6}', p.stem)
                assert m is not None, str(p)
                frame, date = m.group(0), m.group(1)
                variant = p.stem[:m.start()].rstrip('_') or 'original'
                rows.append({"source_id": f"S{len(rows)+1:05d}", "source_path": str(p), "sha256": sha(p),
                             "original_split": split, "class_label": int(label), "filename": p.name,
                             "original_frame": frame, "date": date, "variant": variant,
                             "bytes": p.stat().st_size})
                original_counts[split][label] += 1
                frame_splits[frame].add(split)
                date_splits[date].add(split)
    assert len(rows) == 5475
    assert {k: dict(v) for k,v in original_counts.items()} == {'train': {'0':1922,'1':2458},'val':{'0':460,'1':635}}
    assert len({r['sha256'] for r in rows}) == len(rows)
    csvout(ROOT/'data/original_5475_manifest.csv', rows)

    # The new split is a proposal. It does not pretend to be the lost original paper split.
    date_rows = defaultdict(list)
    for r in rows:
        date_rows[r['date']].append(r)
    ordered_dates = sorted(date_rows, key=lambda d: hashlib.sha256(('PPCAM-date-split-v1|26|'+d).encode()).hexdigest())
    reachable = {0: ()}
    for date in ordered_dates:
        n = len(date_rows[date])
        for total, path in sorted(list(reachable.items()), reverse=True):
            new = total+n
            if new <= 603 and new not in reachable:
                reachable[new] = path+(date,)
    assert 603 in reachable, 'Could not allocate exactly603 whole-date records.'
    validation_dates = set(reachable[603])
    proposal = [dict(r, proposed_split='val' if r['date'] in validation_dates else 'train') for r in rows]
    val = [r for r in proposal if r['proposed_split']=='val']
    train = [r for r in proposal if r['proposed_split']=='train']
    assert len(val)==603 and len(train)==4872
    assert not ({r['date'] for r in val} & {r['date'] for r in train})
    assert not ({r['original_frame'] for r in val} & {r['original_frame'] for r in train})
    assert not ({r['sha256'] for r in val} & {r['sha256'] for r in train})
    assert {r['class_label'] for r in val} == {0,1}
    csvout(ROOT/'data/proposed_4872_train_603_val.csv', proposal)
    csvout(ROOT/'data/proposed_moves.csv', [r for r in proposal if r['original_split'] != r['proposed_split']])

    # Optional stress examples are reserved-source only and never inflate independent image counts.
    originals = sorted([r for r in val if r['variant']=='original'], key=lambda r:r['sha256'])
    assert len(originals) >= 12
    stress = []
    for r in originals[:12]:
        for name, details in [('horizontal_flip', {'axis':'horizontal'}), ('brightness_0_9', {'factor':0.9})]:
            stress.append({"parent_source_id":r['source_id'], "parent_sha256":r['sha256'],
                           "parent_original_frame":r['original_frame'], "date":r['date'], "transform":name,
                           "parameters":json.dumps(details,sort_keys=True), "role":"validation_stress_not_independent",
                           "semantic_label_confirmation":"pending_expert_check", "included_in_main603":False})
    csvout(ROOT/'data/validation_stress_proposal.csv', stress)

    # Read original PDF using the installed local PDF skill dependency, without conversion or source edits.
    sys.path.insert(0, str(WORKSPACE/'paper_review_qwen3vl_20261026/deps'))
    from pypdf import PdfReader
    reader=PdfReader(str(ROOT/'source_snapshot/PPCAM_1.06.pdf'))
    text='\n\n'.join(f'PAGE {i+1}\n'+(page.extract_text() or '') for i,page in enumerate(reader.pages))
    (ROOT/'review/original_pdf_text.txt').write_text(text,encoding='utf-8')

    inventory={
        "state":"SOURCE_SNAPSHOT_AND_SPLIT_PROPOSAL_READY_NOT_TRAINING",
        "time_local":datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope":"Original PPCAM method first; paper dataset identity and exact numerical claims not recovered",
        "source_manifest":sources,"source_data_root":str(DATA),"original_images":len(rows),
        "original_counts":{k:dict(v) for k,v in original_counts.items()},
        "original_frame_groups":len(frame_splits),"original_dates":len(date_splits),
        "original_cross_split_frames":sum(len(s)>1 for s in frame_splits.values()),
        "original_cross_split_dates":sum(len(s)>1 for s in date_splits.values()),
        "paper_declared_train":5475,"paper_declared_validation":603,"paper_declared_total":6078,
        "additional_unique_observation_files_found":0,
        "proposed_counts":{"train":len(train),"val":len(val)},
        "proposed_validation_class_counts":dict(Counter(str(r['class_label']) for r in val)),
        "proposed_train_class_counts":dict(Counter(str(r['class_label']) for r in train)),
        "proposed_validation_frames":len({r['original_frame'] for r in val}),
        "proposed_train_frames":len({r['original_frame'] for r in train}),
        "proposed_validation_dates":len(validation_dates),"proposed_train_dates":len(date_rows)-len(validation_dates),
        "proposed_cross_split_frames":0,"proposed_cross_split_dates":0,"proposed_cross_split_SHA":0,
        "proposed_moved_to_train":sum(r['original_split']=='val' and r['proposed_split']=='train' for r in proposal),
        "proposed_moved_to_val":sum(r['original_split']=='train' and r['proposed_split']=='val' for r in proposal),
        "stress_proposed_variants":len(stress),"stress_proposed_parent_frames":12,
        "stress_variants_generated":0,"images_moved_or_overwritten":0,"new_training_updates":0,
        "automatic_localization_F1_enabled":False,"fresh_training_started":False,
        "proposed_split_hash":sha(ROOT/'data/proposed_4872_train_603_val.csv'),
        "proposed_split_is_original_paper_split":False,"proposed_split_is_new_blind_test":False,
        "selection_policy":"Whole dates in SHA256 seeded date order; deterministic first-reachable subset sum603; no predictions used",
        "pdf_pages":len(reader.pages),"source_files_unchanged":True,
    }
    for e in sources:
        assert sha(Path(e['source']))==e['sha256']
    dump(ROOT/'review/source_inventory.json',inventory)
    print(json.dumps({k:v for k,v in inventory.items() if k!='source_manifest'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
