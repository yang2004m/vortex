"""Future evidence-data interface; no auto labels or GPU calls."""
def validate(record,training_ids):
    assert record['image_id'] in training_ids,'Development/test cannot become evidence training'
    assert record['judgment'] in ['yes','no','uncertain']
    assert record['human_confirmed'] is True and record['annotator'].strip()
    assert record['image_sha256'] and record['annotation_revision']>=1
    assert record['completeness'] in ['complete','partial','unknown']
    assert record['evidence_origin']=='image_specific_human_confirmed','Generic copied flow is not per-image evidence'
    assert record['visible_fact'].strip()
    assert record['knowledge_version_sha256']
    if record['judgment']=='uncertain':assert record['uncertainty_reason'].strip()
    # Unobserved attributes and unannotated candidates are never filled in as negatives.
    return True
