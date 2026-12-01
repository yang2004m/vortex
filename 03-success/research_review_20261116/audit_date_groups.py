"""Read-only source audit; normalize calendar metadata without inferring events."""
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'AuroraAlign-HVRG/runs/corrected_v2/results/phase0/calendar_day_audit.csv'
OUT = Path(__file__).resolve().parent

def normalize(value):
    value = str(value).strip()
    if re.fullmatch(r'\d{8}\.0', value):
        value = value[:-2]
    if not re.fullmatch(r'\d{8}', value):
        return None
    try:
        datetime.strptime(value, '%Y%m%d')
        return value
    except ValueError:
        return None

def main():
    with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    grouped = defaultdict(list)
    conflicts = []
    unknown = []
    for row in rows:
        calendar = normalize(row['calendar_day'])
        metadata = normalize(row['date_group'])
        if calendar and metadata and calendar != metadata:
            conflicts.append(row)
        day = calendar or metadata
        if day:
            grouped[day].append(row)
        else:
            unknown.append(row['image_id'])
    crossing = {day: records for day, records in sorted(grouped.items())
                if len({r['outer_fold'] for r in records}) > 1}
    result = {
        'source': str(SOURCE),
        'scope': 'Saved HVRG corrected_v2 calendar audit table only',
        'rows': len(rows),
        'raw_date_group_count': len({r['date_group'] for r in rows}),
        'normalized_known_calendar_days': len(grouped),
        'normalized_calendar_days_crossing_outer_folds': len(crossing),
        'rows_on_crossing_days': sum(map(len, crossing.values())),
        'unknown_date_image_ids': unknown,
        'conflicting_calendar_and_metadata_dates': conflicts,
        'crossing_days': crossing,
        'interpretation': 'Violation of calendar-day isolation after metadata normalization; not proof of same-event duplication or quantified performance inflation. Source dates still require provenance verification.'
    }
    OUT.mkdir(exist_ok=True)
    target = OUT / 'normalized_date_audit.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'crossing_days'}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
