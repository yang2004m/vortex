"""Read-only verification of the exact saved run before user-authorized continuation."""
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import torch


supplement = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(supplement / 'code'))
from training import TrainConfig, scan_existing_split, input_digest, source_hashes


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


pause = read(supplement / 'pause_record.json')
latest = Path(pause['latest_checkpoint'])
assert sha256(latest) == pause['latest_sha256'], 'Paused latest checkpoint changed'
assert sha256(pause['best_checkpoint']) == pause['best_sha256'], 'Paused best checkpoint changed'
payload = torch.load(latest, map_location='cpu', weights_only=False)
config = TrainConfig(**read(latest.parent / 'resolved_config.json'))
identity = {key: value for key, value in asdict(config).items() if key != 'resume'}
assert payload['identity'] == identity, 'Saved training configuration changed'
rows = scan_existing_split(config.data_root)
provenance = dict(data_sha256=input_digest(rows), source_hashes=source_hashes(),
                  preserved_existing_split=True, no_generalization_claim=True)
assert payload['provenance'] == provenance, 'Input data or source signature changed'
assert payload['epoch'] == pause['completed_epoch'] == 53
assert payload['variant'] == 'spatial_channel' and payload['seed'] == 42
assert len(payload['history']) == 53
assert all(key in payload for key in ('model', 'optimizer', 'scheduler', 'scaler', 'rng'))
assert config.epochs == 100 and config.batch_size == config.microbatch_size == 8
result = dict(passed=True, verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
              latest_checkpoint=str(latest), latest_sha256=pause['latest_sha256'],
              resume_from_epoch=54, variant=payload['variant'], seed=payload['seed'],
              data_sha256=provenance['data_sha256'], source_sha256=provenance['source_hashes'],
              original_configuration_preserved=True, optimizer_scheduler_scaler_rng_present=True)
(supplement / 'review' / 'resume_verification.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, ensure_ascii=True))
