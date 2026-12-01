# Independent training artifact subaudit

PASS_COMPLETED_ARMS_PENDING_FOURTH

Independent training artifact integrity and paired-sequence audit only; not final P2, selection qualification, or efficacy acceptance.

CPU only; optimizer updates performed: 0. Binding: `8e36c09a14e59edf36e936920ffb6e256cfc2c1715f86028c7c05c2723422941`; entries: 5921.

| Arm | Steps | Checkpoint/optimizer/RNG/strict CPU reload | Final SHA256 |
|---|---:|---|---|
| G0A0 | 1500 | PASS | `e599f432048402d6bd7dc1c838d44e7ec59628cd4bba91fa4fb012d579f521e9` |
| G1A0 | 1500 | PASS | `79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a` |
| G0A1 | 1500 | PASS | `b3013ee817af649baa82ed1eeec45f87c23e0dda988168f2194d9706fef604c6` |

Pending arms: {"G1A1": {"status": "running", "completed_steps": 1400, "planned_steps": 1500}}

All 1500 detection metadata records and 750 auxiliary records per complete arm were checked. Nine detection batches and six synthetic auxiliary batches were regenerated. Common/public data, G pairs, and A masks were compared over the full sequence.

P1 mechanism PASS is bound unchanged; its four nonformal updates establish implementation/resume behavior only. Full binding verification is recorded separately in p2_training_binding.json.

Actual command: `D:\CodexEnvs\classification\python.exe -B review/p2_training_audit.py`
Expected/recorded result exit code: 0.

Findings: []

This subaudit does not approve effect size, confirmation, final P2, figure review, export/font checks, or final acceptance.
