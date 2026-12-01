# Codex native ASI audit

This directory has no image or text inference client. Qwen, AuroraAlign inference,
embedding similarity and external visual APIs are not used.

The current Codex session directly inspected target/context/full-image sheets and
authored the decisions in `results/codex_native_vision_20261113/decisions/`.
The exact deployed Codex model ID is not exposed. All decisions are unverified.

From `D:/success`, with Python and Pillow installed:

```powershell
python AuroraAlign/src/native_vision_audit/prepare_native.py
python AuroraAlign/src/native_vision_audit/save_native.py
python AuroraAlign/src/native_vision_audit/finalize_native.py
```

Preparation re-renders existing source geometry without changing source images.
Serialization expands explicit Codex-authored per-image text-ID verdicts, validates
them and exports results. `remaining` means the author explicitly assigned every
unlisted text ID to that status; it is not a label-to-text heuristic.
Finalization verifies source hashes and organizes workflow flags. It requires the
saved native repeat records; it does not repeat image understanding itself.

Running these scripts does **not** independently reproduce visual reasoning or
create fresh annotations. New images must actually be shown to a multimodal
session before adding decisions. See the result report for resolution limitations,
non-independent repeat checks and instability of fine-grained labels.

No training code, checkpoint, split or source annotation is modified. No output is
expert ground truth or eligible for training without separate expert approval and
split-aware review.
