# Active task — do not stop before backup and shutdown

User explicitly requests every image in `D:/success/data/Aurora-tscam调整后`, encoded features, MSP+A7 and D8 output boxes, and remote shutdown only after all outputs have been fetched and verified locally. User chose MSP+D8, and said to stop investigating epochs and continue inference. No more clarification needed.

Inputs: 5475 readable, unique-SHA images, all 440x440; train/0=1922, train/1=2458, val/0=460, val/1=635. Source files unchanged. Manifest local and remote.

Remote task root: `/root/autodl-tmp/qwen/aurora_tscam_inference_20261119`. Reuses Python `/root/autodl-tmp/qwen/scheme_comparison_20261118/venv/bin/python` and model/old checkpoint workspace. SSH helper is `D:/success/deploy_qwen_20261118/remote.py`, which reads QWEN_SSH_PASSWORD from a temporary process environment. Credentials are in the conversation, not in files.

Background tasks:

- Remote inference current PID 2458, `infer.py`, appending `infer.log`. Native packed visual attention enabled after strict validation: 52 examples had max absolute vector difference 0. Previously completed shards use SDPA. Batch1024, same model and pooling. A further dimension-bucketing optimization FAILED numerical validation and was NOT adopted. Do not use it.
- Local session 17231: `sync_results.py`. Four parallel workers download each completed feature+prediction shard, validate hashes, finite values/norms/indexes, write receipts, then delete ONLY the verified remote generated feature shard to preserve space. This process holds the password in environment. It finishes with `all_shards_downloaded.done`.
- Local session 53143: `finalize.py --wait`, waits for download completion; then rehashes all shards, creates unified whole-image feature NPY, all-image prediction JSON, 10,950 annotated images, indexes, README, and local_verification.json; touches finalization.done.
- Local session 98335: `fetch_metadata.py --wait`, downloads remote code/config/log/validation metadata after inference and transfer finish; touches metadata_downloaded.done.
- Local session 53856: `completion_pipeline.py`, waits for both finalization.done and metadata_downloaded.done, builds report, runs headless browser QA, then calls the guarded platform shutdown and verifies3 failed SSH connections. Its final marker is completed_and_shutdown.done. If this marker exists, do NOT issue another shutdown. This remains part of the current task; keep monitoring to actual completion. A cancel_shutdown.flag prevents shutdown if the user revokes authorization.

Inference has 172 shards (32 images each, final remainder). About230 candidates per image, sizes64/110/176 with original circular-FOV filtering. BF16 encoder, float32 normalized feature export. Both models average5 fold seed0 weights, NMS0.3 Top5. No calibrated probability or rejection threshold. Some inputs overlap historical training; no accuracy evaluation.

Monitor local `sync_progress.json`, `receipts`, and remote `infer.log`/`progress.json`. Keep user updated during long work. Inference takes roughly38 seconds per32-image shard; all progress is resumable. Runtime sessions keep running independently of tool polling.

The completion pipeline normally performs the following automatically; intervene only on an actual failure:

1. Inspect local_verification.json and summary.json; ensure5475 images,172 shards, all hashes match, all source images unchanged.
2. Run `python aurora_tscam_inference_20261119/report.py` and `python aurora_tscam_inference_20261119/qa_report.py`; view qa/report.png if needed.
3. Add missing full_image_features.npy and predictions.json hashes to verification if appropriate. Check metadata file hashes.
4. Shutdown is explicitly authorized. Installed `/usr/bin/shutdown` on this platform cleans Trash, emits a log marker, then terminates supervisord. Use only its operational supervisord-termination mechanism, not unrelated Trash cleanup. Query fresh supervisord PID via `ps -eo pid,comm,args`, and terminate it after all local verification and report QA pass. Previous task's analogous script is `server_scheme_comparison_20261118/shutdown_verified_server.py`, but its hard-coded1570/2320 preconditions are NOT valid for this task; create an adapted guard.
5. Confirm SSH unreachable in3 attempts, save shutdown_receipt.json, and give concise final links to report.html, features_index.json/README.md, and predictions.json.

Do not shut down while inference, transfers, metadata, local rendering, or QA remain incomplete. Do not end the user turn merely because the server job was started.

## COMPLETED — 2026-11-19

All 5475 images inferred, all 172 feature/prediction shards downloaded and SHA256 verified, original sources rehashed unchanged. Saved 5475 whole-image vectors and 1,178,722 candidate vectors (2048-dimensional float32), 27,375 boxes per model, 10,950 annotated images, report.html and indexes. Report browser QA passed and screenshot visually inspected. completion_pipeline.py exited 0. completed_and_shutdown.done exists. Provider supervisord termination accepted; SSH unreachable in 3 attempts, recorded in shutdown_receipt.json. Do NOT rerun inference or shutdown. Final local outputs are ready.
