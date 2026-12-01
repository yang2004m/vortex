"""Record observed tool-session termination; no training/inference/restart."""
import app
root=app.ROOT/'runs/20261111_194139_445977/real_text_comparison_20261111_220310_666696'
events=[app.json.loads(s) for s in (root/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
app.write(root/'user_handoff_receipt.json',dict(
    status='STOPPED_AT_USER_REQUEST',reason='User requested manual execution: 代码我跑',
    tool_session=70984,tool_exit_code=1,pid=25464,
    fully_reported_images=sum(e['stage']=='REAL_IMAGE_COMPLETE' for e in events),
    encoder_started=sum(e['batch_items'] for e in events if e['stage']=='ENCODE_BEGIN'),
    encoder_completed=sum(e['batch_items'] for e in events if e['stage']=='ENCODE_END'),
    optimizer_updates=0,automatic_restart=False,
    note='Tool Ctrl+C terminated the process; any pending batch remains unmatched, not counted completed. Existing caches and partial results preserved.'))
print('User handoff recorded. No forward or update executed.')
