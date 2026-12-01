import json, time
from pathlib import Path
from modelscope import snapshot_download
root = Path('/root/autodl-tmp/qwen')
for name in ['Qwen3-VL-8B-Instruct', 'Qwen3-VL-Embedding-2B']:
    for attempt in range(5):
        try:
            print('DOWNLOADING', name, flush=True)
            snapshot_download('Qwen/' + name, local_dir=str(root/'models'/name))
            print('DONE', name, flush=True)
            break
        except Exception as e:
            print(type(e).__name__, str(e), flush=True)
            if attempt == 4: raise
            time.sleep(5)
(root/'download.done').touch()
