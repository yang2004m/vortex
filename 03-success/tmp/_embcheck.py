import sys, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:/success/aurora_qwen_embedding_study/src")
import numpy as np
from pathlib import Path
from load_qwen_embedding import Qwen3VLEmbeddingEncoder

txt = Path(r"D:/success/tmp/qwen_vn_output.txt").read_text(encoding="utf-8")
blocks = re.split(r"\[([VN])(\d)\]", txt)
items = []
for i in range(1, len(blocks), 3):
    tag, k, body = blocks[i], blocks[i+1], blocks[i+2]
    m = re.search(r"--- P1 description.*?---\n(.*?)\n--- P2", body, re.S)
    if m:
        items.append((f"{tag}{k}", m.group(1).strip()))
print("parsed:", [t for t, _ in items])

enc = Qwen3VLEmbeddingEncoder(r"D:/success/Qwen3-VL-Embedding-2B", dtype="float16",
                              max_length=2048, min_pixels=4096, max_pixels=262144,
                              cache_dir=r"D:/success/tmp/_embcache", attn_implementation="sdpa")
X = enc.encode_texts([d for _, d in items], batch_size=4, kind="desc")
X = X / np.linalg.norm(X, axis=-1, keepdims=True)
S = X @ X.T
n = len(items)
off = S[~np.eye(n, dtype=bool)]
print(f"\npairwise cosine of the 10 generated descriptions: mean={off.mean():.4f} "
      f"min={off.min():.4f} max={off.max():.4f}")
lab = np.array([1 if t.startswith("V") else 0 for t, _ in items])
within = [S[i,j] for i in range(n) for j in range(i+1,n) if lab[i]==lab[j]]
between = [S[i,j] for i in range(n) for j in range(i+1,n) if lab[i]!=lab[j]]
print(f"  within-class (V-V and N-N): mean={np.mean(within):.4f}")
print(f"  between-class (V-N)       : mean={np.mean(between):.4f}   gap={np.mean(within)-np.mean(between):+.4f}")

# can nearest-neighbour on the description classify V vs N?
correct = 0
print("\nnearest neighbour of each description:")
for i in range(n):
    order = [j for j in np.argsort(-S[i]) if j != i]
    nn = order[0]
    ok = lab[nn] == lab[i]
    correct += ok
    print(f"  {items[i][0]} -> {items[nn][0]} (sim {S[i,nn]:.4f})  {'ok' if ok else 'WRONG'}")
print(f"nearest-neighbour class agreement: {correct}/{n} = {correct/n:.2f}  (chance ~0.44)")
