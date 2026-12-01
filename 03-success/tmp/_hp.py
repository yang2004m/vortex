import json, glob, os
for f in sorted(glob.glob(r"D:\success\AuroraAlign-MSP\checkpoints\full\A7\fold*_seed0.json")):
    d = json.load(open(f, encoding="utf-8"))
    print(os.path.basename(f), d["hparams"], "best_epoch", d["best_epoch"], "best_inner", round(d["best_inner"],4),
          "n_train_regions", d["n_train_regions"], "n_pairs", d["n_pairs"], "mode", d["mode"])
