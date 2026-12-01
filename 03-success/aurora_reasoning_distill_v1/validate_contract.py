"""Contract validator for teacher prompt v3 outputs (stdlib only, no torch).

Usage:
    python validate_contract.py teacher.jsonl            # score a run
    python validate_contract.py --selftest               # check the parser logic

Checks, in order:
  1. response parses as one JSON object (no markdown fence, no prose)
  2. required keys winner/evidence_type/evidence/visibility present
  3. winner in {A,B,tie,uncertain}
  4. evidence <= 20 words
  5. pred present, shape 2x4, values in {0,1,-1}
  6. winner agrees with derived_winner(pred_a, pred_b, visibility)
     -> disagreement rate is the key audit number: a high rate means the model
        is not actually using the checklist, and the prompt must be tightened.
"""
from __future__ import annotations

import json
import sys

REQUIRED = {"winner", "evidence_type", "evidence", "visibility"}
VALID_WINNERS = {"A", "B", "tie", "uncertain"}


def derived_winner(pa, pb, visibility="clear"):
    """Keep byte-identical in behaviour to teacher_prompt_v3.derived_winner."""
    if visibility in ("poor", "low"):
        return "uncertain"
    # "mostly -1" means the crop was not judgeable; must not be scored as 0s.
    if pa.count(-1) > 2 or pb.count(-1) > 2:
        return "uncertain"
    sa, sb = pa.count(1), pb.count(1)
    if sa > sb:
        return "A"
    if sb > sa:
        return "B"
    if pa[1] == 1 and pb[1] != 1:
        return "A"
    if pb[1] == 1 and pa[1] != 1:
        return "B"
    return "tie"


def check(obj, require_pred=True):
    errs = []
    if not isinstance(obj, dict):
        return ["not_a_dict"]
    missing = REQUIRED - set(obj)
    if missing:
        errs.append("missing:" + ",".join(sorted(missing)))
    w = str(obj.get("winner", "")).strip()
    if w not in VALID_WINNERS:
        errs.append("bad_winner:%r" % w)
    ev = str(obj.get("evidence", ""))
    if len(ev.split()) > 20:
        errs.append("evidence_too_long:%d" % len(ev.split()))
    if obj.get("visibility") not in ("clear", "partial", "poor"):
        errs.append("bad_visibility:%r" % obj.get("visibility"))
    pred = obj.get("pred")
    if pred is None and not require_pred:
        # v2 baseline prompts do not ask for a predicate vector by design
        return errs
    if not isinstance(pred, dict) or set(pred) != {"A", "B"}:
        errs.append("pred_shape")
        return errs
    for k in ("A", "B"):
        v = pred.get(k)
        if not isinstance(v, list) or len(v) != 4:
            errs.append("pred_len_" + k)
        elif any(x not in (0, 1, -1) for x in v):
            errs.append("pred_value_" + k)
    if errs:
        return errs
    dw = derived_winner(pred["A"], pred["B"], obj.get("visibility"))
    obj["_derived"] = dw
    if dw != w:
        errs.append("winner_mismatch:%s!=%s" % (w, dw))
    return errs


def score(path):
    n = ok = mism = 0
    fails = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                rec = json.loads(line)
            except Exception:
                fails["json"] = fails.get("json", 0) + 1
                continue
            raw = rec.get("response") or rec.get("text") or rec
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    fails["json"] = fails.get("json", 0) + 1
                    continue
            errs = check(raw)
            if not errs:
                ok += 1
            else:
                for e in errs:
                    k = e.split(":")[0]
                    fails[k] = fails.get(k, 0) + 1
                if any(e.startswith("winner_mismatch") for e in errs):
                    mism += 1
    print("rows              : %d" % n)
    print("contract-valid    : %d (%.1f%%)" % (ok, 100.0 * ok / max(n, 1)))
    print("winner_mismatch   : %d (%.1f%%)  <- low is good; near 0 means the model uses the checklist" % (mism, 100.0 * mism / max(n, 1)))
    print("failures          :", fails or "{}")


def selftest():
    good = {"pred": {"A": [1, 1, 1, 0], "B": [0, 0, 0, 0]}, "winner": "A",
            "evidence_type": "seam", "evidence": "A doubles back with an internal seam; B only steps.",
            "visibility": "clear"}
    assert check(good) == [], check(good)

    bad = dict(good, winner="B")
    assert any(e.startswith("winner_mismatch") for e in check(bad))

    bad2 = {"pred": {"A": [1, 1], "B": [0, 0]}, "winner": "A", "evidence_type": "x",
            "evidence": "y", "visibility": "clear"}
    assert "pred_len_A" in check(bad2)

    # mostly -1 must collapse to uncertain, not be scored as 0
    unj = {"pred": {"A": [1, -1, -1, -1], "B": [0, 0, 0, 0]}, "winner": "uncertain",
           "evidence_type": "fold", "evidence": "A largely unjudgeable.", "visibility": "partial"}
    assert check(unj) == [], check(unj)
    assert derived_winner([1, -1, -1, -1], [0, 0, 0, 0], "partial") == "uncertain"

    # poor visibility always wins over the arithmetic
    assert derived_winner([1, 1, 1, 1], [0, 0, 0, 0], "poor") == "uncertain"

    # tie-break on P2 when sums are equal
    assert derived_winner([1, 1, 0, 0], [1, 0, 0, 0]) == "A"
    assert derived_winner([1, 0, 0, 0], [1, 1, 0, 0]) == "B"
    assert derived_winner([1, 0, 0, 0], [0, 1, 0, 0]) == "B"

    # the two modules must agree, or winner_mismatch is meaningless
    try:
        import teacher_prompt_v3 as t3
    except ImportError:
        t3 = None
    if t3 is not None:
        import itertools
        for pa in itertools.product((1, 0, -1), repeat=4):
            for pb in itertools.product((1, 0, -1), repeat=4):
                for vis in ("clear", "partial", "poor"):
                    a = derived_winner(list(pa), list(pb), vis)
                    b = t3.derived_winner(list(pa), list(pb), vis)
                    assert a == b, (pa, pb, vis, a, b)

    print("selftest OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) > 1:
        score(sys.argv[1])
    else:
        print(__doc__)
