"""Teacher prompt v3 -- checklist-first evidence elicitation.

Drop-in compatible with AuroraAlign-ECPR:

    from src.prompts.teacher_prompts import prompt_for
    prompt_for("checklist", scientific_texts)

Contract kept from v2 (do not break pair_parser.py):
  * one JSON object only, no markdown, no extra prose
  * required keys: winner, evidence_type, evidence, visibility
  * winner in {A, B, tie, uncertain}
  * evidence <= 20 words

Added (optional, pair_parser ignores unknown keys):
  * "pred": {"A": [P1,P2,P3,P4], "B": [P1,P2,P3,P4]}  values in {0,1,-1}
    -1 means "cannot judge from this crop" and is NOT silently equal to 0.

Why checklist-first:
  v2 asks "which region looks more curled". That is a holistic judgement a 4B
  model resolves by brightness/size, because no substitute criterion is given.
  v3 forces four independent, falsifiable visual predicates first, then derives
  the preference arithmetically -- so the preference is auditable and can be
  re-derived offline from teacher.jsonl by validate_contract.py.

All v2 modes are kept verbatim, so one harness can run the A/B mix
(neutral / evidence / knowledge / wrong_knowledge / direct / checklist /
checklist_knowledge) without importing two modules.
"""
from __future__ import annotations

CHECKLIST_CORE = """You are comparing two candidate crops (A = first image, B = second image) from the same all-sky auroral image.
Judge each crop against FOUR visual predicates. Use only what is visible in the crop.

P1 WRAP: does the bright band bend around one local centre by 180 degrees or more?
   0 = only a kink, a step, or a crossing; 1 = winds >=180 deg; -1 = cannot see enough.
P2 SEAM: is there a dark lane INSIDE the bright band, with bright emission on both sides
   and closed/nearly closed ends (two limbs stacked)?
   0 = no; the dark gap opens to the outside sky; 1 = yes; -1 = cannot see.
P3 CORE: is there a dark, emission-depleted core half-enclosed (>=180 deg) by the bright arm?
   0 = no, the dark region is open; 1 = yes; -1 = cannot see.
P4 RAYS: is there a fan of fine striations above the fold / bright knot?
   0 = no; 1 = yes; -1 = cannot see.

Rules:
- Brightness alone, size alone, and position in the frame are NOT evidence.
- A folded arc, a Z-shaped step, or a hook with an OPEN dark bay scores P2=0, P3=0.
- Do not infer motion. Do not assume a complete spiral must exist.
- Then decide: higher P1+P2+P3+P4 wins; if equal, the crop with P2=1 wins; else tie.
- If either crop has mostly -1, answer uncertain.

Return exactly ONE JSON object, no markdown, no text outside JSON:
{"pred":{"A":[P1,P2,P3,P4],"B":[P1,P2,P3,P4]},"winner":"A|B|tie|uncertain","evidence_type":"wrap|seam|core|rays|fold","evidence":"<=20 words naming the decisive predicate","visibility":"clear|partial|poor"}
Example: {"pred":{"A":[1,1,1,0],"B":[0,0,0,0]},"winner":"A","evidence_type":"seam","evidence":"A doubles back with an internal dark seam; B only steps sideways.","visibility":"clear"}"""

CHECKLIST_KNOWLEDGE = """You are comparing two candidate crops (A = first image, B = second image) from the same scientific all-sky auroral image.
Use these morphology descriptions as criteria, NOT as facts about either crop:
{scientific_texts}
Operationalise them with the four predicates below, judging each crop separately.

P1 WRAP: bright band bends around one local centre by >=180 deg? (0/1/-1)
P2 SEAM: dark lane INSIDE the band, bright on both sides, ends closed? (0/1/-1)
P3 CORE: dark depleted core half-enclosed by the bright arm? (0/1/-1)
P4 RAYS: fan of fine striations above the fold? (0/1/-1)

Do not assume either crop satisfies the descriptions. Do not infer motion.
A local hook, partial curl, or arc return may matter even without a complete spiral,
but it does NOT by itself score P2 or P3.
Higher sum wins; tie-break on P2; otherwise tie. Mostly -1 -> uncertain.

Return exactly ONE JSON object:
{"pred":{"A":[P1,P2,P3,P4],"B":[P1,P2,P3,P4]},"winner":"A|B|tie|uncertain","evidence_type":"wrap|seam|core|rays|fold","evidence":"<=20 words","visibility":"clear|partial|poor"}
Example: {"pred":{"A":[1,1,1,0],"B":[0,0,0,0]},"winner":"A","evidence_type":"seam","evidence":"A doubles back with an internal dark seam; B only steps sideways.","visibility":"clear"}"""

# ---------------------------------------------------------------------------
# v2 modes, verbatim. Kept so a single harness can mix v2 and v3 arms and so
# this file is a true drop-in replacement for src/prompts/teacher_prompts.py.
# ---------------------------------------------------------------------------
NEUTRAL = """You are comparing two candidate regions from the same all-sky auroral image.
Image A and Image B are separate candidate crops.
Compare only visible local morphology.
Look for:
- localized arc bending;
- returning or hook-shaped structure;
- compact curl or winding evidence;
- arc continuity;
- misleading crossings;
- diffuse versus structured emission.
Which region has stronger visible evidence of a localized returning or curled auroral structure?
Do not infer temporal motion.
Do not assume a complete spiral must exist.
Do not choose a region merely because it is brighter.
Do not use its position as evidence.
If neither region clearly dominates, answer tie.
If the visual evidence is insufficient, answer uncertain.
Return exactly ONE JSON object with all four keys: winner, evidence_type, evidence, visibility.
No markdown. No text outside JSON. Keep evidence <= 20 words.
Example: {"winner":"A","evidence_type":"localized return","evidence":"A shows a clear returning hook; B does not.","visibility":"clear"}"""

EVIDENCE = """You are comparing two candidate regions from the same all-sky auroral image.
The FIRST image is candidate A; the SECOND image is candidate B.
Compare only evidence that is visibly supported by the crops.
Focus on four evidence types:
1. localized return or fold;
2. concentrated curvature;
3. continuity of the luminous arc;
4. crossing versus genuine winding.
Only the visible evidence in A and B may be used.
Do not infer motion or event-level labels.
Do not assume a complete spiral exists.
If neither candidate has stronger evidence, answer tie.
If the evidence is insufficient, answer uncertain.
Return exactly ONE JSON object with all four keys: winner, evidence_type, evidence, visibility.
No markdown. No text outside JSON. Keep evidence <= 20 words.
Example: {"winner":"A","evidence_type":"localized return","evidence":"A shows a clear returning hook; B does not.","visibility":"clear"}"""

KNOWLEDGE = """You are comparing two candidate regions from the same scientific all-sky auroral image.
Use the following scientific morphology descriptions as comparison criteria, not as facts about either region:
{scientific_texts}
Compare Image A and Image B according to visible evidence related to these descriptions.
Do not assume that either region satisfies the criteria.
Do not infer motion or event-level classification from a single image.
A localized hook, partial curl, or arc return may be relevant even when no complete spiral is visible.
Explain the specific visual difference briefly.
If neither candidate has stronger evidence, answer tie.
If the evidence is inadequate, answer uncertain.
Do not favor brightness, central position, or visual complexity unless it directly supports the specified morphology.
Return exactly ONE JSON object with all four keys: winner, evidence_type, evidence, visibility.
No markdown. No text outside JSON. Keep evidence <= 20 words.
Example: {"winner":"A","evidence_type":"localized return","evidence":"A shows a clear returning hook; B does not.","visibility":"clear"}"""

WRONG_KNOWLEDGE = """You are comparing two candidate regions from the same scientific all-sky auroral image.
Use the following scientific morphology descriptions as comparison criteria, not as facts about either region:
{scientific_texts}
Compare Image A and Image B according to visible evidence related to these descriptions.
Do not assume that either region satisfies the criteria.
Do not infer motion or event-level classification from a single image.
If neither candidate has stronger evidence, answer tie.
If the evidence is inadequate, answer uncertain.
Return exactly ONE JSON object with all four keys: winner, evidence_type, evidence, visibility.
No markdown. No text outside JSON. Keep evidence <= 20 words.
Example: {"winner":"A","evidence_type":"localized return","evidence":"A shows a clear returning hook; B does not.","visibility":"clear"}"""

DIRECT = """You are comparing two candidate regions from the same all-sky auroral image.
Image A is the first crop; Image B is the second crop.
Which candidate is more likely to correspond to the localized auroral target of interest
(a local hook, curl, fold, or arc return) under the human annotation protocol?
Do not use brightness or image position as evidence.
If neither is clearly better, answer tie.
If the evidence is insufficient, answer uncertain.
Return exactly ONE JSON object with all four keys: winner, evidence_type, evidence, visibility.
No markdown. No text outside JSON. Keep evidence <= 20 words.
Example: {"winner":"A","evidence_type":"localized return","evidence":"A shows a clear returning hook; B does not.","visibility":"clear"}"""

MODES = ("neutral", "evidence", "knowledge", "wrong_knowledge", "direct",
         "checklist", "checklist_knowledge")

UNJUDGEABLE = -1
MAX_UNJUDGEABLE = 2  # 3 or more -1 out of 4 -> "mostly -1" -> uncertain


def prompt_for(mode: str, scientific_texts: str = "") -> str:
    if mode == "neutral":
        return NEUTRAL
    if mode == "evidence":
        return EVIDENCE
    if mode == "knowledge":
        return KNOWLEDGE.replace("{scientific_texts}", scientific_texts)
    if mode == "wrong_knowledge":
        return WRONG_KNOWLEDGE.replace("{scientific_texts}", scientific_texts)
    if mode == "direct":
        return DIRECT
    if mode == "checklist":
        return CHECKLIST_CORE
    if mode == "checklist_knowledge":
        return CHECKLIST_KNOWLEDGE.replace("{scientific_texts}", scientific_texts)
    raise ValueError(mode)


def derived_winner(pred_a, pred_b, visibility="clear"):
    """Recompute the preference from a predicate vector pair.

    Must stay identical to validate_contract.derived_winner, otherwise the
    winner_mismatch audit number is meaningless.
    """
    if visibility in ("poor", "low"):
        return "uncertain"
    if pred_a.count(UNJUDGEABLE) > MAX_UNJUDGEABLE or pred_b.count(UNJUDGEABLE) > MAX_UNJUDGEABLE:
        return "uncertain"
    sa = sum(1 for v in pred_a if v == 1)
    sb = sum(1 for v in pred_b if v == 1)
    if sa > sb:
        return "A"
    if sb > sa:
        return "B"
    # tie-break on P2 (seam) -- the least forgeable predicate
    if pred_a[1] == 1 and pred_b[1] != 1:
        return "A"
    if pred_b[1] == 1 and pred_a[1] != 1:
        return "B"
    return "tie"
