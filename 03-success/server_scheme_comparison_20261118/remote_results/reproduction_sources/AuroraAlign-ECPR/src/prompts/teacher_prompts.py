"""Teacher comparison prompts (A/B image order is explicit)."""
from __future__ import annotations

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
    raise ValueError(mode)
