"""多模态知识库。流程：图像卡/文献卡 → 分角色建索引 → 过滤后检索。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .storage import digest, json_read, jsonl_read, observation_date, open_rgb, save_npz, stable_digest

INDEX_VERSION = 1


@dataclass(frozen=True)
class Card:
    id: str
    role: str
    text: str
    caption: str
    tight: Path | None = None
    context: Path | None = None
    date: str | None = None
    event: str | None = None
    source_sha: str | None = None
    source: str | None = None

    def audit(self) -> dict:
        return {
            "id": self.id, "role": self.role, "text": self.text, "caption": self.caption,
            "tight": str(self.tight) if self.tight else None,
            "context": str(self.context) if self.context else None, "date": self.date,
            "event": self.event, "source_sha256": self.source_sha, "source": self.source,
        }


def read_cards(image_cards: Path, text_cards: list[Path]) -> dict[str, Card]:
    cards = {}
    image_roles = {"strong": "positive", "contrast": "lookalike", "artifact": "background",
                   "candidate": "uncertain", "insufficient": "insufficient"}
    for row in jsonl_read(image_cards):
        description = " ".join(str(row.get(key, "")) for key in (
            "evidence", "counterevidence", "context_rule")).strip()
        card = Card(
            id=row["id"], role=image_roles[row["grade"]], text=description,
            caption=str(row.get("evidence", "")),
            tight=(image_cards.parent / row["files"]["tight"]).resolve(),
            context=(image_cards.parent / row["files"]["context"]).resolve(),
            date=row.get("date_from_filename") or observation_date(row["filename"]),
            event=row.get("event_id"), source_sha=row.get("source_sha256"),
            source=row.get("source_relative_to_workspace"),
        )
        if card.id in cards:
            raise ValueError(f"重复图像卡编号: {card.id}")
        cards[card.id] = card
    for path in text_cards:
        for row in jsonl_read(path):
            if row.get("scope") != "single_frame":
                continue
            body = row.get("text_zh") or row["text_en"]
            if row["card_id"] in cards:
                raise ValueError(f"重复文献卡编号: {row['card_id']}")
            source = "; ".join(row[key] for key in ("doi", "locator", "source_url") if row.get(key))
            # 英文原有摘要用于向量查询，提示仍保留中文描述及出处。
            role = "context" if row.get("view") in {"context", "cross_tile", "whole_frame"} else "rule"
            cards[row["card_id"]] = Card(row["card_id"], role, body, row.get("text_en") or body,
                                         source=source)
    return cards


def role_gallery(cards: dict[str, Card]) -> dict[str, Card]:
    """检索候选资格与知识库存储分开，未判定案例保留供人工审阅。"""
    return {key: card for key, card in cards.items()
            if card.role in {"positive", "lookalike", "background", "rule", "context"}}


def read_event_map(path: Path | None) -> dict[str, str]:
    mapping = json_read(path) if path else {}
    if not isinstance(mapping, dict) or any(
        not isinstance(day, str) or len(day) != 8 or not day.isdigit()
        or not isinstance(event, str) or not event.strip() for day, event in mapping.items()
    ):
        raise ValueError("事件表需要为 YYYYMMDD → 非空 event_id 的 JSON 对象。")
    return mapping


@dataclass(frozen=True)
class Exclusions:
    date: str | None
    event: str | None
    source_sha: str
    other_dates: frozenset[str] = frozenset()
    # 有正式训练日期白名单时，未知日期的图片卡一并排除。
    allowed_dates: frozenset[str] | None = None

    def reason(self, card: Card, events: dict[str, str]) -> str | None:
        if card.role in {"rule", "context"}:
            return None
        if card.source_sha and card.source_sha == self.source_sha:
            return "same_sha256"
        if card.date and (card.date == self.date or card.date in self.other_dates):
            return "same_or_excluded_date"
        if self.event and self.event in {card.event, events.get(card.date)}:
            return "same_event"
        if self.allowed_dates is not None and card.date not in self.allowed_dates:
            return "outside_training_dates"
        return None


def gallery_key(cards: dict[str, Card], embedding_signature: str) -> str:
    records = []
    for card in cards.values():
        snapshot = card.audit()
        if card.tight:
            snapshot["tight_sha256"] = digest(card.tight)
            snapshot["context_sha256"] = digest(card.context)
        records.append(snapshot)
    return stable_digest([INDEX_VERSION, embedding_signature, records])


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("检索向量必须非零且有限。")
    return vectors / norms


def weighted_views(tight: np.ndarray, wide: np.ndarray, tight_weight: float = 0.7) -> np.ndarray:
    """紧裁剪保留局部形态，宽裁剪以较小权重提供背景。"""
    wide_weight = 0.3 if tight_weight == 0.7 else 1 - tight_weight
    return normalize(tight_weight * tight + wide_weight * wide)


@dataclass
class Gallery:
    cards: dict[str, Card]
    base: np.ndarray
    adapted: np.ndarray
    key: str

    @classmethod
    def load_or_build(cls, path: Path, cards: dict[str, Card], encoder, key: str, *, tight_weight: float = 0.7):
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                if str(archive["key"].item()) == key and archive["ids"].tolist() == list(cards):
                    return cls(cards, archive["base"], archive["adapted"], key)
        if not cards:
            raise ValueError("知识库无可检索的正向例、对照或文献。")
        rows = []
        for card in cards.values():
            if card.tight:
                rows.extend([{"image": open_rgb(card.tight)}, {"image": open_rgb(card.context)}])
            else:
                rows.extend([{"text": card.caption}, {"text": card.caption}])
        base, adapted = encoder.encode(rows)
        base = weighted_views(base[::2], base[1::2], tight_weight)
        adapted = weighted_views(adapted[::2], adapted[1::2], tight_weight)
        save_npz(path, key=key, ids=list(cards), base=base, adapted=adapted)
        return cls(cards, base, adapted, key)

    def retrieve(self, base: np.ndarray, adapted: np.ndarray, budgets: dict,
                 exclusions: Exclusions, events: dict[str, str]) -> tuple[list[Card], dict]:
        """原始形态空间找反例，适配空间找语义支持。异类分数不直接比较。"""
        scores_base = self.base @ base
        scores_adapted = self.adapted @ adapted
        available = {role: [] for role in budgets}
        rejected = []
        for index, card in enumerate(self.cards.values()):
            if reason := exclusions.reason(card, events):
                rejected.append({"id": card.id, "reason": reason})
                continue
            role = "rule" if card.role == "context" and "context" not in budgets else card.role
            if role in available:
                scores = scores_base if role in {"lookalike", "background"} else scores_adapted
                available[role].append({"id": card.id, "score": float(scores[index])})
        selected = []
        for role, pool in available.items():
            pool.sort(key=lambda hit: (-hit["score"], hit["id"]))
            selected.extend(self.cards[hit["id"]] for hit in pool[:budgets[role]])
        return selected, {"selected": [card.audit() for card in selected],
                          "rankings": available, "excluded": rejected}


def fixed_references(cards: dict[str, Card], ids: list[str], exclusions: Exclusions, events: dict):
    chosen, excluded = [], []
    for key in ids:
        card = cards[key]
        if reason := exclusions.reason(card, events):
            excluded.append({"id": key, "reason": reason})
        else:
            chosen.append(card)
    return chosen, {"selected": [card.audit() for card in chosen], "excluded": excluded}
