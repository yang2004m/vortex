"""端到端推理。流程：检索 → Qwen/DINO 定位 → 候选检索 → Qwen 复核。"""

from dataclasses import asdict, dataclass
from pathlib import Path
import time

from PIL import ImageDraw

from .adapters import Dino, Embedder, Instruct, index_identity, loaded
from .candidates import Proposal, choose_tiles, dino_proposals, merge_proposals
from .config import Config
from .geometry import tiles_for, wider
from .knowledge import (Exclusions, Gallery, fixed_references, gallery_key, read_cards, role_gallery,
                        weighted_views)
from .prompts import locate_request, parse_location, parse_verdict, valid_phrase, verify_request
from .storage import digest, json_dump, model_stamp, observation_date, open_rgb, save_npz, stable_digest


@dataclass(frozen=True)
class RunOptions:
    branches: str = "both"
    knowledge: str = "dynamic"
    verify: bool = True
    static_phrase: bool = False
    geometry_only_tiles: bool = False
    embedding_adapter: Path | None = None
    projection: Path | None = None
    instruct_adapter: Path | None = None
    exclude_dates: tuple[str, ...] = ()
    allowed_dates: frozenset[str] | None = None
    date: str | None = None
    event: str | None = None


def _request_audit(request, response):
    return {"image_order": request.image_ids, "allowed_card_ids": request.allowed_ids,
            "prompt": request.text, "response": response}


def _retrieve(cfg, rows, keys, gallery, embedder, cards, options, excluded, events):
    if options.knowledge == "none":
        return {key: ([], {"selected": [], "mode": "none"}) for key in keys}
    if options.knowledge == "fixed":
        evidence = fixed_references(cards, cfg.inference["fixed_ids"], excluded, events)
        return {key: evidence for key in keys}
    base, adapted = embedder.encode(rows)
    tight_weight = cfg.inference.get("tight_view_weight", 0.7)
    base = weighted_views(base[::2], base[1::2], tight_weight)
    adapted = weighted_views(adapted[::2], adapted[1::2], tight_weight)
    return {key: gallery.retrieve(b, a, cfg.retrieval, excluded, events)
            for key, b, a in zip(keys, base, adapted)}


def run_image(image_path: Path, output: Path, cfg: Config, options: RunOptions,
              events: dict[str, str] | None = None,
              factories: dict | None = None, resident_models=None) -> dict:
    """单图运行入口。目录独占创建，失败时已完成的阶段仍可排查。"""
    events = events or {}
    image_path = image_path.resolve()
    image = open_rgb(image_path)
    source_sha = digest(image_path)
    inferred_date = observation_date(image_path.name) or observation_date(image_path.parent.name)
    if options.date and inferred_date and options.date != inferred_date:
        raise ValueError("指定观测日期与图像路径中的日期冲突。")
    date = options.date or inferred_date
    excluded = Exclusions(date, options.event or events.get(date), source_sha,
                          frozenset(options.exclude_dates), options.allowed_dates)
    if options.allowed_dates is not None and not date:
        raise ValueError("限制训练参考日期时，需要能识别待测日期。")
    branches = {"qwen", "dino"} if options.branches == "both" else {options.branches}
    use_locate = "qwen" in branches or not options.static_phrase
    use_knowledge = use_locate or options.verify
    use_dynamic = options.knowledge == "dynamic" and use_knowledge
    cards = read_cards(cfg.paths["image_cards"], cfg.paths["text_cards"]) if (
        use_knowledge and options.knowledge != "none") else {}
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    real_models = factories is None
    factories = factories or {
        "embedding": lambda: Embedder(cfg, options.embedding_adapter, options.projection),
        "instruct": lambda: Instruct(cfg, options.instruct_adapter),
        "dino": lambda: Dino(cfg),
    }
    def open_model(name):
        factory = factories[name]
        return resident_models.open(name, factory) if resident_models is not None else loaded(factory)

    active_models = set(branches) - {"qwen"}
    if use_locate or options.verify:
        active_models.add("instruct")
    if use_dynamic:
        active_models.add("embedding")
    manifest = {
        "image": str(image_path), "image_sha256": source_sha, "frame_date": date,
        "event_id": excluded.event, "extra_excluded_dates": list(options.exclude_dates),
        "allowed_reference_dates": sorted(options.allowed_dates) if options.allowed_dates is not None else None,
        "size_wh": image.size, "coordinate_system": "original_xyxy_half_open",
        "settings": cfg.inference, "retrieval_settings": cfg.retrieval, "model_settings": cfg.models,
        "config_source": str(cfg.file), "models": {
            name: model_stamp(cfg.paths[name]) for name in sorted(active_models)
        } if real_models else {}, "backend": "local" if real_models else "injected",
        "options": {"branches": options.branches, "knowledge": options.knowledge, "verify": options.verify,
                    "static_phrase": options.static_phrase,
                    "geometry_only_tiles": options.geometry_only_tiles},
        "checkpoints": {
            name: model_stamp(path) for name, path in (("instruct_lora", options.instruct_adapter),
                                                      ("embedding_lora", options.embedding_adapter)) if path
        },
        "projection": {"path": str(options.projection), "sha256": digest(options.projection)}
        if options.projection else None,
    }
    json_dump(output / "00_manifest.json", manifest)
    image.save(output / "input.png")
    all_tiles = tiles_for(image.size, cfg.inference["scales"], cfg.inference["overlap"])
    tile_images = {tile.id: image.crop(tile.box) for tile in all_tiles}
    gallery = None
    support = {}
    first = {}
    if use_dynamic:
        eligible = role_gallery(cards)
        identity = (index_identity(cfg, options.embedding_adapter, options.projection)
                    if real_models else "injected-test-backend")
        tight_weight = cfg.inference.get("tight_view_weight", 0.7)
        if tight_weight != 0.7:
            identity = stable_digest([identity, tight_weight])
        key = gallery_key(eligible, identity)
        path = cfg.paths["index"]
        index_file = path.with_name(f"{path.stem}-{key[:16]}.npz")
        with open_model("embedding") as encoder:
            gallery = Gallery.load_or_build(index_file, eligible, encoder, key, tight_weight=tight_weight)
            if use_locate:
                padding = cfg.inference.get("tile_context_padding", 0.25)
                views = [{"image": view} for tile in all_tiles for view in (
                    tile_images[tile.id], image.crop(wider(tile.box, image.size, padding)))]
                first = _retrieve(cfg, views, list(tile_images), gallery, encoder, cards,
                                  options, excluded, events)
        manifest["gallery"] = {"file": str(index_file), "key": key, "eligible_cards": list(eligible)}
        json_dump(output / "00_manifest.json", manifest)
        for tile_id, (_, trace) in first.items():
            positives = trace["rankings"].get("positive", [])
            support[tile_id] = positives[0]["score"] if positives else 0.0
    chosen = choose_tiles(all_tiles, image.size, cfg.inference,
                          {} if options.geometry_only_tiles else support)
    if use_locate and not use_dynamic:
        first = _retrieve(cfg, [], [tile.id for tile in chosen], None, None, cards,
                          options, excluded, events)
    json_dump(output / "01_windows.json", {
        "tiles": [asdict(tile) for tile in all_tiles], "selected": [tile.id for tile in chosen],
        "retrieval": {key: trace for key, (_, trace) in first.items()},
    })
    for tile in chosen:
        path = output / "tiles" / f"{tile.id}.png"
        path.parent.mkdir(exist_ok=True)
        tile_images[tile.id].save(path)
    proposals, phrases = _localize(cfg, output, image, chosen, tile_images, first, open_model,
                                   branches, use_locate, options.static_phrase)
    ranking = cfg.inference.get("candidate_ranking", "legacy")
    merged = merge_proposals(proposals, image.size, cfg.inference["nms_iou"],
                             cfg.inference["large_box_weight"], scheme=ranking,
                             tile_scales={tile.id: tile.scale for tile in chosen})
    # 候选集统一预算，支持等候选预算的分支消融。
    candidates = merged[:cfg.inference["verify_top"]]
    json_dump(output / "03_candidates.json", {"proposals": [asdict(p) for p in proposals],
                                              "merged": merged, "phrases": phrases,
                                              "ranking": ranking,
                                              "review_ids": [candidate["id"] for candidate in candidates]})
    verdicts = _review(cfg, output, image, candidates, gallery, cards, options,
                       excluded, events, open_model)
    accepted = []
    for candidate in candidates:
        result = dict(candidate)
        if options.verify:
            result.update(verdicts[candidate["id"]])
        else:
            result.update(verdict="unverified_proposal", evidence="", card_ids=[])
        if result["verdict"] in {"supports_vortex", "unverified_proposal"}:
            accepted.append(result)
    result = {"image": str(image_path), "image_sha256": source_sha, "size_wh": image.size,
              "verified": options.verify, "detections": accepted, "verdicts": verdicts,
              "ranked_candidate_count": len(merged), "considered_candidate_count": len(candidates),
              "seconds": round(time.perf_counter() - started, 3)}
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for index, candidate in enumerate(accepted, 1):
        x0, y0, x1, y1 = candidate["box"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffba49", width=2)
        draw.text((x0 + 2, y0 + 2), str(index), fill="#ffba49", stroke_width=1, stroke_fill="black")
    preview.save(output / "overlay.png")
    json_dump(output / "05_result.json", result)
    return result


def _localize(cfg, output, image, tiles, tile_images, evidence, open_model, branches, locate, static):
    proposals = []
    phrases = {}
    fallback = valid_phrase(cfg.inference["fallback_phrase"])
    protocol = cfg.inference.get("location_protocol", "legacy")
    parsing_protocol = "nested" if cfg.inference.get("repair_flat_box", False) else protocol
    if not fallback:
        raise ValueError("fallback_phrase 必须是可供 DINO 使用的英文短语。")
    if locate:
        with open_model("instruct") as model:
            for tile in tiles:
                cards = evidence[tile.id][0]
                scene = image if tile.size != image.size else None
                request = locate_request(tile_images[tile.id], scene, cards, protocol=protocol)
                raw = model.answer(request)
                audit = _request_audit(request, raw)
                try:
                    parsed = parse_location(raw["answer"], tile, cfg.inference["qwen_top_per_tile"],
                                            protocol=parsing_protocol)
                except ValueError as error:
                    audit["parse_error"] = str(error)
                    parsed = {"boxes": [], "rejected_boxes": [], "detector_phrase": ""}
                    if parsing_protocol == "nested":
                        parsed["repairs"] = []
                audit["parsed"] = parsed
                phrases[tile.id] = parsed["detector_phrase"]
                json_dump(output / "02_localization" / f"{tile.id}_qwen.json", audit)
                if "qwen" in branches:
                    proposals.extend(Proposal("qwen", tile.id, box, index)
                                     for index, box in enumerate(parsed["boxes"], 1))
    if "dino" in branches:
        with open_model("dino") as model:
            for tile in tiles:
                phrase = "" if static else phrases.get(tile.id, "")
                raw = model.detect(tile_images[tile.id], phrase or fallback)
                candidates = dino_proposals(raw, tile, cfg.inference["dino_top_per_tile"],
                                            cfg.inference["nms_iou"])
                proposals.extend(candidates)
                stage = output / "02_localization"
                save_npz(stage / f"{tile.id}_dino_raw.npz",
                         **{key: value for key, value in raw.items() if key != "seconds"})
                json_dump(stage / f"{tile.id}_dino.json", {
                    "input_phrase": phrase or fallback, "used_static_phrase": not bool(phrase),
                    "seconds": raw["seconds"], "tile_xyxy": tile.box,
                    "selected": [asdict(candidate) for candidate in candidates],
                })
    return proposals, phrases


def _review(cfg, output, image, candidates, gallery, cards, options, excluded, events, open_model):
    if not options.verify or not candidates:
        return {}
    views = {}
    for candidate in candidates:
        box, key = candidate["box"], candidate["id"]
        wide = wider(box, image.size, cfg.inference["context_padding"])
        tight_image, wide_image = image.crop(box), image.crop(wide)
        folder = output / "04_review" / key
        folder.mkdir(parents=True)
        tight_image.save(folder / "tight.png")
        wide_image.save(folder / "wide.png")
        views[key] = (wide, tight_image, wide_image)
    rows = [{"image": view} for _, tight, wide in views.values() for view in (tight, wide)]
    if options.knowledge == "dynamic":
        with open_model("embedding") as encoder:
            evidence = _retrieve(cfg, rows, list(views), gallery, encoder, cards, options, excluded, events)
    else:
        evidence = _retrieve(cfg, [], list(views), None, None, cards, options, excluded, events)
    verdicts = {}
    with open_model("instruct") as model:
        for key, (wide_box, tight, wide) in views.items():
            selected, retrieval = evidence[key]
            request = verify_request(tight, wide, selected)
            response = model.answer(request)
            audit = _request_audit(request, response)
            try:
                verdict = parse_verdict(response["answer"], request.allowed_ids)
            except ValueError as error:
                verdict = {"verdict": "insufficient", "evidence": "复核输出无法解析。",
                           "card_ids": [], "parse_error": str(error)}
            verdicts[key] = verdict
            json_dump(output / "04_review" / key / "review.json",
                      {**audit, "wide_xyxy": wide_box, "retrieval": retrieval, "parsed": verdict})
    return verdicts
