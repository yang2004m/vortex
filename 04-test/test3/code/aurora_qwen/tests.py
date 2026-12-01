"""工程回归检查。流程：隔离样本 → 执行真实数据流 → 断言坐标与产物。"""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from .candidates import Proposal, merge_proposals
from .config import PACKAGE, load_config
from .dataset import load_splits, prepare_training, split_dataset
from .evaluation import average_precision
from .geometry import Tile, iou, tiles_for, wider
from .knowledge import Card, Exclusions, Gallery
from .pipeline import RunOptions, run_image
from .prompts import parse_location, parse_verdict
from .storage import digest, json_read, jsonl_dump, jsonl_read

TEST_DIR = PACKAGE / "cache" / "tests"


class GeometryTest(unittest.TestCase):
    def test_projection_across_tile_edges(self):
        tile = Tile("offset", 0.6, (120, 80, 401, 310))
        original = (200, 150, 255, 211)
        restored = tile.from_qwen(tile.to_qwen(original))
        self.assertGreater(iou(restored, original), 0.92)
        self.assertEqual(tile.from_qwen([0, 0, 1000, 1000]), tile.box)
        self.assertIsNone(tile.from_qwen([10, 0, 9, 1000]))
        self.assertIsNone(tile.from_qwen([False, 0, 50, 90]))
        self.assertEqual(wider(tile.box, (450, 330), 1), (0, 0, 450, 330))

    def test_right_and_bottom_are_covered(self):
        tiles = tiles_for((441, 319), (0.45,), 0.35)
        paint = np.zeros((319, 441), dtype=bool)
        for tile in tiles:
            x0, y0, x1, y1 = tile.box
            paint[y0:y1, x0:x1] = True
        self.assertTrue(paint.all())

    def test_merging_keeps_both_sources(self):
        box = (0, 0, 10, 10)
        groups = merge_proposals([Proposal("qwen", "a", box, 1),
                                  Proposal("dino", "b", box, 3, 0.02)],
                                 (100, 100), 0.5, 0.25)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["sources"], ["dino", "qwen"])

    def test_consensus_counts_distinct_scales_not_repeated_windows(self):
        repeated = (10, 60, 35, 85)
        corroborated = (63, 10, 85, 32)
        proposals = [Proposal("qwen", "full", repeated, 1),
                     Proposal("qwen", "duplicate", repeated, 1),
                     Proposal("dino", "full", corroborated, 4),
                     Proposal("dino", "crop", corroborated, 2)]
        legacy = merge_proposals(proposals, (100, 100), 0.55, 0.25)
        corrected = merge_proposals(proposals, (100, 100), 0.55, 0.25, scheme="consensus",
                                    tile_scales={"full": 1.0, "duplicate": 1.0, "crop": 0.7})
        self.assertEqual(legacy[0]["box"], repeated)
        self.assertEqual(corrected[0]["box"], corroborated)
        self.assertEqual(corrected[0]["ranking_evidence"]["scales"], [0.7, 1.0])
        self.assertFalse(corrected[1]["ranking_evidence"]["cross_scale"])


class ProtocolTest(unittest.TestCase):
    def test_three_word_phrases_and_untrusted_citations(self):
        tile = Tile("a", 1, (0, 0, 40, 40))
        record = parse_location('{"boxes":[[0,0,500,750],[-1,0,2,2]],'
                                '"detector_phrase":"Curling auroral arc"}', tile, 3)
        self.assertEqual(record["detector_phrase"], "curling auroral arc")
        self.assertEqual(record["boxes"], [(0, 0, 20, 30)])
        self.assertEqual(len(record["rejected_boxes"]), 1)
        record = parse_verdict('{"verdict":"insufficient","evidence":"脊线截断","card_ids":["A","X"]}', ["A"])
        self.assertEqual(record["card_ids"], ["A"])
        self.assertEqual(record["rejected_card_ids"], ["X"])
        with self.assertRaises(ValueError):
            parse_location('{"boxes":[[NaN,1,2,3]]}', tile, 3)

    def test_single_flat_box_repair_preserves_coordinates_and_rejects_invalid_boxes(self):
        tile = Tile("crop", 0.7, (100, 200, 200, 300))
        answer = '{"boxes":[500,400,750,600],"detector_phrase":"curling auroral arc"}'
        self.assertEqual(parse_location(answer, tile, 3)["boxes"], [])
        repaired = parse_location(answer, tile, 3, protocol="nested")
        self.assertEqual(repaired["boxes"], [(150, 240, 175, 260)])
        self.assertEqual(repaired["repairs"], ["flat_single_box"])
        for invalid in ([500, 400, 1500, 600], [750, 400, 500, 600], [True, 400, 750, 600]):
            with self.subTest(invalid=invalid):
                result = parse_location(json.dumps({"boxes": invalid}), tile, 1, protocol="nested")
                self.assertEqual(result["boxes"], [])
                self.assertEqual(result["repairs"], [])
        result = parse_location('{"boxes":[[],[500,400,750,600]]}', tile, 1, protocol="nested")
        self.assertEqual(result["boxes"], repaired["boxes"])
        self.assertEqual(result["rejected_boxes"], [[]])

    def test_retrieval_uses_base_for_lookalikes_and_excludes_same_event(self):
        cards = {"same": Card("same", "positive", "", "", date="20080101"),
                 "other": Card("other", "positive", "", "", date="20080105"),
                 "fold": Card("fold", "lookalike", "", "", date="20080105"),
                 "rule": Card("rule", "rule", "", ""),
                 "context": Card("context", "context", "", "")}
        base = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
        adapted = np.array([[1, 0], [1, 0], [-1, 0], [1, 0], [1, 0]])
        gallery = Gallery(cards, base, adapted, "test")
        picked, audit = gallery.retrieve(
            np.array([1, 0]), np.array([1, 0]), {"positive": 1, "lookalike": 1, "rule": 1, "context": 1},
            Exclusions("20080102", "E1", "query", allowed_dates=frozenset({"20080101", "20080105"})),
            {"20080101": "E1"},
        )
        self.assertEqual([card.id for card in picked], ["other", "fold", "rule", "context"])
        self.assertEqual(audit["rankings"]["lookalike"][0]["score"], 1)
        self.assertEqual(audit["excluded"][0]["reason"], "same_event")


class DataTest(unittest.TestCase):
    def test_quantization_switch_preserves_float_precision_and_local_overrides(self):
        source = (PACKAGE / "config.toml").read_text("utf-8")
        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            file = Path(tmp) / "config.toml"
            file.write_text(source.replace("instruct_4bit = true", "instruct_4bit = false"), encoding="utf-8")
            local = load_config(file).models
            self.assertFalse(local["instruct_4bit"])
            self.assertTrue(local["embedding_8bit"])

            server = source.replace("quantization = true", "quantization = false").replace(
                "instruct_4bit = true", "instruct_4bit = true\ninstruct_bf16 = true\nembedding_bf16 = true")
            file.write_text(server, encoding="utf-8")
            models = load_config(file).models
            self.assertFalse(models["instruct_4bit"])
            self.assertFalse(models["embedding_8bit"])
            self.assertTrue(models["instruct_bf16"])
            self.assertTrue(models["embedding_bf16"])

    def test_event_grouping_and_export(self):
        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            folder = Path(tmp)
            records = []
            for index in range(6):
                path = folder / f"frame{index}.png"
                Image.new("L", (40, 40), index).save(path)
                records.append({
                    "frame_id": f"F{index}", "image": str(path), "date": f"2008010{index + 1}",
                    "event_id": "groupA" if index < 2 else f"group{index}",
                    "complete": True, "regions": [{"box": [8, 8, 24, 24], "status": "supports_vortex",
                                                   "evidence": "测试用人工字样",
                                                   "phrase": "curling auroral arc", "morphology": "compact"}],
                })
            jsonl_dump(folder / "review.jsonl", records)
            split_dataset(folder / "review.jsonl", folder / "split.jsonl", {}, False, 42)
            rows = load_splits(folder / "split.jsonl")
            self.assertEqual(rows[0]["split"], rows[1]["split"])
            self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])
            out = folder / "data"
            prepare_training(folder / "split.jsonl", out, load_config())
            artifacts = list(jsonl_read(out / "train_instruct.jsonl"))
            self.assertEqual({row["task"] for row in artifacts}, {"localize", "verify"})
            self.assertEqual({row["partition"] for row in artifacts}, {"train"})
            for line in jsonl_read(out / "train_embedding.jsonl"):
                self.fail(f"未审困难负例时不应导出 triplet: {line}")
            negative_row = next(row for row in rows if row["split"] == "train")
            negative_row["candidate_reviews"].append(
                {"box": [1, 5, 8, 22], "status": "other_shape", "evidence": "测试折返",
                 "morphology": "compact"})
            jsonl_dump(folder / "reviewed_split.jsonl", rows)
            prepare_training(folder / "reviewed_split.jsonl", folder / "with_negatives", load_config())
            triplets = list(jsonl_read(folder / "with_negatives/train_embedding.jsonl"))
            self.assertEqual({row["kind"] for row in triplets}, {"image_image", "image_text"})
            self.assertTrue(all(row["query_group"] not in (row["positive_group"], row["negative_group"])
                                for row in triplets))

    def test_ap_interpolation(self):
        self.assertAlmostEqual(average_precision([{"precision": 0.0, "recall": 0.0},
                                                   {"precision": 0.5, "recall": 1.0}], 1), 0.5)
        self.assertEqual(average_precision([], 1), 0)
        self.assertIsNone(average_precision([], 0))


class FakeEmbedder:
    """注入确定的低维向量，仅用于验证索引和两轮数据流。"""

    def encode(self, rows):
        base = np.tile(np.array([1.0, 0.0, 0.0]), (len(rows), 1))
        return base, base


class FakeInstruct:
    def answer(self, request):
        if request.image_ids[0] == "target_tile":
            output = {"boxes": [250, 250, 500, 500], "detector_phrase": "curling auroral arc"}
        else:
            output = {"verdict": "supports_vortex", "evidence": "测试候选符合预期",
                      "card_ids": request.allowed_ids[:1]}
        return {"answer": json.dumps(output, ensure_ascii=False), "truncated": False}


class FakeDino:
    def detect(self, image, phrase):
        width, height = image.size
        return {"boxes": np.array([[width / 4, height / 4, width / 2, height / 2]]),
                "scores": np.array([0.9]), "seconds": 0.0}


class WorkflowTest(unittest.TestCase):
    def test_preflight_tracks_outputs_and_prevents_partial_execution(self):
        from .workflow import run_project

        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            source = Path(tmp) / "annotations"
            source.mkdir()
            out = Path(tmp) / "output"
            workflow = {
                "run": {"steps": ["import-manual-labels", "split-data", "prepare-training"],
                        "output_dir": str(out)},
                "data": {"annotations": str(source), "crop_seed": 10, "import_workers": 1,
                         "split_seed": 42, "night_proxy": True, "held_out_fraction": 0.15,
                         "include_test_embedding": True},
                "detection": {"batch_split": "test"},
                "evaluation": {},
                "artifacts": {},
            }
            cfg = replace(load_config(), workflow=workflow)
            with patch("aurora_qwen.workflow.execute") as execute:
                run_project(cfg, check=True)
                execute.assert_not_called()
                workflow["data"]["split_manifest"] = str(out / "missing.jsonl")
                with self.assertRaisesRegex(FileNotFoundError, "prepare-training"):
                    run_project(cfg, check=False)
                execute.assert_not_called()
                self.assertFalse(out.exists())


class PipelineTest(unittest.TestCase):
    def test_dynamic_end_to_end_and_index_reuse(self):
        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            folder = Path(tmp)
            image = folder / "N20091201G000001.png"
            Image.new("RGB", (80, 80), "black").save(image)
            cfg = load_config()
            cfg = replace(cfg, paths={**cfg.paths, "index": folder / "index.npz"},
                          inference={**cfg.inference, "scales": [1.0], "tiles_per_scale": [1]})
            options = RunOptions()
            factories = {"embedding": FakeEmbedder, "instruct": FakeInstruct, "dino": FakeDino}
            outputs = []
            for name in ("first", "second"):
                out = folder / name
                result = run_image(image, out, cfg, options, factories=factories)
                manifest = json_read(out / "00_manifest.json")
                outputs.append(manifest["gallery"]["file"])
                self.assertEqual(result["detections"][0]["box"], (20, 20, 40, 40))
                self.assertEqual(result["detections"][0]["sources"], ["dino", "qwen"])
                self.assertEqual(result["image_sha256"], digest(image))
                localization = next((out / "02_localization").glob("*_qwen.json"))
                self.assertEqual(json_read(localization)["parsed"]["repairs"], ["flat_single_box"])
                self.assertTrue((out / "04_review/C001/review.json").is_file())
            self.assertEqual(outputs[0], outputs[1])
            reweighted = replace(cfg, inference={**cfg.inference, "tight_view_weight": 0.6})
            run_image(image, folder / "reweighted", reweighted, options, factories=factories)
            manifest = json_read(folder / "reweighted" / "00_manifest.json")
            self.assertNotEqual(outputs[0], manifest["gallery"]["file"])

    def test_projection_resume_preserves_mid_epoch_trajectory(self):
        from .checkpoints import read_checkpoint
        from .training import train
        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            folder = Path(tmp)
            path = folder / "toy.png"
            Image.new("RGB", (40, 40), "black").save(path)
            source = folder / "train.jsonl"
            jsonl_dump(source, [{"partition": "train", "query": {"image": str(path), "box": [0, 0, 20, 20]},
                                "positive": {"text": f"fixture {index}"}, "negative": {"text": "fixture b"},
                                "query_group": "a", "positive_group": "b", "negative_group": "c"}
                               for index in range(2)])
            options = {"command": "train-projection", "dataset": source, "epochs": 2}

            class Fixture(FakeEmbedder):
                def encode(self, rows):
                    matrix = np.asarray([[1, 0, 0], [0.2, 0.98, 0], [0.7, 0, 0.714],
                                         [0, 1, 0], [0, 0.2, 0.98], [0.714, 0.7, 0]], dtype=np.float32)
                    return matrix, matrix

            initial, resumed, uninterrupted = (folder / name for name in ("initial", "resumed", "full"))
            cfg = load_config()
            with patch("aurora_qwen.training.embedding_model_id", return_value="fixture"), patch(
                "aurora_qwen.training.Embedder", side_effect=lambda *_: Fixture()
            ):
                schedule = {"lr_schedule": "cosine", "warmup_steps": 2, "min_lr": 1e-3}
                train(SimpleNamespace(**options, **schedule, out=initial, rank=2, max_steps=1, seed=123), cfg)
                progress = read_checkpoint(initial).progress
                self.assertEqual((progress["step"], progress["next_epoch"], progress["next_record"]), (1, 0, 1))
                train(SimpleNamespace(**options, out=resumed, resume_from=initial, save_every_epochs=1), cfg)
                train(SimpleNamespace(**options, **schedule, out=uninterrupted, rank=2,
                                      seed=123, save_every_steps=2), cfg)
                self.assertTrue((resumed / "checkpoints/step-00000002/projection.npz").is_file())
                self.assertTrue((uninterrupted / "checkpoints/step-00000002/projection.npz").is_file())
                self.assertEqual(list(jsonl_read(resumed / "loss.jsonl")),
                                 list(jsonl_read(uninterrupted / "loss.jsonl")))
                rates = [row["lr"] for row in jsonl_read(resumed / "loss.jsonl")]
                np.testing.assert_allclose(rates, [0.0025, 0.005, 0.003, 0.001])
                self.assertEqual(json_read(resumed / "checkpoint.json")["resumed_from_step"], 1)
                self.assertEqual(read_checkpoint(resumed).progress["step"], 4)
                Image.new("RGB", (40, 40), "white").save(path)
                with self.assertRaisesRegex(ValueError, "input_files_sha256"):
                    train(SimpleNamespace(**options, out=folder / "changed", resume_from=initial), cfg)
            with np.load(resumed / "projection.npz", allow_pickle=False) as output, np.load(
                uninterrupted / "projection.npz", allow_pickle=False
            ) as comparison:
                self.assertEqual(output["delta"].shape, (3, 3))
                self.assertGreater(float(np.linalg.norm(output["delta"])), 0)
                self.assertEqual(output["embedding_id"].item(), "fixture")
                np.testing.assert_array_equal(output["delta"], comparison["delta"])

    def test_checkpoint_preserves_randomness_and_accumulation(self):
        import torch
        from .checkpoints import read_checkpoint
        from .training import _loop

        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            folder = Path(tmp)

            def run(name, step_limit=0, source=None):
                torch.manual_seed(42)
                model = torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Dropout(0.25))
                samples = list(range(5))
                directory = folder / name
                directory.mkdir()
                args = SimpleNamespace(out=directory, lr=0.025, grad_accum=2, seed=13, epochs=2,
                                       max_steps=step_limit, save_every_epochs=0, save_every_steps=0)

                def loss(index):
                    features = torch.tensor([1.0, 0.2 * index, -0.1])
                    return (model(features) - (index + 1) / 5).square().mean()

                def export(target):
                    # 导出内部调用随机函数时也应保持原训练随机序列。
                    torch.rand(1)

                history = _loop(args, samples, dict(model.named_parameters()), loss, export, {},
                                read_checkpoint(source) if source else None)
                return model.state_dict(), history, directory

            _, _, first = run("interrupted", step_limit=2)
            resumed, resumed_history, _ = run("resumed", source=first)
            expected, uninterrupted_history, _ = run("full")
            self.assertEqual(resumed_history, uninterrupted_history)
            for name in expected:
                torch.testing.assert_close(resumed[name], expected[name], rtol=0, atol=0)

    def test_instruct_microbatch_covers_remainder_after_resume(self):
        import random
        import torch
        from .checkpoints import read_checkpoint
        from .training import _loop, train

        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            folder = Path(tmp)
            image = folder / "toy.png"
            Image.new("RGB", (32, 32)).save(image)
            source = folder / "train.jsonl"
            jsonl_dump(source, [{"partition": "train", "image": str(image), "index": i} for i in range(19)])
            seen = []
            batch_sizes = []

            def fake_instruct(args, cfg, rows, run, checkpoint):
                parameter = torch.nn.Parameter(torch.ones(1))

                def loss(indices):
                    seen.extend(indices)
                    batch_sizes.append(len(indices))
                    target = torch.tensor(indices, dtype=parameter.dtype)
                    return (parameter - target).square().mean()

                history = _loop(args, rows, {"parameter": parameter}, lambda i: loss([i]), lambda _: None,
                                run, checkpoint, loss_batch=loss)
                return history, {}

            options = {"command": "train-instruct", "dataset": source, "epochs": 2, "seed": 13}
            first, final = (folder / name for name in ("first", "final"))
            cfg = load_config()
            with patch("aurora_qwen.training._instruct_lora", side_effect=fake_instruct):
                train(SimpleNamespace(**options, out=first, grad_accum=16, micro_batch_size=4, max_steps=1), cfg)
                self.assertEqual(read_checkpoint(first).progress["next_record"], 16)
                train(SimpleNamespace(**options, out=final, resume_from=first), cfg)

            order = list(range(19))
            shuffle = random.Random(13)
            shuffle.shuffle(order)
            expected = order.copy()
            shuffle.shuffle(order)
            self.assertEqual(seen, expected + order)
            self.assertEqual(batch_sizes, [4, 4, 4, 4, 3] * 2)
            self.assertEqual([row["samples"] for row in jsonl_read(final / "loss.jsonl")], [16, 3, 16, 3])


class LoraInterfaceTest(unittest.TestCase):
    """随机小模型用真实 Qwen 结构及处理器，检查助手监督、梯度与保存接口。"""

    def test_real_model_classes_take_one_cpu_step(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from .adapters import qwen_core, render_request
        from .prompts import classify_request, locate_request
        from .training import _assistant_suffix_loss, _contrastive, _instruct_batch_loss, _setup_lora

        torch.set_num_threads(1)
        cfg = load_config()
        processor = AutoProcessor.from_pretrained(cfg.paths["instruct"], local_files_only=True)
        tiny = Qwen3VLConfig.from_pretrained(cfg.paths["instruct"], local_files_only=True)
        text = tiny.text_config
        text.hidden_size, text.intermediate_size, text.num_hidden_layers = 48, 96, 1
        text.head_dim, text.num_attention_heads, text.num_key_value_heads = 16, 3, 1
        text.rope_scaling["mrope_section"] = [3, 3, 2]
        vision = tiny.vision_config
        vision.depth, vision.hidden_size, vision.intermediate_size, vision.num_heads = 1, 32, 64, 4
        vision.out_hidden_size, vision.num_position_embeddings, vision.deepstack_visual_indexes = 48, 64, []
        image = Image.new("RGB", (64, 64), "gray")
        request = locate_request(image, None, [])
        batch, boundary = render_request(processor, request, cfg,
                                         '{"boxes":[[0,0,500,500]],"detector_phrase":"curling arc"}')
        labels = batch.input_ids.clone()
        labels[:, :boundary] = -100
        instruct, details = _setup_lora(Qwen3VLForConditionalGeneration(tiny), 2, False)
        self.assertGreater(details["parameter_count"], 0)
        instruct.eval()
        with torch.no_grad():
            reference_loss = instruct(**batch, labels=labels, use_cache=False).loss
            other, other_boundary = render_request(processor, classify_request(image), cfg, '{"vortex":true}')
            serial = (reference_loss + _assistant_suffix_loss(instruct, other, other_boundary)) / 2
            batched = _instruct_batch_loss(instruct, [(batch, boundary), (other, other_boundary)],
                                          processor.tokenizer.pad_token_id)
            torch.testing.assert_close(batched, serial, rtol=1e-5, atol=1e-5)
        loss = _assistant_suffix_loss(instruct, batch, boundary)
        torch.testing.assert_close(loss, reference_loss)
        self._assert_step(instruct, loss)
        official = qwen_core()._load_official_script(cfg.paths["embedding"])
        embedding, details = _setup_lora(official.Qwen3VLForEmbedding(tiny), 2, True)
        self.assertGreater(details["parameter_count"], 0)
        features = []
        for shade in ("white", "gray", "black"):
            request = locate_request(Image.new("RGB", (64, 64), shade), None, [])
            batch, _ = render_request(processor, request, cfg)
            state = embedding(**batch, use_cache=False).last_hidden_state
            features.append(official.Qwen3VLEmbedder._pooling_last(state, batch.attention_mask)[0])
        self._assert_step(embedding, _contrastive(torch.stack(features)[None]))
        with TemporaryDirectory(dir=TEST_DIR) as tmp:
            instruct.save_pretrained(Path(tmp) / "instruct", safe_serialization=True)
            embedding.save_pretrained(Path(tmp) / "embedding", safe_serialization=True)
            self.assertTrue((Path(tmp) / "instruct/adapter_model.safetensors").is_file())
            self.assertTrue((Path(tmp) / "embedding/adapter_model.safetensors").is_file())

    def _assert_step(self, model, loss):
        import torch
        trainables = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainables, lr=1e-3)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in trainables))
        optimizer.step()


def run_tests(lora_interface: bool = False):
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    classes = [GeometryTest, ProtocolTest, DataTest, WorkflowTest, PipelineTest]
    if lora_interface:
        classes.append(LoraInterfaceTest)
    tests = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(test) for test in classes)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful():
        raise SystemExit(1)
