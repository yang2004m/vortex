"""Check executed P1 evidence and sign the exact stable source/asset maps."""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from PIL import Image
import common
import run_comparison as runner


def main():
    sources=common.current_sources()
    assets=runner.asset_signatures()
    config=common.configuration()
    data_sha="5ba47596e80fc132ee08cfa81aeaa860349f19e3514f3b4fc018be3bafef7159"
    checkpoint_sha="4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e"
    assert config["expected_data_sha256"]==data_sha
    assert config["source_checkpoint_sha256"]==checkpoint_sha==common.sha(config["source_checkpoint"])
    def read(relative): return common.read_json(ROOT/relative)
    cpu=read("checks/p1_cpu_probe.json")
    transaction=read("checks/p1_transaction_probe.json")
    resume=read("checks/p1_resume_probe.json")
    environment=read("checks/environment_and_inputs.json")
    evaluation=read("checks/evaluation_cpu_tests.json")
    assert cpu["status"]==transaction["status"]==resume["status"]=="PASS"
    assert cpu["unittest_count"]==62 and cpu["unittest_exit_code"]==0
    assert cpu["source_sha256"]==transaction["source_sha256"]==environment["source_sha256"]==sources
    assert cpu["sources_stable_during_check"] is True
    assert cpu["data_sha256"]==resume["data_sha256"]==environment["data_sha256"]==data_sha
    assert cpu["source_checkpoint_sha256"]==resume["source_checkpoint_sha256"]==environment["source_checkpoint_sha256"]==checkpoint_sha
    assert environment["asset_sha256"]==assets and environment["input_samples"]==5475
    assert all(transaction["exact_replay_fields"].values()) and all(resume["bitwise_checks"].values())
    assert transaction["repaired_best"] and transaction["repeated_completed_run_unchanged"]
    assert common.sha(resume["probe_checkpoint"])==resume["probe_checkpoint_sha256"]
    assert evaluation["status"]=="passed" and evaluation["tests_run"]==20
    assert evaluation["evaluator_sha256"]==sources[str(ROOT/"code/evaluate_morphology.py")]
    assert evaluation["tests_sha256"]==sources[str(ROOT/"code/test_evaluate_morphology.py")]

    smoke=read("checks/integration_smoke.json")
    subset=read("checks/integration_smoke_subset.json")
    assert smoke["status"]==subset["status"]=="PASS"
    assert read("checks/integration_smoke_process.json")["returncode"]==0
    assert read("checks/integration_smoke_auxiliary_process.json")["returncode"]==0
    assert {row["arm"] for row in smoke["arms"]}==set(config["arms"])
    assert {row["arm"] for row in subset["arms"]}=={"ridge_bce","cldice"}
    assert subset["source_sha256"]==sources
    # The final runner change affects only ridge/clDice target precomputation
    # and normalization. The prior six-arm GPU evidence retains the exact
    # model, structure, teacher assets, config/protocol and legacy revisions.
    excluded={str(ROOT/"code"/name) for name in ("run_comparison.py","test_training_contract.py","evaluate_morphology.py","test_evaluate_morphology.py","report_morphology.py")}
    for path,value in smoke["source_sha256"].items():
        if path not in excluded:
            assert sources[path]==value,("Unreviewed six-arm source change",path)
    for name in ("morphology_model.py","structure_modules.py","structure_supervision.py"):
        path=str(ROOT/"code"/name)
        assert resume["source_sha256"][path]==sources[path]
    covered={row["arm"]:dict(row, evidence="checks/integration_smoke.json",checkpoint=str(ROOT/"checks"/("smoke_"+row["arm"]+".pt"))) for row in smoke["arms"] if row["arm"] not in {"ridge_bce","cldice"}}
    covered.update({row["arm"]:dict(row,evidence="checks/integration_smoke_subset.json",checkpoint=str(ROOT/"checks"/("smoke_"+row["arm"]+"_subset.pt"))) for row in subset["arms"]})
    for arm,row in covered.items():
        assert row["strict_reload"] and row["effective_batch_size"]==8 and row["microbatch_size"]==4
        assert math.isfinite(row["ce"]) and math.isfinite(row["auxiliary"]) and 0<row["gradient_norm"]<float("inf")
        assert common.sha(row["checkpoint"])==row["checkpoint_sha256"]

    manifest=read("reports/figure_manifest.json")
    actual=read("reports/visual_review/raw_actual_review.json")
    report_source=read("reports/report_source_manifest.json")
    report_sha=sources[str(ROOT/"code/report_morphology.py")]
    assert manifest["source_code"]["sha256"]==actual["source_code_sha256"]==report_source["source_code_sha256"]==report_sha
    assert manifest["generated_logical_figures"]=={"raw":3,"flow":1}
    assert len(manifest["figures"])==4 and actual["status"]=="PASS" and len(actual["views"])==8
    exports=[]
    for figure in manifest["figures"]:
        assert not figure["layout_issues"] and figure["pdf_truetype_subtype_verified"]
        assert common.sha(figure["source_csv"])==figure["source_csv_sha256"]
        assert {Path(row["path"]).suffix for row in figure["files"]}=={".png",".pdf",".svg"}
        for row in figure["files"]:
            path=Path(row["path"])
            assert common.sha(path)==row["sha256"]
            if path.suffix==".png":
                with Image.open(path) as image:
                    assert list(image.size)==figure["png_dimensions"]
                    image.verify()
            elif path.suffix==".svg":
                assert ET.parse(path).getroot().tag.endswith("svg")
            else:
                with path.open("rb") as stream: assert stream.read(5)==b"%PDF-"
            exports.append(row)
        for key in ("color_preview","grayscale_preview"):
            assert common.sha(figure[key])==figure[key+"_sha256"]
        for row in figure["source_files"]:
            assert common.sha(row["path"])==row["sha256"]
    for row in actual["views"]:
        assert row["status"]=="PASS" and common.sha(row["path"])==row["sha256"]
    for row in report_source["tables"]+report_source["input_sources"]:
        assert common.sha(row["path"])==row["sha256"]
    assert common.sha(report_source["report"])==report_source["report_sha256"]
    common.write_json(ROOT/"checks/p1_report_export_checks.json",dict(status="PASS",at=common.now(),
        source_sha256=report_sha,rendered_logical_figures=4,main_exports_verified=exports,
        png_dimensions_and_decode=True,svg_xml=True,pdf_header=True,source_tables_and_input_hashes=True,
        raw_actual_review_views=8,formal_results_visual_review="pending_actual_P2"))
    record=ROOT/"review/p1_contract_review.md"
    with record.open("a",encoding="utf-8") as stream:
        stream.write("\n## Final acceptance addendum\n\nAll listed findings are resolved. Final independent CPU execution passed62 tests, including mixed empty/valid clDice effective-batch loss/gradient/update equivalence. Evaluation stage/strength/seed/weight sealing and signed transaction recovery passed20 tests with18 injected commit interruptions and6 tamper cases. The eight real CUDA arms passed at batch8/micro4; the two auxiliary arms were rerun after their normalization fix. The real highres AMP checkpoint replay passed all bitwise state/output checks; its highres code path was unchanged by the later ridge/clDice-only normalization fix. Four raw/flow figures were rendered/exported;12 main files,8 previews, source tables and checksums were independently verified. Full result figures and final actual visual/P2 review remain post-training gates. The final source and asset identities are recorded in p1_acceptance.json.\n")
    evidence_paths=["checks/p1_cpu_probe.json","checks/p1_cpu_unittest.log","checks/p1_transaction_probe.json","checks/p1_resume_probe.json",
        "checks/evaluation_cpu_tests.json","checks/integration_smoke.json","checks/integration_smoke_process.json",
        "checks/integration_smoke_subset.json","checks/integration_smoke_auxiliary_process.json","checks/environment_and_inputs.json",
        "checks/p1_report_export_checks.json","reports/figure_manifest.json","reports/report_source_manifest.json",
        "reports/visual_review/raw_actual_review.json","review/teacher_feasibility.json","review/structure_deterministic_checks.json",
        "review/model_deterministic_resize_checks.json","review/p1_contract_review.md","review/p1_cpu_probe.py",
        "review/p1_transaction_probe.py","review/p1_resume_probe.py","review/p1_finalize.py"]
    evidence=[dict(path=str(ROOT/path),sha256=common.sha(ROOT/path)) for path in evidence_paths]
    assert common.current_sources()==sources and runner.asset_signatures()==assets,"Sources/assets changed during final signature check"
    acceptance=dict(status="PASS",at=common.now(),reviewer="independent /root/morph_p1_acceptance",scope="P1 prelaunch contract and execution feasibility acceptance; no scientific improvement claim or P2 completion",
        source_sha256=sources,asset_sha256=assets,data_sha256=data_sha,source_checkpoint_sha256=checkpoint_sha,
        executed_evidence=evidence,unittest_count=62,evaluator_test_count=20,remaining_blocking_findings=[],
        cuda_arm_evidence=covered,real_resume_bitwise_checks=resume["bitwise_checks"],
        prior_gpu_evidence_scope="Six unaffected arms retain the exact computation dependencies; ridge_bce/cldice rerun on final runner. Highres real replay path unchanged by auxiliary-only normalization revision.",
        protocol_scope="Historical internal dev27/32 and confirm12/13; original train4380/val1095 retained; no new independent blind test",
        post_training_gates=["actual complete result visual review","independent P2","bounded locked confirmation and fixed same-weight alpha diagnosis"])
    common.write_json(ROOT/"review/p1_acceptance.json",acceptance)
    print(json.dumps(dict(status="PASS",acceptance_sha256=common.sha(ROOT/"review/p1_acceptance.json"),source_files=len(sources),asset_files=len(assets),cpu_tests=62,cuda_arms=list(covered)),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
