import json

import pytest

from src.data.download import sha256
from src.data.holdout import prepare_holdout, verify_holdout
from src.experiments.stage9 import export_predictions, freeze_evaluation
from src.experiments.stage9_reports import method_summary, table


def write_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def holdout_fixture(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    samples = processed / "samples"
    for directory in (raw, processed, samples):
        directory.mkdir()
    rows = [{"id": f"q{i}", "question": f"Question {i}", "answer": "answer",
             "answer_aliases": [], "question_decomposition": [{}] * (2 + i % 3),
             "paragraphs": [{"idx": 0, "title": "Title", "paragraph_text": "Text",
                              "is_supporting": True}]} for i in range(12)]
    source = raw / "musique_ans_v1.0_dev.jsonl"
    write_lines(source, rows)
    for split, qid in (("train", "q0"), ("dev", "q1"), ("test", "q2")):
        write_lines(samples / f"{split}.inputs.jsonl", [{"id": qid}])
    (processed / "manifest.json").write_text(json.dumps({"splits": {"dev": {
        "source_sha256": sha256(source), "inputs_sha256": sha256(samples / "dev.inputs.jsonl")}}}),
        encoding="utf-8")
    return raw, samples, processed


def test_frozen_holdout_disjoint_and_tamper_detection(tmp_path):
    raw, samples, processed = holdout_fixture(tmp_path)
    manifest = prepare_holdout(raw, samples, processed, size=6, seed=9)
    assert manifest["questions"] == 6
    assert verify_holdout(samples)["inputs_sha256"] == manifest["inputs_sha256"]
    ids = {json.loads(line)["id"] for line in (samples / "holdout.inputs.jsonl").read_text().splitlines()}
    assert not ids & {"q0", "q1", "q2"}
    with pytest.raises(FileExistsError):
        prepare_holdout(raw, samples, processed, size=6, seed=9)
    (samples / "holdout.labels.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="labels changed"):
        verify_holdout(samples)


def test_plan_freeze_and_prediction_export(tmp_path):
    raw, samples, processed = holdout_fixture(tmp_path)
    prepare_holdout(raw, samples, processed, size=6, seed=9)
    base = tmp_path / "base"
    base.mkdir()
    experiment = {"status": "completed", "seeds": [1, 2, 3], "rl_config": {
        "max_expansions": 4, "reward": {"variant": "full"}}}
    (base / "experiment.json").write_text(json.dumps(experiment), encoding="utf-8")
    config = {"base_experiment": "base", "seeds": [1, 2, 3], "base_budget": 4,
              "reward_variants": ["evidence_only", "expansion_penalty", "token_cost", "full"],
              "expansion_budgets": [1, 2, 4, 6], "holdout_size": 6, "holdout_seed": 9,
              "answer_provider": "extractive"}
    plan_dir = tmp_path / "plan"
    plan = freeze_evaluation(tmp_path, samples, config, plan_dir, {}, {})
    assert len(plan["training_plan"]["jobs"]) == 6
    assert freeze_evaluation(tmp_path, samples, config, plan_dir, {}, {}) == plan
    with pytest.raises(ValueError):
        freeze_evaluation(tmp_path, samples, config, plan_dir, {"changed": True}, {})
    predictions = tmp_path / "eval"
    predictions.mkdir()
    write_lines(predictions / "traces.jsonl", [{"method": "ppo_seed_1", "question_id": "q",
        "original_indices": {"p": [2]}, "generation": {"answer": "A"}}])
    export_predictions(predictions)
    result = json.loads((predictions / "predictions/ppo_seed_1.jsonl").read_text())
    assert result["supporting_paragraph_indices"] == [2]


def test_report_helpers(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps([
        {"method": "dense_only", "hop_count": "all", "questions": 2, "f1": .4},
        {"method": "ppo_seed_1", "hop_count": "all", "questions": 2, "f1": .4},
        {"method": "ppo_seed_2", "hop_count": "all", "questions": 2, "f1": .6}]), encoding="utf-8")
    rows = method_summary(tmp_path)
    assert rows[-1]["f1"] == pytest.approx(.5)
    assert rows[-1]["f1_sd"] > 0
    assert "| F1 |" in table(["F1"], [[.5]])
