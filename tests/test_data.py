import json
from pathlib import Path

import pytest

from src.data.dataset import depth_of, paragraph_id, parse_row
from src.data.preprocess import preprocess
from src.data.sampling import sample_ids


def row(qid="q1", hops=2):
    return {"id": qid, "question": "Who  founded it?", "answer": "Secret",
            "answer_aliases": ["Alias"], "answerable": True,
            "question_decomposition": [{"answer": "hidden"}] * hops,
            "paragraphs": [
                {"idx": 7, "title": "A", "paragraph_text": "some text", "is_supporting": True},
                {"idx": 3, "title": "A", "paragraph_text": "some  text", "is_supporting": False},
                {"idx": 9, "title": "B", "paragraph_text": "other", "is_supporting": False}]}


def test_parse_and_no_leakage():
    public, labels = parse_row(row())
    assert set(public) == {"id", "question", "paragraphs"}
    assert len(public["paragraphs"]) == 2
    assert public["paragraphs"][0]["original_indices"] == [7, 3]
    pid = paragraph_id("A", "some text")
    assert labels["supporting_ids"] == [pid]
    assert labels["original_index_to_id"]["3"] == pid
    assert "Secret" not in json.dumps(public)
    assert "is_supporting" not in json.dumps(public)
    assert "question_decomposition" not in json.dumps(public)


def test_duplicate_index_rejected():
    item = row()
    item["paragraphs"][1]["idx"] = 7
    with pytest.raises(ValueError, match="Duplicate paragraph index"):
        parse_row(item)


def test_unlabeled_official_test():
    item = row("3hop1__123_456")
    for key in ("answer", "answer_aliases", "answerable", "question_decomposition"):
        del item[key]
    for p in item["paragraphs"]:
        del p["is_supporting"]
    public, labels = parse_row(item)
    assert depth_of(item) == 3
    assert labels["has_gold"] is False
    assert labels["supporting_ids"] is None and labels["answer"] is None
    assert "hop_count" not in public


def test_stratified_pipeline(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for split in ("train", "dev", "test"):
        rows = [row(f"{split}-{i}", 2 + i % 3) for i in range(12)]
        (raw / f"musique_ans_v1.0_{split}.jsonl").write_text(
            "\n".join(map(json.dumps, rows)), encoding="utf-8")
    path = raw / "musique_ans_v1.0_train.jsonl"
    ids, counts = sample_ids(path, 6, 42)
    assert counts == {"2": 2, "3": 2, "4": 2}
    assert ids == sample_ids(path, 6, 42)[0]
    config = {"raw_dir": raw, "processed_dir": tmp_path / "processed",
              "samples_dir": tmp_path / "processed/samples", "seed": 42,
              "sizes": dict.fromkeys(("train", "dev", "test"), 6)}
    manifest = preprocess(config)
    assert all(s["count"] == 6 for s in manifest["splits"].values())
    for split in ("train", "dev", "test"):
        inputs = (Path(config["samples_dir"]) / f"{split}.inputs.jsonl").read_text(encoding="utf-8")
        assert all(json.loads(line)["id"].startswith(split) for line in inputs.splitlines())
