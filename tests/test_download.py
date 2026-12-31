import zipfile

from src.data.download import SPLITS, download


def test_local_archive_extracts_only_answerable_splits(tmp_path):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for split in SPLITS:
            bundle.writestr(f"data/musique_ans_v1.0_{split}.jsonl", "{}\n")
        bundle.writestr("data/musique_full_v1.0_train.jsonl", "{}\n")
    raw = tmp_path / "raw"
    result = download(raw, archive)
    assert len(result["sha256"]) == 64
    assert len(list(raw.glob("*.jsonl"))) == 3
