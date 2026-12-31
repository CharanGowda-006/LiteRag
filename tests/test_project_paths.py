from pathlib import Path

import pytest

from src.project_paths import resolve_checkpoint


def test_moved_checkpoint_prefers_project_local_path(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "stage7" / "seed-42" / "best_policy.zip"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    saved = r"C:\old\project\checkpoints\stage7\seed-42\best_policy.zip"
    assert resolve_checkpoint(tmp_path, saved) == checkpoint
    assert resolve_checkpoint(tmp_path, str(Path("checkpoints/stage7/seed-42"))) == checkpoint.parent


def test_missing_checkpoint_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, r"C:\old\checkpoints\missing.zip")
