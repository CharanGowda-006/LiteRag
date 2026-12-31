"""Fetch the official MuSiQue archive and extract only answerable splits."""
from pathlib import Path
import hashlib
import zipfile

FILE_ID = "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
SPLITS = ("train", "dev", "test")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(raw_dir, archive=None, force=False):
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    path = Path(archive) if archive else raw / "musique_v1.0.zip"
    if not path.exists() or (force and not archive):
        if archive:
            raise FileNotFoundError(path)
        import gdown
        temporary = path.with_suffix(".zip.part")
        result = gdown.download(id=FILE_ID, output=str(temporary), quiet=False)
        if not result:
            raise RuntimeError("MuSiQue download failed")
        temporary.replace(path)
    with zipfile.ZipFile(path) as bundle:
        for split in SPLITS:
            name = f"musique_ans_v1.0_{split}.jsonl"
            matches = [entry for entry in bundle.infolist()
                       if Path(entry.filename.replace("\\", "/")).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} in archive, found {len(matches)}")
            destination = raw / name
            if destination.exists() and not force:
                continue
            with bundle.open(matches[0]) as source, destination.with_suffix(".tmp").open("wb") as target:
                import shutil
                shutil.copyfileobj(source, target)
            destination.with_suffix(".tmp").replace(destination)
    return {"archive": str(path), "sha256": sha256(path)}
