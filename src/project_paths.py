"""Resolve saved checkpoint locations after moving the project directory."""
from pathlib import Path, PureWindowsPath


def resolve_checkpoint(root, saved_path):
    """Prefer this project's checkpoints over an obsolete absolute location."""
    root = Path(root)
    saved = str(saved_path)
    parts = PureWindowsPath(saved).parts if "\\" in saved else Path(saved).parts
    for index, part in enumerate(parts):
        if part.casefold() == "checkpoints":
            local = root / "checkpoints" / Path(*parts[index + 1:])
            if local.exists():
                return local
    path = Path(saved_path)
    if path.exists():
        return path
    raise FileNotFoundError(f"Checkpoint location not found: {saved_path}")
