"""Reset generated Docker Compose demonstration files."""

from __future__ import annotations

import os
from pathlib import Path


DIRECTORIES = ("allocation", "outputs", "models", "examples", "predictions")


def is_link(path: Path) -> bool:
    """Return whether path is a symbolic link or Windows junction."""
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(is_junction and is_junction())


def remove_entry(path: Path) -> None:
    """Remove one entry without following links."""
    if is_link(path):
        path.unlink()
        return
    if path.is_dir():
        for child in path.iterdir():
            remove_entry(child)
        path.rmdir()
        return
    path.unlink()


def reset_docker_run() -> Path:
    script_directory = Path(__file__).resolve().parent
    run_directory = script_directory / "docker_run"

    if os.path.lexists(run_directory):
        if is_link(run_directory) or run_directory.resolve() != run_directory:
            raise RuntimeError(f"Refusing to use symlinked or unexpected path: {run_directory}")
        if not run_directory.is_dir():
            raise RuntimeError(f"Expected a directory: {run_directory}")
    else:
        run_directory.mkdir()

    for name in DIRECTORIES:
        target = run_directory / name
        if os.path.lexists(target) and is_link(target):
            raise RuntimeError(f"Refusing to use symlinked or junction-based directory: {target}")
        if target.exists() and not target.is_dir():
            raise RuntimeError(f"Expected a directory: {target}")
        target.mkdir(exist_ok=True)
        for entry in target.iterdir():
            if entry.name != ".gitkeep":
                remove_entry(entry)

    return run_directory


if __name__ == "__main__":
    location = reset_docker_run()
    print(f"Reset generated contents under {location}")
