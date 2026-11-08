"""Reset generated Docker Compose demonstration files."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


DIRECTORIES = ("allocation", "outputs", "models", "examples", "predictions")
DIRECT_CONTAINER_NAMES = {"3170205-part-a-pipeline", "3170205-part-a-predict"}
LOCAL_GENERATED_FILES = ("examples/local_predictions.csv",)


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


def remove_docker_containers() -> int:
    """Remove this project's Compose one-offs and named direct-run containers."""
    if shutil.which("docker") is None:
        raise RuntimeError("Docker CLI is required to remove Part A containers.")

    listed = subprocess.run(
        ["docker", "container", "ls", "--all", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        message = listed.stderr.strip() or "Docker could not list containers."
        raise RuntimeError(message)

    ids = set()
    for line in listed.stdout.splitlines():
        container_id, _, name = line.partition("\t")
        if name in DIRECT_CONTAINER_NAMES:
            ids.add(container_id)

    compose = subprocess.run(
        [
            "docker",
            "container",
            "ls",
            "--all",
            "--quiet",
            "--filter",
            "label=com.docker.compose.project=part_a",
            "--filter",
            "label=com.docker.compose.oneoff=True",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if compose.returncode != 0:
        message = compose.stderr.strip() or "Docker could not find Compose containers."
        raise RuntimeError(message)
    ids.update(line.strip() for line in compose.stdout.splitlines() if line.strip())

    if ids:
        removed = subprocess.run(
            ["docker", "container", "rm", "--force", *sorted(ids)],
            capture_output=True,
            text=True,
            check=False,
        )
        if removed.returncode != 0:
            message = removed.stderr.strip() or "Docker could not remove Part A containers."
            raise RuntimeError(message)
    return len(ids)


def reset_docker_run() -> tuple[Path, int]:
    script_directory = Path(__file__).resolve().parent
    run_directory = script_directory / "docker_run"

    if os.path.lexists(run_directory):
        if is_link(run_directory) or run_directory.resolve() != run_directory:
            raise RuntimeError(f"Refusing to use symlinked or unexpected path: {run_directory}")
        if not run_directory.is_dir():
            raise RuntimeError(f"Expected a directory: {run_directory}")
    else:
        run_directory.mkdir()

    removed_containers = remove_docker_containers()
    for relative_path in LOCAL_GENERATED_FILES:
        generated_file = script_directory / relative_path
        if os.path.lexists(generated_file):
            if is_link(generated_file) or not generated_file.is_file():
                raise RuntimeError(f"Refusing to remove unexpected path: {generated_file}")
            generated_file.unlink()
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

    return run_directory, removed_containers


if __name__ == "__main__":
    location, removed_containers = reset_docker_run()
    print(f"Removed {removed_containers} Part A Docker containers.")
    print(f"Reset generated contents under {location}")
