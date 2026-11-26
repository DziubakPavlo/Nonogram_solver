from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core.models import DEMO, MAX_PUZZLE_SIZE, MIN_PUZZLE_SIZE, Puzzle

_LIBRARY_VERSION = 1
_PRESET_GRIDS = (
    ("Demo image", DEMO),
    ("Cross", ["00100", "00100", "11111", "00100", "00100"]),
    ("Smile", ["01110", "10001", "10001", "00000", "10001"]),
    ("Heart", ["0110110", "1111111", "1111111", "0111110", "0011100", "0001000", "0000000"]),
)


@dataclass(frozen=True)
class PuzzleLibraryEntry:
    name: str
    grid: list[list[int]]
    builtin: bool


def _default_library_path() -> Path:
    project_root = Path(__file__).resolve().parents[1]
    return project_root / "data" / "puzzles.json"


def _legacy_library_path() -> Path:
    app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return app_data / "NonogramAI" / "puzzles.json"


def _normalise_grid(grid: list[list[int]] | list[str]) -> list[list[int]]:
    puzzle = Puzzle.from_grid(grid)
    if not (
        MIN_PUZZLE_SIZE <= puzzle.height <= MAX_PUZZLE_SIZE
        and MIN_PUZZLE_SIZE <= puzzle.width <= MAX_PUZZLE_SIZE
    ):
        raise ValueError(
            f"Puzzle dimensions must be between {MIN_PUZZLE_SIZE} and {MAX_PUZZLE_SIZE}."
        )
    return [
        [int(cell) for cell in row] if isinstance(row, str) else list(row)
        for row in grid
    ]


def _read_saved(path: Path) -> list[PuzzleLibraryEntry]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read puzzle library: {error}") from error

    if not isinstance(content, dict) or content.get("version") != _LIBRARY_VERSION:
        raise ValueError("Puzzle library has an unsupported or invalid format.")
    records = content.get("puzzles")
    if not isinstance(records, list):
        raise ValueError("Puzzle library must contain a puzzles list.")

    entries = []
    seen_names: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Puzzle library contains an invalid entry.")
        name, grid = record.get("name"), record.get("grid")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every saved puzzle must have a non-empty name.")
        if not isinstance(grid, list) or not all(isinstance(row, str) for row in grid):
            raise ValueError(f"Saved puzzle '{name}' has an invalid grid.")
        normalised = _normalise_grid(grid)
        key = name.strip().casefold()
        if key in seen_names:
            raise ValueError(f"Puzzle library contains duplicate name '{name}'.")
        seen_names.add(key)
        entries.append(PuzzleLibraryEntry(name.strip(), normalised, False))
    return entries


def _write_saved(path: Path, entries: list[PuzzleLibraryEntry]) -> None:
    payload = {
        "version": _LIBRARY_VERSION,
        "puzzles": [
            {"name": entry.name, "grid": ["".join(map(str, row)) for row in entry.grid]}
            for entry in sorted(entries, key=lambda item: item.name.casefold())
        ],
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    except OSError as error:
        raise OSError(f"Could not save puzzle library: {error}") from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _library_path(path: Path | None) -> Path:
    if path is not None:
        return path

    destination = _default_library_path()
    legacy = _legacy_library_path()
    if not destination.exists() and legacy.exists():
        entries = _read_saved(legacy)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_saved(destination, entries)
        try:
            legacy.unlink()
        except OSError as error:
            raise OSError(
                f"Puzzle library was copied to '{destination}', but the old file "
                f"could not be removed from '{legacy}': {error}"
            ) from error
    return destination


def list_puzzles(library_path: Path | None = None) -> list[PuzzleLibraryEntry]:
    presets = [
        PuzzleLibraryEntry(name, _normalise_grid(grid), True)
        for name, grid in _PRESET_GRIDS
    ]
    path = _library_path(library_path)
    if not path.exists():
        return presets

    saved = _read_saved(path)
    preset_names = {entry.name.casefold() for entry in presets}
    if any(entry.name.casefold() in preset_names for entry in saved):
        raise ValueError("Saved puzzle names cannot duplicate built-in puzzle names.")
    return presets + saved


def save_puzzle(
    name: str,
    grid: list[list[int]] | list[str],
    library_path: Path | None = None,
) -> None:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Puzzle name cannot be empty.")
    normalised = _normalise_grid(grid)
    path = _library_path(library_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    entries = _read_saved(path) if path.exists() else []
    preset_names = {preset_name.casefold() for preset_name, _ in _PRESET_GRIDS}
    if clean_name.casefold() in preset_names:
        raise ValueError("That name is reserved for a built-in puzzle.")

    saved = {entry.name.casefold(): entry for entry in entries}
    saved[clean_name.casefold()] = PuzzleLibraryEntry(clean_name, normalised, False)
    _write_saved(path, list(saved.values()))


def delete_saved_puzzle(name: str, library_path: Path | None = None) -> None:
    path = _library_path(library_path)
    if not path.exists():
        raise ValueError("There are no saved puzzles to delete.")
    entries = _read_saved(path)
    remaining = [entry for entry in entries if entry.name.casefold() != name.casefold()]
    if len(remaining) == len(entries):
        raise ValueError(f"Saved puzzle '{name}' was not found.")
    if not remaining:
        try:
            path.unlink()
        except OSError as error:
            raise OSError(f"Could not update puzzle library: {error}") from error
        return
    _write_saved(path, remaining)
