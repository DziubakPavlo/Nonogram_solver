import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import core.puzzle_library as puzzle_library
from core.puzzle_library import (
    delete_saved_puzzle,
    list_puzzles,
    save_puzzle,
)
from core.solver import NonogramSolver
from core.models import Puzzle


class PuzzleLibraryTests(unittest.TestCase):
    def test_builtin_puzzles_have_unique_solutions(self):
        with tempfile.TemporaryDirectory() as directory:
            entries = list_puzzles(Path(directory) / "puzzles.json")

        self.assertGreaterEqual(len(entries), 3)
        self.assertTrue(all(entry.builtin for entry in entries))
        for entry in entries:
            result = NonogramSolver(Puzzle.from_grid(entry.grid), max_solutions=2).solve()
            self.assertTrue(result.unique, entry.name)

    def test_save_and_reload_puzzle(self):
        grid = ["00110", "01001", "00111", "11000", "00001"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            save_puzzle("My puzzle", grid, path)
            entries = list_puzzles(path)

        saved = next(entry for entry in entries if entry.name == "My puzzle")
        self.assertFalse(saved.builtin)
        self.assertEqual(saved.grid, [[int(cell) for cell in row] for row in grid])

    def test_save_and_reload_rectangular_puzzle(self):
        grid = ["0011111", "1000110", "1100111", "0100110", "0111100"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            save_puzzle("Wide puzzle", grid, path)
            saved = next(
                entry for entry in list_puzzles(path) if entry.name == "Wide puzzle"
            )

        puzzle = Puzzle.from_grid(saved.grid)
        self.assertEqual((puzzle.height, puzzle.width), (5, 7))

    def test_saving_existing_name_replaces_saved_puzzle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            save_puzzle("My puzzle", ["11111"] * 5, path)
            save_puzzle("MY PUZZLE", ["00100"] * 5, path)
            saved = [entry for entry in list_puzzles(path) if not entry.builtin]

        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].name, "MY PUZZLE")
        self.assertEqual(saved[0].grid, [[0, 0, 1, 0, 0]] * 5)

    def test_delete_saved_puzzle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            save_puzzle("To delete", ["11111"] * 5, path)
            delete_saved_puzzle("to delete", path)
            entries = list_puzzles(path)

        self.assertFalse(any(entry.name == "To delete" for entry in entries))
        self.assertFalse(path.exists())

    def test_corrupt_library_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            path.write_text("{ invalid json", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Could not read puzzle library"):
                list_puzzles(path)

    def test_saved_names_cannot_conflict_with_presets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"

            with self.assertRaisesRegex(ValueError, "reserved"):
                save_puzzle("cross", ["11111"] * 5, path)

    def test_invalid_saved_data_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.json"
            path.write_text(
                json.dumps({"version": 1, "puzzles": [{"name": "Bad", "grid": ["12345"] * 5}]}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "cells must be 0 or 1"):
                list_puzzles(path)

    def test_legacy_library_is_moved_to_project_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project_file = root / "project" / "data" / "puzzles.json"
            legacy_file = root / "appdata" / "puzzles.json"
            save_puzzle("Legacy puzzle", ["00100"] * 5, legacy_file)

            with (
                patch.object(puzzle_library, "_default_library_path", return_value=project_file),
                patch.object(puzzle_library, "_legacy_library_path", return_value=legacy_file),
            ):
                entries = list_puzzles()

            self.assertTrue(project_file.exists())
            self.assertFalse(legacy_file.exists())
            self.assertTrue(any(entry.name == "Legacy puzzle" for entry in entries))

    def test_legacy_library_is_preserved_if_migration_fails_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project_file = root / "project" / "data" / "puzzles.json"
            legacy_file = root / "appdata" / "puzzles.json"
            legacy_file.parent.mkdir(parents=True)
            legacy_file.write_text("{ broken", encoding="utf-8")

            with (
                patch.object(puzzle_library, "_default_library_path", return_value=project_file),
                patch.object(puzzle_library, "_legacy_library_path", return_value=legacy_file),
            ):
                with self.assertRaisesRegex(ValueError, "Could not read puzzle library"):
                    list_puzzles()

            self.assertTrue(legacy_file.exists())
            self.assertFalse(project_file.exists())


if __name__ == "__main__":
    unittest.main()
