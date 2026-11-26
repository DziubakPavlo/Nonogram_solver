from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

MIN_PUZZLE_SIZE = 5
MAX_PUZZLE_SIZE = 2000

DEMO = [
    "0011111100",
    "0111111110",
    "1110011111",
    "1100000011",
    "1101101101",
    "1110011111",
    "0111111110",
    "0011111100",
    "0001101100",
    "0011001100",
]


def line_clues(line: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    runs: list[int] = []
    count = 0

    for value in line:
        if value:
            count += 1
        elif count:
            runs.append(count)
            count = 0

    if count:
        runs.append(count)

    return tuple(runs) if runs else (0,)


def make_clues(
    grid: list[list[int]] | list[str],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    normalised: list[list[int]] = []
    for row in grid:
        if isinstance(row, str):
            normalised.append([int(ch) for ch in row])
        else:
            normalised.append(list(row))

    rows = tuple(line_clues(row) for row in normalised)
    cols = tuple(
        line_clues([normalised[r][c] for r in range(len(normalised))])
        for c in range(len(normalised[0]))
    )
    return rows, cols


@lru_cache(maxsize=4096)
def _line_patterns_cached(length: int, clues: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Generate every binary line satisfying its run clues."""
    if clues == (0,):
        return ((0,) * length,)

    run_count = len(clues)
    minimum = sum(clues) + run_count - 1
    if minimum > length:
        return ()

    extra = length - minimum
    patterns: list[tuple[int, ...]] = []

    def distribute(index: int, remaining: int, extras: list[int]) -> None:
        if index == run_count + 1:
            if remaining != 0:
                return

            gaps = list(extras)
            bits: list[int] = []
            bits.extend([0] * gaps[0])

            for i, run in enumerate(clues):
                bits.extend([1] * run)
                if i < run_count - 1:
                    bits.extend([0] * (1 + gaps[i + 1]))

            bits.extend([0] * gaps[-1])

            if len(bits) == length:
                patterns.append(tuple(bits))
            return

        for value in range(remaining + 1):
            distribute(index + 1, remaining - value, extras + [value])

    distribute(0, extra, [])
    return tuple(patterns)


def line_patterns(length: int, clues: tuple[int, ...]) -> list[tuple[int, ...]]:
    return list(_line_patterns_cached(length, clues))


def generate_solution_grid(
    size: int,
    density: float = 0.45,
    *,
    width: int | None = None,
) -> list[list[int]]:
    """Create a random square or rectangular solution grid."""
    height = size
    width = width if width is not None else size
    if not MIN_PUZZLE_SIZE <= height <= MAX_PUZZLE_SIZE:
        raise ValueError(
            f"Puzzle height must be between {MIN_PUZZLE_SIZE} and {MAX_PUZZLE_SIZE}."
        )
    if not MIN_PUZZLE_SIZE <= width <= MAX_PUZZLE_SIZE:
        raise ValueError(
            f"Puzzle width must be between {MIN_PUZZLE_SIZE} and {MAX_PUZZLE_SIZE}."
        )
    if not 0.2 <= density <= 0.8:
        raise ValueError("Grid density must be between 0.2 and 0.8.")

    grid = [
        [int(random.random() < density) for _ in range(width)]
        for _ in range(height)
    ]
    if not any(map(any, grid)):
        grid[random.randrange(height)][random.randrange(width)] = 1
    elif all(all(row) for row in grid):
        grid[random.randrange(height)][random.randrange(width)] = 0
    return grid


@dataclass(frozen=True)
class Puzzle:
    height: int
    width: int
    row_clues: tuple[tuple[int, ...], ...]
    col_clues: tuple[tuple[int, ...], ...]

    @classmethod
    def from_grid(cls, grid: list[list[int]] | list[str]) -> "Puzzle":
        if not grid:
            raise ValueError("Puzzle grid cannot be empty.")

        normalised: list[list[int]] = []
        for row in grid:
            if isinstance(row, str):
                normalised.append([int(ch) for ch in row])
            else:
                normalised.append(list(row))

        height = len(normalised)
        width = len(normalised[0])
        if width == 0 or any(len(row) != width for row in normalised):
            raise ValueError("Puzzle rows must have the same non-zero width.")
        if any(value not in (0, 1) for row in normalised for value in row):
            raise ValueError("Puzzle grid cells must be 0 or 1.")

        row_clues = tuple(line_clues(row) for row in normalised)
        col_clues = tuple(
            line_clues([normalised[r][c] for r in range(height)])
            for c in range(width)
        )
        return cls(height=height, width=width, row_clues=row_clues, col_clues=col_clues)

    def validate_solution(self, grid: list[list[int]]) -> bool:
        if (
            len(grid) != self.height
            or any(len(row) != self.width for row in grid)
            or any(value not in (0, 1) for row in grid for value in row)
        ):
            return False
        return make_clues(grid) == (self.row_clues, self.col_clues)
