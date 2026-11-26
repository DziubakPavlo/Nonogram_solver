from __future__ import annotations

import random
from dataclasses import dataclass
from threading import Event
from typing import Callable, Optional

from core.solver import NonogramSolver
from core.models import (
    MAX_PUZZLE_SIZE,
    MIN_PUZZLE_SIZE,
    Puzzle,
    generate_solution_grid,
)

_LARGE_PUZZLE_TEMPLATES = (
    ("00110", "01001", "00111", "11000", "00001"),
    ("00101", "10001", "01110", "01000", "10010"),
    ("01001", "11000", "00000", "00010", "10010"),
    ("00010", "10110", "01001", "00011", "00110"),
    ("01000", "10000", "01001", "00011", "00000"),
    ("10100", "00100", "01000", "10100", "01001"),
    ("01101", "00001", "11010", "01100", "00010"),
    ("10110", "10011", "10001", "00110", "10000"),
)


@dataclass(frozen=True)
class GeneratedPuzzle:
    puzzle: Puzzle
    solution: list[list[int]]
    attempts: int
    nodes: int
    decisions: int
    backtracks: int


def _generate_large_solution_grid(size: int, width: Optional[int] = None) -> list[list[int]]:
    height = size
    width = width if width is not None else size
    template = [
        [int(cell) for cell in row]
        for row in random.choice(_LARGE_PUZZLE_TEMPLATES)
    ]
    if random.randrange(2):
        template = [list(row) for row in zip(*template)]
    if random.randrange(2):
        template.reverse()
    if random.randrange(2):
        template = [row[::-1] for row in template]
    if random.randrange(2):
        template = [[1 - cell for cell in row] for row in template]

    detailed_grid: list[list[int]] = []
    for row in template:
        detailed_row = [cell for cell in row for _ in range(4)]
        detailed_grid.extend([detailed_row[:] for _ in range(4)])

    boundary_cells = []
    for row in range(len(detailed_grid)):
        for column in range(len(detailed_grid[row])):
            neighbors = (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            )
            if any(
                0 <= neighbor_row < len(detailed_grid)
                and 0 <= neighbor_column < len(detailed_grid[row])
                and detailed_grid[neighbor_row][neighbor_column] != detailed_grid[row][column]
                for neighbor_row, neighbor_column in neighbors
            ):
                boundary_cells.append((row, column))

    detail_count = random.randint(1, max(1, len(boundary_cells) // 12))
    for row, column in random.sample(boundary_cells, detail_count):
        detailed_grid[row][column] = 1 - detailed_grid[row][column]

    for row_index, row in enumerate(detailed_grid):
        shift = random.choice((-1, 0, 1))
        if shift > 0:
            detailed_grid[row_index] = [0] * shift + row[:-shift]
        elif shift < 0:
            detailed_grid[row_index] = row[-shift:] + [0] * -shift

    return [
        [
            detailed_grid[min(row * len(detailed_grid) // height, len(detailed_grid) - 1)][
                min(column * len(detailed_grid[0]) // width, len(detailed_grid[0]) - 1)
            ]
            for column in range(width)
        ]
        for row in range(height)
    ]


def generate_unique_puzzle(
    size: int,
    *,
    width: Optional[int] = None,
    max_attempts: int = 200,
    max_nodes_per_attempt: int = 20000,
    min_decisions: Optional[int] = None,
    cancel_event: Optional[Event] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> GeneratedPuzzle:
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive.")
    if max_nodes_per_attempt < 1:
        raise ValueError("max_nodes_per_attempt must be positive.")
    if min_decisions is not None and min_decisions < 0:
        raise ValueError("min_decisions cannot be negative.")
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
    required_decisions = (
        min_decisions
        if min_decisions is not None
        else 1 if max(height, width) > 20 else max(1, min(height, width) // 4)
    )

    cancel_event = cancel_event or Event()
    nodes_used = 0

    for attempt in range(1, max_attempts + 1):
        if cancel_event.is_set():
            raise RuntimeError("Puzzle generation was cancelled.")

        if max(height, width) > 20:
            solution = _generate_large_solution_grid(height, width)
        else:
            solution = generate_solution_grid(
                height,
                density=random.uniform(0.35, 0.65),
                width=width,
            )
        puzzle = Puzzle.from_grid(solution)

        def report_progress(nodes: int) -> None:
            if progress_callback is not None:
                progress_callback(nodes_used + nodes)

        result = NonogramSolver(
            puzzle,
            max_steps=2,
            max_candidates_per_step=1,
            max_solutions=2,
            max_nodes=max_nodes_per_attempt,
            cancel_event=cancel_event,
            progress_callback=report_progress,
        ).solve()
        nodes_used += result.nodes

        if result.cancelled:
            raise RuntimeError("Puzzle generation was cancelled.")
        if result.unique is True and result.decisions >= required_decisions:
            return GeneratedPuzzle(
                puzzle=puzzle,
                solution=solution,
                attempts=attempt,
                nodes=nodes_used,
                decisions=result.decisions,
                backtracks=result.backtracks,
            )

    decision_word = "decision" if required_decisions == 1 else "decisions"
    raise RuntimeError(
        f"Could not find a uniquely solvable {width}×{height} puzzle requiring "
        f"at least {required_decisions} {decision_word} within {max_attempts} attempts. "
        "Try a smaller board or lower the difficulty threshold."
    )
