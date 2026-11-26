import importlib
import random
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

try:
    Image = importlib.import_module("PIL.Image")
except ImportError:
    Image = None

from core.generator import _generate_large_solution_grid, generate_unique_puzzle
from core.image_puzzle import load_1bit_image_grid
from core.solver import (
    LARGE_LINE_CACHE_LIMIT,
    MEMO_STATE_LIMIT,
    NonogramSolver,
    SolverResult,
    VisualizationStep,
)
from core.models import (
    MAX_PUZZLE_SIZE,
    MIN_PUZZLE_SIZE,
    Puzzle,
    generate_solution_grid,
    line_patterns,
)
from ui.app import resize_grid


EASY_UNIQUE_GRID = [[1] * 5 for _ in range(5)]
DECISION_REQUIRED_GRID = [
    [0, 0, 0, 0, 0],
    [0, 0, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [1, 1, 0, 0, 0],
    [1, 1, 0, 0, 0],
]


class SolverUniquenessTests(unittest.TestCase):
    def test_load_1bit_image_preserves_full_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bitmap.png"
            source = Image.new("RGB", (7, 9), "white")
            source.putpixel((1, 2), (0, 0, 0))
            source.putpixel((6, 8), (20, 20, 20))
            source.save(path)

            grid = load_1bit_image_grid(path)

        self.assertEqual((len(grid), len(grid[0])), (9, 7))
        self.assertEqual(grid[2][1], 1)
        self.assertEqual(grid[8][6], 1)
        self.assertEqual(sum(map(sum, grid)), 2)

    def test_resize_grid_preserves_overlap_and_fills_added_cells_with_zero(self):
        grid = [[1, 0, 1], [0, 1, 0]]

        resized = resize_grid(grid, 3, 5)

        self.assertEqual(
            resized,
            [[1, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
        )
        self.assertEqual(grid, [[1, 0, 1], [0, 1, 0]])

    def test_resize_grid_crops_rows_and_columns(self):
        resized = resize_grid([[1, 0, 1], [0, 1, 0], [1, 1, 1]], 2, 2)

        self.assertEqual(resized, [[1, 0], [0, 1]])

    def test_solution_grid_supports_larger_board_sizes(self):
        grid = generate_solution_grid(25)

        self.assertEqual(len(grid), 25)
        self.assertTrue(all(len(row) == 25 for row in grid))

    def test_solution_grid_enforces_configured_size_limits(self):
        with self.assertRaisesRegex(
            ValueError,
            f"between {MIN_PUZZLE_SIZE} and {MAX_PUZZLE_SIZE}",
        ):
            generate_solution_grid(MAX_PUZZLE_SIZE + 1)

        grid = generate_solution_grid(MIN_PUZZLE_SIZE)
        self.assertEqual(len(grid), MIN_PUZZLE_SIZE)

    def test_solution_grid_supports_rectangular_dimensions(self):
        grid = generate_solution_grid(5, width=7)

        self.assertEqual(len(grid), 5)
        self.assertTrue(all(len(row) == 7 for row in grid))

    def test_rectangular_random_grid_handles_empty_and_full_grids(self):
        with (
            patch("core.models.random.random", return_value=0.99),
            patch("core.models.random.randrange", side_effect=[6, 4]),
        ):
            empty_candidate = generate_solution_grid(7, density=0.2, width=5)

        self.assertEqual(empty_candidate[6][4], 1)
        self.assertEqual(sum(map(sum, empty_candidate)), 1)

        with (
            patch("core.models.random.random", return_value=0),
            patch("core.models.random.randrange", side_effect=[6, 4]),
        ):
            full_candidate = generate_solution_grid(7, density=0.8, width=5)

        self.assertEqual(full_candidate[6][4], 0)
        self.assertEqual(sum(map(sum, full_candidate)), 7 * 5 - 1)

    def test_generator_creates_unique_rectangular_puzzle(self):
        random_state = random.getstate()
        random.seed(0)
        try:
            generated = generate_unique_puzzle(5, width=7, max_attempts=30)
        finally:
            random.setstate(random_state)

        self.assertEqual((generated.puzzle.height, generated.puzzle.width), (5, 7))
        self.assertTrue(generated.puzzle.validate_solution(generated.solution))
        self.assertGreaterEqual(generated.decisions, 1)

        verification = NonogramSolver(generated.puzzle, max_solutions=2).solve()
        self.assertTrue(verification.unique)

    def test_generator_creates_tall_rectangular_puzzle(self):
        random_state = random.getstate()
        random.seed(0)
        try:
            generated = generate_unique_puzzle(9, width=7, max_attempts=30)
        finally:
            random.setstate(random_state)

        self.assertEqual((generated.puzzle.height, generated.puzzle.width), (9, 7))
        self.assertTrue(generated.puzzle.validate_solution(generated.solution))
        self.assertTrue(
            NonogramSolver(generated.puzzle, max_solutions=2).solve().unique
        )

    def test_solver_solves_rectangular_puzzle(self):
        grid = [
            [int(cell) for cell in row]
            for row in ["0011111", "1000110", "1100111", "0100110", "0111100"]
        ]
        puzzle = Puzzle.from_grid(grid)

        result = NonogramSolver(puzzle, max_solutions=2).solve()

        self.assertEqual((puzzle.height, puzzle.width), (5, 7))
        self.assertTrue(result.unique)
        self.assertEqual(result.solution, grid)
        self.assertTrue(puzzle.validate_solution(result.solution))
        self.assertTrue(
            all(
                len(step.board) == 5
                and all(len(row) == 7 for row in step.board)
                for step in result.steps
            )
        )

    def test_solver_handles_wide_and_tall_rectangles(self):
        for rows, expected_shape in (
            (["0011111", "1000110", "1100111", "0100110", "0111100"], (5, 7)),
            (["00101", "00001", "00110", "00010", "10001", "01110", "00000"], (7, 5)),
        ):
            puzzle = Puzzle.from_grid(rows)
            result = NonogramSolver(puzzle, max_solutions=2).solve()

            self.assertEqual((puzzle.height, puzzle.width), expected_shape)
            self.assertTrue(result.unique)
            self.assertEqual(len(result.solution), expected_shape[0])
            self.assertTrue(all(len(row) == expected_shape[1] for row in result.solution))

    def test_large_line_support_matches_pattern_enumeration(self):
        puzzle = Puzzle.from_grid([[0] * 5 for _ in range(5)])
        solver = NonogramSolver(puzzle)
        clues = (2, 1)
        length = 6
        pattern_masks = [solver._encode(pattern) for pattern in line_patterns(length, clues)]

        for known_cells in (
            [-1] * length,
            [1, -1, -1, -1, -1, -1],
            [-1, 0, -1, -1, 0, -1],
            [0, 0, 0, 0, 0, 0],
        ):
            required_filled = sum(
                1 << index for index, value in enumerate(known_cells) if value == 1
            )
            required_empty = sum(
                1 << index for index, value in enumerate(known_cells) if value == 0
            )
            compatible = [
                pattern
                for pattern in pattern_masks
                if pattern & required_filled == required_filled
                and pattern & required_empty == 0
            ]
            must_fill, can_fill, count, witness, _, _ = solver._large_line_result(
                clues,
                length,
                known_cells,
            )

            expected_any = 0
            expected_all = (1 << length) - 1
            for pattern in compatible:
                expected_any |= pattern
                expected_all &= pattern
            self.assertEqual((must_fill, can_fill, count), (
                expected_all if compatible else 0,
                expected_any,
                len(compatible),
            ))
            if compatible:
                self.assertIn(witness, compatible)

    def test_large_line_support_keeps_forced_cells_in_earlier_runs(self):
        puzzle = Puzzle.from_grid([[0] * 5 for _ in range(5)])
        solver = NonogramSolver(puzzle)
        cells = [1, 0, 1, 0, 1, 0]

        must_fill, can_fill, count, witness, _, _ = solver._large_line_result(
            (1, 1, 1),
            len(cells),
            cells,
        )

        expected = sum(1 << index for index, value in enumerate(cells) if value)
        self.assertEqual((must_fill, can_fill, count, witness), (
            expected,
            expected,
            1,
            expected,
        ))

    def test_large_line_result_prefers_balanced_branch_cells(self):
        puzzle = Puzzle.from_grid([[1, 1, 0, 0, 0]] + [[0] * 5 for _ in range(4)])
        solver = NonogramSolver(puzzle)

        result = solver._large_line_result((2,), 5, [-1] * 5)

        self.assertEqual(result[2], 4)
        self.assertEqual(result[4], 1)
        self.assertEqual(result[5], 0.5)

    def test_large_branch_skips_solved_lines(self):
        puzzle = Puzzle.from_grid([
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        solver = NonogramSolver(puzzle)
        board = [[-1] * puzzle.width for _ in range(puzzle.height)]
        for column in range(puzzle.width):
            solver._set_large_cell(board, 0, column, 1)

        branch = solver._select_large_branch(board)

        self.assertIsNotNone(branch)
        kind, index = branch[0], branch[1]
        self.assertFalse(kind == "row" and index == 0)
        self.assertIn(kind, ("row", "col"))
        cell_index = branch[5]
        self.assertGreaterEqual(cell_index, 0)
        self.assertEqual(
            board[index][cell_index] if kind == "row" else board[cell_index][index],
            -1,
        )

    def test_large_solver_solves_uniform_100_by_100_grid(self):
        grid = [[1] * 100 for _ in range(100)]
        puzzle = Puzzle.from_grid(grid)

        result = NonogramSolver(puzzle, max_steps=8).solve()

        self.assertEqual(result.solution, grid)
        self.assertEqual(result.nodes, 1)
        self.assertTrue(result.unique)

    def test_solver_uses_large_mode_for_large_line_domains_below_area_threshold(self):
        grid = [
            [1 if column % 3 == 0 else 0 for column in range(30)]
            for _ in range(30)
        ]
        solver = NonogramSolver(Puzzle.from_grid(grid))

        self.assertTrue(solver._large_mode)
        self.assertGreater(solver._estimate_line_pattern_count(30, (1,) * 10), 16384)

    def test_solver_memoizes_unsatisfiable_domain_states(self):
        puzzle = Puzzle(
            height=2,
            width=2,
            row_clues=((2,), (2,)),
            col_clues=((1,), (1,)),
        )
        solver = NonogramSolver(puzzle, max_solutions=2)

        result = solver.solve()

        self.assertIsNone(result.solution)
        self.assertGreaterEqual(len(solver._memo_unsat_states), 1)

    def test_solver_memo_is_bounded_with_node_limit(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle, max_solutions=2, max_nodes=10)

        result = solver.solve()

        self.assertTrue(solver._memo_enabled)
        self.assertLessEqual(len(solver._memo_unsat_states), MEMO_STATE_LIMIT)
        self.assertLessEqual(len(solver._large_memo_unsat_states), MEMO_STATE_LIMIT)
        self.assertIsNotNone(result)

    def test_solver_memo_states_have_a_fixed_memory_bound(self):
        puzzle = Puzzle.from_grid([[0] * 5 for _ in range(5)])
        solver = NonogramSolver(puzzle)

        for index in range(MEMO_STATE_LIMIT + 1):
            solver._memo_add((
                tuple((index,) for _ in range(puzzle.height)),
                tuple((index,) for _ in range(puzzle.width)),
            ))

        self.assertEqual(len(solver._memo_unsat_states), MEMO_STATE_LIMIT)

    def test_duplicate_visualization_steps_are_counted_once(self):
        solver = NonogramSolver(Puzzle.from_grid([[0] * 5 for _ in range(5)]))
        step = VisualizationStep(
            board=[[None] * 5 for _ in range(5)],
            explanation="Repeated propagation",
            phase="state",
        )

        solver._record_step(step)
        solver._record_step(step)

        self.assertEqual(solver.total_steps, 1)
        self.assertEqual(len(solver.steps), 1)

    def test_trace_retains_early_and_recent_steps_after_limit(self):
        solver = NonogramSolver(
            Puzzle.from_grid([[0] * 5 for _ in range(5)]),
            max_steps=4,
        )

        for index in range(6):
            solver._record_step(VisualizationStep(
                board=[[index % 2] * 5 for _ in range(5)],
                explanation=f"Step {index}",
                phase="decision",
                candidate_number=index + 1,
            ))

        self.assertEqual(
            [step.explanation for step in solver.steps],
            ["Step 0", "Step 1", "Step 4", "Step 5"],
        )
        self.assertEqual(solver.total_steps, 6)
        self.assertEqual(solver.omitted_steps, 2)

    def test_large_solver_reuses_board_when_backtracking(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle, max_solutions=2)
        solver._large_mode = True

        result = solver.solve()

        self.assertEqual(result.solutions_found, 2)
        self.assertEqual(result.nodes, 3)
        self.assertFalse(result.unique)
        self.assertEqual(solver._large_unknown, puzzle.height * puzzle.width)
        self.assertFalse(any(solver._large_row_ones + solver._large_row_zeros))
        self.assertFalse(any(solver._large_col_ones + solver._large_col_zeros))
        self.assertTrue(all(puzzle.validate_solution(solution) for solution in (
            step.board
            for step in result.steps
            if step.phase == "solved"
        )))

    def test_large_branch_orders_values_by_propagation_and_prefers_empty_on_tie(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle)
        board = [[-1] * puzzle.width for _ in range(puzzle.height)]

        values = solver._order_large_branch_values(board, 0, 0, preferred_value=1)

        self.assertEqual(values, (0, 1))
        self.assertEqual(board, [[-1, -1], [-1, -1]])
        self.assertEqual(solver._large_unknown, puzzle.height * puzzle.width)
        self.assertFalse(any(solver._large_row_ones + solver._large_row_zeros))
        self.assertFalse(any(solver._large_col_ones + solver._large_col_zeros))

    def test_large_branch_selection_checks_touched_lines_first(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle)
        board = [[-1] * puzzle.width for _ in range(puzzle.height)]

        with patch.object(
            solver,
            "_large_line_result_masks",
            wraps=solver._large_line_result_masks,
        ) as line_result:
            branch = solver._select_large_branch(board, {(True, 0)})

        self.assertEqual(branch[0:2], ("row", 0))
        self.assertGreater(line_result.call_count, 2)

    def test_large_branch_selection_falls_back_when_touched_lines_are_determined(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle)
        board = [[-1] * puzzle.width for _ in range(puzzle.height)]
        solver._set_large_cell(board, 0, 0, 1)

        branch = solver._select_large_branch(board, {(True, 0)})

        self.assertIsNotNone(branch[0])
        self.assertNotEqual(branch[0:2], ("row", 0))

    def test_large_branch_selection_prefers_lines_with_more_conflicts(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle)
        board = [[-1] * puzzle.width for _ in range(puzzle.height)]
        solver._large_row_weights[1] += 1

        branch = solver._select_large_branch(board)

        self.assertEqual(branch[0:2], ("row", 1))

    def test_large_search_increases_weight_of_conflicting_line(self):
        puzzle = Puzzle(
            height=2,
            width=2,
            row_clues=((2,), (2,)),
            col_clues=((1,), (1,)),
        )
        solver = NonogramSolver(puzzle)
        solver._large_mode = True

        result = solver.solve()

        self.assertIsNone(result.solution)
        self.assertEqual(solver._large_col_weights, [2, 1])
        self.assertEqual(solver._large_row_weights, [1, 1])

    def test_large_solver_search_does_not_use_python_recursion(self):
        width = 1100
        puzzle = Puzzle.from_grid([[0] * width])
        solver = NonogramSolver(puzzle, max_steps=2)
        solver._large_mode = True

        def select_next_cell(board, touched_lines=None):
            column = next(
                index for index, value in enumerate(board[0]) if value == -1
            )
            return "row", 0, 0, (1 << width) - 1, 1 << column, column

        with patch.object(solver, "_propagate_large", return_value=True), \
                patch.object(solver, "_select_large_branch", side_effect=select_next_cell), \
                patch.object(Puzzle, "validate_solution", return_value=True):
            result = solver.solve()

        self.assertEqual(result.nodes, width + 1)
        self.assertEqual(result.decisions, width)
        self.assertEqual(result.solutions_found, 1)
        self.assertEqual(solver._large_unknown, width)
        self.assertTrue(all(value == -1 for value in solver._large_board[0]))

    def test_large_line_cache_has_a_fixed_memory_bound(self):
        solver = NonogramSolver(Puzzle.from_grid([[0] * 5 for _ in range(5)]))

        for index in range(LARGE_LINE_CACHE_LIMIT + 1):
            key = ((index,), index + 1, index, index + 1)
            solver._cache_large_line_result(
                key,
                (0, 0, 0, 0, -1, 0.0, (0,)),
            )

        self.assertEqual(len(solver._large_line_cache), LARGE_LINE_CACHE_LIMIT)
        self.assertNotIn(((0,), 1, 0, 1), solver._large_line_cache)
        self.assertIn(
            ((LARGE_LINE_CACHE_LIMIT,), LARGE_LINE_CACHE_LIMIT + 1,
             LARGE_LINE_CACHE_LIMIT, LARGE_LINE_CACHE_LIMIT + 1),
            solver._large_line_cache,
        )

    def test_puzzle_rejects_ragged_grid_and_wrong_solution_shape(self):
        with self.assertRaisesRegex(ValueError, "same non-zero width"):
            Puzzle.from_grid(["00100", "111"])

        puzzle = Puzzle.from_grid(["00100"] * 5)
        self.assertFalse(puzzle.validate_solution([[0] * 4 for _ in range(5)]))

    def test_large_generator_returns_unique_puzzle(self):
        template = ["00110", "01001", "00111", "11000", "00001"]
        scaled = []
        for row in template:
            scaled_row = [int(cell) for cell in "".join(cell * 6 for cell in row)]
            scaled.extend([scaled_row] * 6)
        with patch("core.generator._generate_large_solution_grid", return_value=scaled):
            generated = generate_unique_puzzle(30, max_attempts=1)

        self.assertEqual((generated.puzzle.height, generated.puzzle.width), (30, 30))
        self.assertEqual(generated.attempts, 1)
        self.assertGreaterEqual(generated.decisions, 1)
        self.assertTrue(generated.puzzle.validate_solution(generated.solution))

    def test_large_generator_supports_rectangular_dimensions(self):
        random_state = random.getstate()
        random.seed(5)
        try:
            generated = generate_unique_puzzle(30, width=25, max_attempts=30)
        finally:
            random.setstate(random_state)

        self.assertEqual((generated.puzzle.height, generated.puzzle.width), (30, 25))
        self.assertTrue(generated.puzzle.validate_solution(generated.solution))

    def test_large_solution_grid_has_irregular_detail(self):
        random.seed(0)

        grid = _generate_large_solution_grid(30)
        longest_identical_row_streak = 1
        current_streak = 1
        for index in range(1, len(grid)):
            if grid[index] == grid[index - 1]:
                current_streak += 1
                longest_identical_row_streak = max(
                    longest_identical_row_streak,
                    current_streak,
                )
            else:
                current_streak = 1

        self.assertGreater(len({tuple(row) for row in grid}), 5)
        self.assertLessEqual(longest_identical_row_streak, 3)

    def test_solver_detects_multiple_solutions(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])

        result = NonogramSolver(puzzle, max_solutions=2).solve()

        self.assertEqual(result.solutions_found, 2)
        self.assertFalse(result.unique)
        self.assertIsNotNone(result.alternate_solution)
        self.assertNotEqual(result.solution, result.alternate_solution)
        self.assertTrue(puzzle.validate_solution(result.alternate_solution))
        self.assertTrue(
            any(
                solution != [[1, 0], [0, 1]]
                for solution in (result.solution, result.alternate_solution)
            )
        )

    def test_large_solver_retains_alternate_solution(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])
        solver = NonogramSolver(puzzle, max_solutions=2)
        solver._large_mode = True

        result = solver.solve()

        self.assertEqual(result.solutions_found, 2)
        self.assertFalse(result.unique)
        self.assertIsNotNone(result.alternate_solution)
        self.assertNotEqual(result.solution, result.alternate_solution)
        self.assertTrue(puzzle.validate_solution(result.alternate_solution))
        self.assertTrue(
            any(
                solution != [[1, 0], [0, 1]]
                for solution in (result.solution, result.alternate_solution)
            )
        )

    def test_solver_proves_unique_solution(self):
        puzzle = Puzzle.from_grid([[1, 1], [1, 1]])

        result = NonogramSolver(puzzle, max_solutions=2).solve()

        self.assertEqual(result.solutions_found, 1)
        self.assertTrue(result.unique)
        self.assertTrue(result.search_exhausted)

    def test_solver_does_not_claim_uniqueness_when_node_limited(self):
        puzzle = Puzzle.from_grid([[1, 0], [0, 1]])

        result = NonogramSolver(puzzle, max_solutions=2, max_nodes=1).solve()

        self.assertTrue(result.node_limit_reached)
        self.assertIsNone(result.unique)

    def test_generation_rejects_ambiguous_candidate(self):
        ambiguous_grid = [[int(row == column) for column in range(5)] for row in range(5)]

        with patch(
            "core.generator.generate_solution_grid",
            side_effect=[ambiguous_grid, EASY_UNIQUE_GRID, DECISION_REQUIRED_GRID],
        ):
            generated = generate_unique_puzzle(5, max_attempts=3, min_decisions=3)

        self.assertEqual(generated.attempts, 3)
        self.assertTrue(generated.puzzle.validate_solution(generated.solution))
        self.assertGreaterEqual(generated.decisions, 3)
        verification = NonogramSolver(
            generated.puzzle,
            max_solutions=2,
        ).solve()
        self.assertTrue(verification.unique)
        self.assertGreater(len(verification.steps), 2)

    def test_generation_rejects_unique_but_easy_candidate(self):
        with patch(
            "core.generator.generate_solution_grid",
            side_effect=[EASY_UNIQUE_GRID, DECISION_REQUIRED_GRID],
        ):
            generated = generate_unique_puzzle(5, max_attempts=2)

        self.assertEqual(generated.attempts, 2)
        self.assertGreaterEqual(generated.decisions, 1)

    def test_generation_reports_exhausted_attempts(self):
        with patch("core.generator.generate_solution_grid", return_value=EASY_UNIQUE_GRID):
            with self.assertRaisesRegex(RuntimeError, "at least 1 decision"):
                generate_unique_puzzle(5, max_attempts=1)

    def test_generation_honors_cancellation(self):
        cancel_event = Event()
        cancel_event.set()

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            generate_unique_puzzle(5, cancel_event=cancel_event)


if __name__ == "__main__":
    unittest.main()
