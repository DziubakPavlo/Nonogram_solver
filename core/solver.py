from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import comb, log2
from threading import Event
from time import monotonic
from typing import Callable, Optional, Sequence

from core.models import Puzzle, line_patterns

Pattern = int
Domains = list[list[Pattern]]
Focus = Optional[tuple[str, int]]
LARGE_LINE_CACHE_LIMIT = 16384
LARGE_LINE_CACHE_CELL_LIMIT = 500000
LARGE_LINE_DOMAIN_LIMIT = 16384
MEMO_STATE_LIMIT = 65536
TRACE_SAMPLE_INTERVAL = 500
LargeLineResult = tuple[int, int, int, int, int, float, tuple[int, ...]]


@dataclass
class VisualizationStep:
    board: list[list[Optional[int]]]
    explanation: str
    focus: Focus = None
    row_domain_sizes: tuple[int, ...] = ()
    col_domain_sizes: tuple[int, ...] = ()
    phase: str = "state"
    candidate_patterns: tuple[str, ...] = ()
    selected_candidate: Optional[str] = None
    candidate_number: int = 0
    candidate_total: int = 0


@dataclass
class SolverResult:
    solution: Optional[list[list[int]]]
    steps: list[VisualizationStep]
    nodes: int
    message: str
    alternate_solution: Optional[list[list[int]]] = None
    total_steps: int = 0
    omitted_steps: int = 0
    cancelled: bool = False
    solutions_found: int = 0
    unique: Optional[bool] = None
    search_exhausted: bool = False
    node_limit_reached: bool = False
    decisions: int = 0
    backtracks: int = 0


@dataclass
class _LargeSearchFrame:
    trail: list[tuple[int, int]]
    row: int
    column: int
    values: tuple[int, int]
    next_candidate: int = 0
    candidate_active: bool = False
    solutions_before: int = 0


class NonogramSolver:
    def __init__(
        self,
        puzzle: Puzzle,
        *,
        max_steps: int = 1200,
        max_candidates_per_step: int = 128,
        max_solutions: int = 1,
        max_nodes: Optional[int] = None,
        cancel_event: Optional[Event] = None,
        progress_callback: Optional[Callable[[int], None]] = None,
    ):
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2.")
        if max_candidates_per_step < 1:
            raise ValueError("max_candidates_per_step must be positive.")
        if max_solutions < 1:
            raise ValueError("max_solutions must be positive.")
        if max_nodes is not None and max_nodes < 1:
            raise ValueError("max_nodes must be positive.")

        self.puzzle = puzzle
        self.height = puzzle.height
        self.width = puzzle.width
        self.row_clues = puzzle.row_clues
        self.col_clues = puzzle.col_clues
        self.max_steps = max_steps
        self.max_candidates_per_step = max_candidates_per_step
        self.max_solutions = max_solutions
        self.max_nodes = max_nodes
        self.cancel_event = cancel_event or Event()
        self.progress_callback = progress_callback

        # Use the DP-based solver when the board or estimated line domains
        # would make enumeration excessively expensive.
        row_estimates = [
            self._estimate_line_pattern_count(self.width, clue)
            for clue in self.row_clues
        ]
        col_estimates = [
            self._estimate_line_pattern_count(self.height, clue)
            for clue in self.col_clues
        ]
        largest_line_domain = max(row_estimates + col_estimates, default=0)
        total_line_domains = sum(row_estimates) + sum(col_estimates)
        self._large_mode = (
            self.height * self.width >= 10000
            or largest_line_domain > LARGE_LINE_DOMAIN_LIMIT
            or total_line_domains > 10 * LARGE_LINE_DOMAIN_LIMIT
        )
        self._large_board: Optional[list[list[int]]] = None

        if self._large_mode:
            self._row_patterns = []
            self._col_patterns = []
        else:
            self._row_patterns = [
                [self._encode(pattern) for pattern in line_patterns(self.width, clue)]
                for clue in self.row_clues
            ]
            self._col_patterns = [
                [self._encode(pattern) for pattern in line_patterns(self.height, clue)]
                for clue in self.col_clues
            ]
        self._row_masks = [1 << col for col in range(self.width)]
        self._col_masks = [1 << row for row in range(self.height)]
        self.steps: list[VisualizationStep] = []
        self._steps_after_trace_limit = 0
        self.nodes = 0
        self.total_steps = 0
        self.omitted_steps = 0
        self._last_progress_time = 0.0
        self.solutions_found = 0
        self._first_solution: Optional[list[list[int]]] = None
        self._alternate_solution: Optional[list[list[int]]] = None
        self._solution_limit_reached = False
        self._node_limit_reached = False
        self.decisions = 0
        self.backtracks = 0
        self._large_line_cache: OrderedDict[
            tuple[tuple[int, ...], int, int, int],
            LargeLineResult,
        ] = OrderedDict()
        self._large_line_cache_cells = 0
        self._large_row_ones = [0] * self.height
        self._large_row_zeros = [0] * self.height
        self._large_col_ones = [0] * self.width
        self._large_col_zeros = [0] * self.width
        self._large_row_weights = [1] * self.height
        self._large_col_weights = [1] * self.width
        self._large_unknown = self.height * self.width
        self._memo_unsat_states: OrderedDict[
            tuple[tuple[Pattern, ...], tuple[Pattern, ...]],
            None,
        ] = OrderedDict()
        self._large_memo_unsat_states: OrderedDict[
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
            None,
        ] = OrderedDict()
        # Memoization stays enabled for every search mode. The table is bounded
        # separately so large puzzles cannot grow memory without limit.
        self._memo_enabled = True
        self._last_recorded_step_signature: Optional[tuple] = None

    @staticmethod
    def _estimate_line_pattern_count(length: int, clues: tuple[int, ...]) -> int:
        if clues == (0,):
            return 1
        minimum = sum(clues) + len(clues) - 1
        if minimum > length:
            return 0
        extra = length - minimum
        return comb(extra + len(clues), len(clues))

    def _encode(self, pattern: tuple[int, ...]) -> Pattern:
        value = 0
        for index, cell in enumerate(pattern):
            if cell:
                value |= 1 << index
        return value

    def _decode(self, pattern: Pattern, length: int) -> list[int]:
        return [(pattern >> index) & 1 for index in range(length)]

    def _record_step(self, step: Optional[VisualizationStep]) -> None:
        if step is None:
            return
        board_signature = tuple(
            tuple(None if value is None else value for value in row)
            for row in step.board
        )
        step_signature = (
            board_signature,
            step.explanation,
            step.focus,
            step.phase,
            step.candidate_patterns,
            step.selected_candidate,
            step.candidate_number,
        )
        if step_signature == self._last_recorded_step_signature:
            return
        self._last_recorded_step_signature = step_signature
        self.total_steps += 1
        if len(self.steps) < self.max_steps:
            self.steps.append(step)
        else:
            self.omitted_steps += 1
            self.steps.pop(self.max_steps // 2)
            self.steps.append(step)

    def create_step(
        self,
        row_domains: Domains,
        col_domains: Domains,
        explanation: str,
        focus: Focus = None,
        phase: str = "state",
        candidate_patterns: Sequence[Pattern] = (),
        selected_candidate: Optional[Pattern] = None,
        candidate_number: int = 0,
    ) -> Optional[VisualizationStep]:
        if len(self.steps) >= self.max_steps and phase != "solved":
            self._steps_after_trace_limit += 1
            if self._steps_after_trace_limit % TRACE_SAMPLE_INTERVAL:
                self.total_steps += 1
                self.omitted_steps += 1
                return None

        line_length = self.width if focus and focus[0] == "row" else self.height
        selected_text = (
            self._format_pattern(selected_candidate, line_length)
            if selected_candidate is not None
            else None
        )
        candidates = candidate_patterns[:self.max_candidates_per_step]
        formatted_candidates = [
            self._format_pattern(pattern, line_length) for pattern in candidates
        ]
        if selected_text is not None and selected_text not in formatted_candidates:
            if len(formatted_candidates) >= self.max_candidates_per_step:
                formatted_candidates[-1] = selected_text
            else:
                formatted_candidates.append(selected_text)

        return VisualizationStep(
            board=self.snapshot(row_domains, col_domains),
            explanation=explanation,
            focus=focus,
            row_domain_sizes=tuple(len(domain) for domain in row_domains),
            col_domain_sizes=tuple(len(domain) for domain in col_domains),
            phase=phase,
            candidate_patterns=tuple(formatted_candidates),
            selected_candidate=selected_text,
            candidate_number=candidate_number,
            candidate_total=len(candidate_patterns),
        )

    def _format_pattern(self, pattern: Pattern, length: int) -> str:
        return "".join(str((pattern >> index) & 1) for index in range(length))

    def _domain_support(
        self,
        domain: list[Pattern],
        length: int,
    ) -> tuple[int, int]:
        """Return bits set in any pattern and bits set in every pattern."""
        any_filled = 0
        all_filled = (1 << length) - 1
        for pattern in domain:
            any_filled |= pattern
            all_filled &= pattern
        return any_filled, all_filled

    def snapshot(self, row_domains: Domains, col_domains: Domains) -> list[list[Optional[int]]]:
        if self._large_mode and self._large_board is not None:
            return [
                [value if value >= 0 else None for value in row]
                for row in self._large_board
            ]
        board: list[list[Optional[int]]] = [
            [None] * self.width for _ in range(self.height)
        ]
        row_supports = [
            self._domain_support(domain, self.width) for domain in row_domains
        ]
        col_supports = [
            self._domain_support(domain, self.height) for domain in col_domains
        ]

        for row in range(self.height):
            row_any, row_all = row_supports[row]
            for col in range(self.width):
                col_any, col_all = col_supports[col]
                row_mask = self._row_masks[col]
                col_mask = self._col_masks[row]
                can_be_filled = bool(row_any & row_mask and col_any & col_mask)
                must_be_filled = bool(row_all & row_mask or col_all & col_mask)
                can_be_empty = bool(
                    (not row_all & row_mask)
                    and (not col_all & col_mask)
                )
                if must_be_filled:
                    board[row][col] = 1
                elif not can_be_filled and can_be_empty:
                    board[row][col] = 0
        return board

    def _filter_domain(
        self,
        domain: list[Pattern],
        required_filled: int,
        required_empty: int,
    ) -> list[Pattern]:
        return [
            pattern for pattern in domain
            if pattern & required_filled == required_filled
            and pattern & required_empty == 0
        ]

    def propagate(self, row_domains: Domains, col_domains: Domains) -> bool:
        # A changed line can only invalidate candidates in its crossing lines.
        queue = [(True, index) for index in range(self.height)]
        queue.extend((False, index) for index in range(self.width))
        queued = set(queue)
        cursor = 0
        row_supports = [
            self._domain_support(domain, self.width)
            for domain in row_domains
        ]
        col_supports = [
            self._domain_support(domain, self.height)
            for domain in col_domains
        ]

        while cursor < len(queue):
            if self.cancel_event.is_set():
                return False

            is_row, index = queue[cursor]
            cursor += 1
            queued.discard((is_row, index))
            own_domains = row_domains if is_row else col_domains
            crossing_domains = col_domains if is_row else row_domains
            own = own_domains[index]
            own_length = self.width if is_row else self.height
            crossing_count = self.width if is_row else self.height
            crossing_pattern_length = self.height if is_row else self.width
            own_supports = row_supports if is_row else col_supports
            crossing_supports = col_supports if is_row else row_supports
            any_filled, all_filled = own_supports[index]
            required_filled = 0
            required_empty = 0

            for cell_index in range(crossing_count):
                crossing = crossing_domains[cell_index]
                crossing_any, crossing_all = crossing_supports[cell_index]
                own_mask = self._row_masks[cell_index] if is_row else self._col_masks[cell_index]
                crossing_mask = self._col_masks[index] if is_row else self._row_masks[index]

                own_can_fill = bool(any_filled & own_mask)
                own_must_fill = bool(all_filled & own_mask)
                crossing_can_fill = bool(crossing_any & crossing_mask)
                crossing_must_fill = bool(crossing_all & crossing_mask)

                if own_must_fill and not crossing_can_fill:
                    return False
                if crossing_must_fill and not own_can_fill:
                    return False

                if crossing_must_fill:
                    required_filled |= own_mask
                elif not crossing_can_fill:
                    required_empty |= own_mask

            filtered = self._filter_domain(own, required_filled, required_empty)
            if not filtered:
                return False
            if len(filtered) != len(own):
                own_domains[index] = filtered
                own_supports[index] = self._domain_support(filtered, own_length)
                crossings = (
                    ((False, col) for col in range(self.width))
                    if is_row
                    else ((True, row) for row in range(self.height))
                )
                for crossing in crossings:
                    if crossing not in queued:
                        queue.append(crossing)
                        queued.add(crossing)

        return True

    def _select_branch(self, row_domains: Domains, col_domains: Domains):
        choices = []
        row_supports = [
            self._domain_support(domain, self.width)
            for domain in row_domains
        ]
        col_supports = [
            self._domain_support(domain, self.height)
            for domain in col_domains
        ]
        for index, domain in enumerate(row_domains):
            if len(domain) > 1:
                degree = sum(
                    len(col_domains[col]) > 1
                    and bool(col_supports[col][0] & self._col_masks[index])
                    and not bool(col_supports[col][1] & self._col_masks[index])
                    for col in range(self.width)
                )
                uncertain = sum(
                    len(col_domains[col]) > 1
                    for col in range(self.width)
                )
                choices.append((len(domain), -degree, uncertain, "row", index))
        for index, domain in enumerate(col_domains):
            if len(domain) > 1:
                degree = sum(
                    len(row_domains[row]) > 1
                    and bool(row_supports[row][0] & self._row_masks[index])
                    and not bool(row_supports[row][1] & self._row_masks[index])
                    for row in range(self.height)
                )
                uncertain = sum(
                    len(row_domains[row]) > 1
                    for row in range(self.height)
                )
                choices.append((len(domain), -degree, uncertain, "col", index))
        return min(choices) if choices else None

    def _order_candidates(
        self,
        kind: str,
        index: int,
        domain: list[Pattern],
        row_domains: Domains,
        col_domains: Domains,
    ) -> list[Pattern]:
        crossing_domains = col_domains if kind == "row" else row_domains
        pattern_length = self.width if kind == "row" else self.height
        matching_counts = []
        for crossing in crossing_domains:
            ones = sum((candidate >> index) & 1 for candidate in crossing)
            matching_counts.append((len(crossing) - ones, ones))

        scored = []
        for pattern in domain:
            support = sum(
                matching_counts[position][(pattern >> position) & 1]
                for position in range(pattern_length)
            )
            scored.append((support, pattern))
        return [pattern for _, pattern in sorted(scored, key=lambda item: (-item[0], item[1]))]

    def _large_line_result(
        self,
        clues: tuple[int, ...],
        length: int,
        cells: Sequence[int],
    ) -> LargeLineResult:
        """Return (must_fill, can_fill, pattern_count, witness) for one line."""
        ones = 0
        zeros = 0
        for index, value in enumerate(cells):
            if value == 1:
                ones |= 1 << index
            elif value == 0:
                zeros |= 1 << index

        return self._large_line_result_masks(clues, length, ones, zeros)[:6]

    def _large_line_result_masks(
        self,
        clues: tuple[int, ...],
        length: int,
        ones: int,
        zeros: int,
    ) -> LargeLineResult:
        cache_key = (clues, length, ones, zeros)
        cached = self._large_line_cache.get(cache_key)
        if cached is not None:
            self._large_line_cache.move_to_end(cache_key)
            return cached

        if clues == (0,):
            result = (
                (0, 0, 0, 0, -1, 0.0, (0,) * length)
                if ones
                else (0, 0, 1, 0, -1, 0.0, (0,) * length)
            )
            self._cache_large_line_result(cache_key, result)
            return result

        full_mask = (1 << length) - 1
        if ones | zeros == full_mask:
            actual_clues = []
            remaining = ones
            while remaining:
                start = (remaining & -remaining).bit_length() - 1
                shifted = remaining >> start
                run = (shifted ^ (shifted + 1)).bit_count() - 1
                actual_clues.append(run)
                remaining &= ~(((1 << run) - 1) << start)
            if not actual_clues:
                actual_clues.append(0)
            if tuple(actual_clues) == clues:
                result = (
                    ones,
                    ones,
                    1,
                    ones,
                    -1,
                    0.0,
                    tuple((ones >> position) & 1 for position in range(length)),
                )
            else:
                result = (0, 0, 0, 0, -1, 0.0, (0,) * length)
            self._cache_large_line_result(cache_key, result)
            return result

        minimum_length = sum(clues) + len(clues) - 1
        if minimum_length > length:
            result = (0, 0, 0, 0, -1, 0.0, (0,) * length)
            self._cache_large_line_result(cache_key, result)
            return result
        if minimum_length == length:
            pattern = 0
            position = 0
            for run in clues:
                pattern |= ((1 << run) - 1) << position
                position += run + 1
            if pattern & ones == ones and pattern & zeros == 0:
                result = (
                    pattern,
                    pattern,
                    1,
                    pattern,
                    -1,
                    0.0,
                    tuple((pattern >> cell) & 1 for cell in range(length)),
                )
            else:
                result = (0, 0, 0, 0, -1, 0.0, (0,) * length)
            self._cache_large_line_result(cache_key, result)
            return result

        run_count = len(clues)
        last_one_before = [-1] * (length + 1)
        first_one_at_or_after = [length] * (length + 1)
        last_one = -1
        for position in range(length):
            last_one_before[position] = last_one
            if ones & (1 << position):
                last_one = position
        last_one_before[length] = last_one
        first_one = length
        for position in range(length - 1, -1, -1):
            if ones & (1 << position):
                first_one = position
            first_one_at_or_after[position] = first_one

        zero_prefix = [0] * (length + 1)
        for position in range(length):
            zero_prefix[position + 1] = (
                zero_prefix[position] + bool(zeros & (1 << position))
            )

        possible_starts = [
            [
                start
                for start in range(length - run + 1)
                if zero_prefix[start + run] == zero_prefix[start]
            ]
            for run in clues
        ]

        def prefix_sums(values: list[int]) -> list[int]:
            prefix = [0] * (len(values) + 1)
            for index, value in enumerate(values):
                prefix[index + 1] = prefix[index] + value
            return prefix

        forward = [[0] * (length + 1) for _ in clues]
        for start in possible_starts[0]:
            if last_one_before[start] == -1:
                forward[0][start] = 1

        for run_index in range(1, run_count):
            previous_run = clues[run_index - 1]
            previous_prefix = prefix_sums(forward[run_index - 1])
            for start in possible_starts[run_index]:
                latest_one = last_one_before[start]
                lower = max(0, latest_one - previous_run + 1)
                upper = start - previous_run - 1
                if lower <= upper:
                    forward[run_index][start] = (
                        previous_prefix[upper + 1] - previous_prefix[lower]
                    )

        backward = [[0] * (length + 1) for _ in clues]
        last_run = clues[-1]
        for start in possible_starts[-1]:
            end = start + last_run
            if first_one_at_or_after[end] == length:
                backward[-1][start] = 1

        for run_index in range(run_count - 2, -1, -1):
            run = clues[run_index]
            next_run = clues[run_index + 1]
            next_suffix = [0] * (length + 2)
            for position in range(length, -1, -1):
                next_suffix[position] = (
                    next_suffix[position + 1] + backward[run_index + 1][position]
                )
            for start in possible_starts[run_index]:
                end = start + run
                lower = end + 1
                upper = min(
                    length - next_run,
                    first_one_at_or_after[end],
                )
                if lower <= upper:
                    backward[run_index][start] = (
                        next_suffix[lower] - next_suffix[upper + 1]
                    )

        total_count = sum(forward[-1][start] for start in possible_starts[-1]
                          if first_one_at_or_after[start + clues[-1]] == length)
        if not total_count:
            result = (0, 0, 0, 0, -1, 0.0, (0,) * length)
            self._cache_large_line_result(cache_key, result)
            return result

        filled_delta = [0] * (length + 1)
        for run_index, run in enumerate(clues):
            for start in possible_starts[run_index]:
                prefix_count = forward[run_index][start]
                suffix_count = backward[run_index][start]
                if prefix_count and suffix_count:
                    paths = prefix_count * suffix_count
                    filled_delta[start] += paths
                    filled_delta[start + run] -= paths

        must_fill = 0
        can_fill = 0
        branch_position = -1
        branch_balance = 0.0
        active_paths = 0
        filled_counts = []
        for position in range(length):
            active_paths += filled_delta[position]
            filled_counts.append(active_paths)
            if active_paths:
                can_fill |= 1 << position
                if active_paths == total_count:
                    must_fill |= 1 << position
                else:
                    balance = min(active_paths, total_count - active_paths) / total_count
                    if balance > branch_balance:
                        branch_position = position
                        branch_balance = balance

        witness = 0
        start = next(
            start for start in possible_starts[0]
            if forward[0][start] and backward[0][start]
        )
        witness |= ((1 << clues[0]) - 1) << start
        for run_index in range(run_count - 1):
            end = start + clues[run_index]
            next_run = clues[run_index + 1]
            upper = min(length - next_run, first_one_at_or_after[end])
            start = next(candidate for candidate in range(end + 1, upper + 1)
                         if backward[run_index + 1][candidate])
            witness |= ((1 << next_run) - 1) << start

        result = (
            must_fill,
            can_fill,
            total_count,
            witness,
            branch_position,
            branch_balance,
            tuple(filled_counts),
        )
        self._cache_large_line_result(cache_key, result)
        return result

    def _cache_large_line_result(
        self,
        key: tuple[tuple[int, ...], int, int, int],
        result: LargeLineResult,
    ) -> None:
        previous = self._large_line_cache.pop(key, None)
        if previous is not None:
            self._large_line_cache_cells -= len(previous[6])
        self._large_line_cache[key] = result
        self._large_line_cache.move_to_end(key)
        self._large_line_cache_cells += len(result[6])
        while (
            len(self._large_line_cache) > LARGE_LINE_CACHE_LIMIT
            or self._large_line_cache_cells > LARGE_LINE_CACHE_CELL_LIMIT
        ):
            _, oldest = self._large_line_cache.popitem(last=False)
            self._large_line_cache_cells -= len(oldest[6])

    def _memo_add(
        self,
        key: tuple[tuple[Pattern, ...], tuple[Pattern, ...]],
    ) -> None:
        if not self._memo_enabled:
            return
        if key in self._memo_unsat_states:
            self._memo_unsat_states.move_to_end(key)
        else:
            self._memo_unsat_states[key] = None
        if len(self._memo_unsat_states) > MEMO_STATE_LIMIT:
            self._memo_unsat_states.popitem(last=False)

    def _large_memo_add(
        self,
        key: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    ) -> None:
        if not self._memo_enabled:
            return
        if key in self._large_memo_unsat_states:
            self._large_memo_unsat_states.move_to_end(key)
        else:
            self._large_memo_unsat_states[key] = None
        if len(self._large_memo_unsat_states) > MEMO_STATE_LIMIT:
            self._large_memo_unsat_states.popitem(last=False)

    def _set_large_cell(
        self,
        board: list[list[int]],
        row: int,
        column: int,
        value: int,
    ) -> None:
        board[row][column] = value
        mask = 1 << column
        row_ones = self._large_row_ones
        row_zeros = self._large_row_zeros
        col_mask = 1 << row
        col_ones = self._large_col_ones
        col_zeros = self._large_col_zeros
        if value:
            row_ones[row] |= mask
            col_ones[column] |= col_mask
        else:
            row_zeros[row] |= mask
            col_zeros[column] |= col_mask
        self._large_unknown -= 1

    def _unset_large_cell(
        self,
        board: list[list[int]],
        row: int,
        column: int,
    ) -> None:
        value = board[row][column]
        if value == -1:
            return
        row_mask = 1 << column
        col_mask = 1 << row
        if value:
            self._large_row_ones[row] &= ~row_mask
            self._large_col_ones[column] &= ~col_mask
        else:
            self._large_row_zeros[row] &= ~row_mask
            self._large_col_zeros[column] &= ~col_mask
        board[row][column] = -1
        self._large_unknown += 1

    def _notify_progress(self) -> None:
        now = monotonic()
        if self.progress_callback is not None and now - self._last_progress_time >= 0.5:
            self._last_progress_time = now
            self.progress_callback(self.nodes)

    def _propagate_large(
        self,
        board: list[list[int]],
        trail: Optional[list[tuple[int, int]]] = None,
        changed_cell: Optional[tuple[int, int]] = None,
        touched_lines: Optional[set[tuple[bool, int]]] = None,
        conflict_lines: Optional[set[tuple[bool, int]]] = None,
    ) -> bool:
        if changed_cell is None:
            queue = [(True, row) for row in range(self.height)]
            queue.extend((False, column) for column in range(self.width))
        else:
            row, column = changed_cell
            queue = [(True, row), (False, column)]
        queued = set(queue)
        cursor = 0

        while cursor < len(queue):
            if self.cancel_event.is_set():
                return False

            is_row, index = queue[cursor]
            cursor += 1
            queued.discard((is_row, index))
            if touched_lines is not None:
                touched_lines.add((is_row, index))
            if is_row:
                clues = self.row_clues[index]
                line_length = self.width
                ones = self._large_row_ones[index]
                zeros = self._large_row_zeros[index]
            else:
                clues = self.col_clues[index]
                line_length = self.height
                ones = self._large_col_ones[index]
                zeros = self._large_col_zeros[index]

            must_fill, can_fill, count, _, _, _, _ = self._large_line_result_masks(
                clues,
                line_length,
                ones,
                zeros,
            )
            if count == 0:
                if conflict_lines is not None:
                    conflict_lines.add((is_row, index))
                return False

            cell_count = self.width if is_row else self.height
            for cell_index in range(cell_count):
                row, column = (index, cell_index) if is_row else (cell_index, index)
                if board[row][column] != -1:
                    continue
                mask = 1 << cell_index
                value = 1 if must_fill & mask else 0 if not can_fill & mask else -1
                if value == -1:
                    continue

                self._set_large_cell(board, row, column, value)
                if trail is not None:
                    trail.append((row, column))
                crossing = (not is_row, cell_index)
                if crossing not in queued:
                    queue.append(crossing)
                    queued.add(crossing)

        return True

    def _select_large_branch(
        self,
        board: list[list[int]],
        touched_lines: Optional[set[tuple[bool, int]]] = None,
    ) -> tuple[Optional[str], int, int, int, int, int]:
        all_lines = (
            [(True, index) for index in range(self.height)]
            + [(False, index) for index in range(self.width)]
        )
        if touched_lines is None:
            lines = all_lines
        else:
            touched = sorted(touched_lines, key=lambda line: (not line[0], line[1]))
            touched_set = set(touched)
            lines = touched + [line for line in all_lines if line not in touched_set]

        row_results: list[LargeLineResult] = [
            (0, 0, 0, 0, -1, 0.0, ()) for _ in range(self.height)
        ]
        col_results: list[LargeLineResult] = [
            (0, 0, 0, 0, -1, 0.0, ()) for _ in range(self.width)
        ]
        for is_row, index in lines:
            if is_row:
                clues = self.row_clues[index]
                line_length = self.width
                ones = self._large_row_ones[index]
                zeros = self._large_row_zeros[index]
            else:
                clues = self.col_clues[index]
                line_length = self.height
                ones = self._large_col_ones[index]
                zeros = self._large_col_zeros[index]
            result = self._large_line_result_masks(
                clues,
                line_length,
                ones,
                zeros,
            )
            if is_row:
                row_results[index] = result
            else:
                col_results[index] = result

        best_branch: tuple[Optional[str], int, int, int, int, int] = (
            None,
            -1,
            0,
            0,
            0,
            -1,
        )
        best_score = (-1, -1.0, float("-inf"), float("-inf"))
        for row in range(self.height):
            row_result = row_results[row]
            row_must, row_can, row_count, row_witness = row_result[:4]
            if row_count <= 1:
                continue
            row_filled_counts = row_result[6]

            for column in range(self.width):
                if board[row][column] != -1:
                    continue
                col_result = col_results[column]
                col_count = col_result[2]
                if col_count <= 1:
                    continue

                row_filled = row_filled_counts[column]
                col_filled = col_result[6][row]
                filled_support = row_filled * col_filled
                empty_support = (
                    (row_count - row_filled) * (col_count - col_filled)
                )
                support_total = filled_support + empty_support
                if not filled_support or not empty_support:
                    continue

                balance = min(filled_support, empty_support) / support_total
                expected_remaining = (
                    filled_support * log2(filled_support)
                    + empty_support * log2(empty_support)
                ) / support_total
                weighted_degree = (
                    self._large_row_weights[row]
                    + self._large_col_weights[column]
                )
                score = (
                    weighted_degree,
                    balance,
                    -expected_remaining,
                    -row_count * col_count,
                )
                if score > best_score:
                    best_score = score
                    best_branch = (
                        "row",
                        row,
                        row_must,
                        row_can,
                        row_witness,
                        column,
                    )

        return best_branch

    def _order_large_branch_values(
        self,
        board: list[list[int]],
        row: int,
        column: int,
        preferred_value: int,
    ) -> tuple[int, int]:
        row_result = self._large_line_result_masks(
            self.row_clues[row],
            self.width,
            self._large_row_ones[row],
            self._large_row_zeros[row],
        )
        col_result = self._large_line_result_masks(
            self.col_clues[column],
            self.height,
            self._large_col_ones[column],
            self._large_col_zeros[column],
        )
        row_filled = row_result[6][column]
        col_filled = col_result[6][row]
        support_counts = {
            1: row_filled * col_filled,
            0: (row_result[2] - row_filled) * (col_result[2] - col_filled),
        }
        scores: dict[int, tuple[int, int, float, int, int]] = {}
        for value in (0, 1):
            if self.cancel_event.is_set():
                return preferred_value, 1 - preferred_value

            previous_unknown = self._large_unknown
            self._set_large_cell(board, row, column, value)
            trail: list[tuple[int, int]] = []
            touched_lines: set[tuple[bool, int]] = set()
            try:
                consistent = self._propagate_large(
                    board,
                    trail,
                    (row, column),
                    touched_lines,
                )
                if not consistent:
                    scores[value] = (0, 0, float("-inf"), 0, int(value == 0))
                    continue

                forced_cells = previous_unknown - self._large_unknown - 1
                support_score = 0.0
                for is_row, index in touched_lines:
                    if is_row:
                        clues = self.row_clues[index]
                        length = self.width
                        ones = self._large_row_ones[index]
                        zeros = self._large_row_zeros[index]
                    else:
                        clues = self.col_clues[index]
                        length = self.height
                        ones = self._large_col_ones[index]
                        zeros = self._large_col_zeros[index]
                    count = self._large_line_result_masks(
                        clues,
                        length,
                        ones,
                        zeros,
                    )[2]
                    if count:
                        support_score += log2(count)
                scores[value] = (
                    1,
                    support_counts[value],
                    support_score,
                    forced_cells,
                    int(value == 0),
                )
            finally:
                for trail_row, trail_column in reversed(trail):
                    self._unset_large_cell(board, trail_row, trail_column)
                self._unset_large_cell(board, row, column)

        if len(scores) != 2:
            return preferred_value, 1 - preferred_value
        ordered_values = sorted((0, 1), key=lambda value: scores[value], reverse=True)
        return ordered_values[0], ordered_values[1]

    def _search_large(
        self,
        board: list[list[int]],
        changed_cell: Optional[tuple[int, int]] = None,
    ) -> Optional[list[list[int]]]:
        self._large_board = board
        frames: list[_LargeSearchFrame] = []
        entering_node = True
        node_changed_cell = changed_cell

        while True:
            if entering_node:
                if self.cancel_event.is_set():
                    break
                if self.max_nodes is not None and self.nodes >= self.max_nodes:
                    self._node_limit_reached = True
                    break
                if self.solutions_found >= self.max_solutions:
                    self._solution_limit_reached = True
                    break

                state_key = None
                if self._memo_enabled:
                    state_key = (
                        tuple(self._large_row_ones),
                        tuple(self._large_row_zeros),
                        tuple(self._large_col_ones),
                        tuple(self._large_col_zeros),
                    )
                    if state_key in self._large_memo_unsat_states:
                        entering_node = False
                        continue

                self.nodes += 1
                self._notify_progress()
                trail: list[tuple[int, int]] = []
                touched_lines: set[tuple[bool, int]] = set()
                conflict_lines: set[tuple[bool, int]] = set()
                if not self._propagate_large(
                    board,
                    trail,
                    node_changed_cell,
                    touched_lines,
                    conflict_lines,
                ):
                    for is_row, index in conflict_lines:
                        weights = (
                            self._large_row_weights
                            if is_row
                            else self._large_col_weights
                        )
                        weights[index] += 1
                    if state_key is not None:
                        self._large_memo_add(state_key)
                    if not self.cancel_event.is_set():
                        self._record_step(self.create_step(
                            [],
                            [],
                            "Виявлено суперечність.",
                            phase="contradiction",
                        ))
                    for row, column in reversed(trail):
                        self._unset_large_cell(board, row, column)
                    entering_node = False
                elif self._large_unknown == 0:
                    solution = [[value for value in row] for row in board]
                    if self.puzzle.validate_solution(solution):
                        self.solutions_found += 1
                        if self._first_solution is None:
                            self._first_solution = solution
                        elif self._alternate_solution is None:
                            self._alternate_solution = solution
                        self._record_step(self.create_step(
                            [],
                            [],
                            "Поширення обмежень повністю визначило кожну клітинку.",
                            phase="state",
                        ))
                    for row, column in reversed(trail):
                        self._unset_large_cell(board, row, column)
                    entering_node = False
                else:
                    kind, index, _, _, witness, cell_index = self._select_large_branch(
                        board,
                        touched_lines,
                    )
                    if kind is None:
                        for row, column in reversed(trail):
                            self._unset_large_cell(board, row, column)
                        entering_node = False
                    else:
                        if kind == "row":
                            row, column = index, cell_index
                        else:
                            row, column = cell_index, index
                        witness_mask = 1 << (column if kind == "row" else row)
                        first_value = 1 if witness & witness_mask else 0
                        branch_values = self._order_large_branch_values(
                            board,
                            row,
                            column,
                            first_value,
                        )
                        frames.append(_LargeSearchFrame(
                            trail=trail,
                            row=row,
                            column=column,
                            values=branch_values,
                        ))
                        entering_node = False

            if not frames:
                break

            frame = frames[-1]
            if frame.candidate_active:
                self._unset_large_cell(board, frame.row, frame.column)
                if self.solutions_found == frame.solutions_before:
                    self.backtracks += 1
                frame.candidate_active = False
                if self.solutions_found >= self.max_solutions:
                    self._solution_limit_reached = True
                    break

            if self.cancel_event.is_set():
                break
            if frame.next_candidate >= len(frame.values):
                frames.pop()
                for row, column in reversed(frame.trail):
                    self._unset_large_cell(board, row, column)
                continue

            value = frame.values[frame.next_candidate]
            frame.next_candidate += 1
            self._set_large_cell(board, frame.row, frame.column, value)
            self.decisions += 1
            self._record_step(self.create_step(
                [],
                [],
                f"Перевіряємо клітинку рядка {frame.row + 1}, "
                f"стовпця {frame.column + 1}: "
                f"{'заповнити' if value else 'залишити порожньою'}.",
                focus=("row", frame.row),
                phase="decision",
            ))
            frame.solutions_before = self.solutions_found
            frame.candidate_active = True
            node_changed_cell = (frame.row, frame.column)
            entering_node = True

        while frames:
            frame = frames.pop()
            if frame.candidate_active:
                self._unset_large_cell(board, frame.row, frame.column)
                if self.solutions_found == frame.solutions_before:
                    self.backtracks += 1
            for row, column in reversed(frame.trail):
                self._unset_large_cell(board, row, column)
        return self._first_solution

    def search(self, row_domains: Domains, col_domains: Domains) -> Optional[list[list[int]]]:
        if self.cancel_event.is_set():
            return self._first_solution
        if self.max_nodes is not None and self.nodes >= self.max_nodes:
            self._node_limit_reached = True
            return self._first_solution
        if self.solutions_found >= self.max_solutions:
            self._solution_limit_reached = True
            return self._first_solution
        state_key = None
        if self._memo_enabled:
            state_key = (
                tuple(tuple(domain) for domain in row_domains),
                tuple(tuple(domain) for domain in col_domains),
            )
        if state_key is not None and state_key in self._memo_unsat_states:
            return self._first_solution
        self.nodes += 1
        self._notify_progress()

        if not self.propagate(row_domains, col_domains):
            if state_key is not None:
                self._memo_add(state_key)
            if not self.cancel_event.is_set():
                self._record_step(self.create_step(
                    row_domains,
                    col_domains,
                    "Виявлено суперечність: поточні варіанти не задовольняють усі обмеження. "
                    "ШІ повертається до попереднього вибору.",
                    phase="contradiction",
                ))
            return None

        if all(len(domain) == 1 for domain in row_domains):
            solution = [
                self._decode(domain[0], self.width) for domain in row_domains
            ]
            if self.puzzle.validate_solution(solution):
                self.solutions_found += 1
                if self._first_solution is None:
                    self._first_solution = solution
                elif self._alternate_solution is None:
                    self._alternate_solution = solution
                self._record_step(self.create_step(
                    row_domains,
                    col_domains,
                    "Поширення обмежень: кожен рядок і стовпець має один допустимий варіант.",
                    focus=("row", 0),
                    phase="state",
                    candidate_patterns=(row_domains[0][0],),
                ))
                return solution
            if state_key is not None:
                self._memo_add(state_key)
            return None

        branch = self._select_branch(row_domains, col_domains)
        if branch is None:
            if state_key is not None:
                self._memo_add(state_key)
            return None

        _, _, _, kind, index = branch
        domain = row_domains[index] if kind == "row" else col_domains[index]
        label = "рядок" if kind == "row" else "стовпець"
        focus = (kind, index)
        ordered_domain = self._order_candidates(
            kind, index, domain, row_domains, col_domains
        )
        self._record_step(self.create_step(
            row_domains,
            col_domains,
            "Поширення обмежень завершилося. MRV обрав лінію з найменшим доменом.",
            focus=focus,
            phase="state",
            candidate_patterns=ordered_domain,
        ))

        solutions_before_branch = self.solutions_found
        for candidate_number, pattern in enumerate(ordered_domain, start=1):
            if self.cancel_event.is_set():
                return self._first_solution
            new_rows = [domain[:] for domain in row_domains]
            new_cols = [domain[:] for domain in col_domains]

            if kind == "row":
                new_rows[index] = [pattern]
            else:
                new_cols[index] = [pattern]

            explanation = (
                f"Евристика MRV: обрано {label} {index + 1}. "
                f"Перевіряємо варіант {candidate_number} із {len(domain)} (Backtracking)."
            )
            self.decisions += 1
            self._record_step(self.create_step(
                new_rows,
                new_cols,
                explanation,
                focus=focus,
                phase="decision",
                candidate_patterns=ordered_domain,
                selected_candidate=pattern,
                candidate_number=candidate_number,
            ))

            solutions_before = self.solutions_found
            self.search(new_rows, new_cols)
            if self.solutions_found == solutions_before:
                self.backtracks += 1
            if self.solutions_found >= self.max_solutions:
                self._solution_limit_reached = True
                return self._first_solution

        if (
            self.solutions_found == solutions_before_branch
            and not self.cancel_event.is_set()
            and not self._node_limit_reached
            and not self._solution_limit_reached
        ):
            if state_key is not None:
                self._memo_add(state_key)
        return self._first_solution

    def solve(self) -> SolverResult:
        if self._large_mode:
            board = [[-1] * self.width for _ in range(self.height)]
            solution = self._search_large(board)
            cancelled = self.cancel_event.is_set()
            search_exhausted = (
                not cancelled
                and not self._node_limit_reached
                and not self._solution_limit_reached
            )
            unique = (
                False if self.solutions_found > 1
                else True if self.solutions_found == 1 and search_exhausted
                else None
            )
            if cancelled:
                message = "Пошук скасовано."
            elif self._node_limit_reached:
                message = "Досягнуто ліміту вузлів пошуку; повний результат не встановлено."
            elif self.solutions_found > 1:
                message = "Знайдено кілька розв'язків."
            elif solution:
                message = (
                    "Знайдено єдиний розв'язок."
                    if unique
                    else "Розв'язок знайдено; унікальність не перевірено."
                )
            else:
                message = "Розв'язок не знайдено."

            if solution is not None:
                self._record_step(VisualizationStep(
                    board=[[value for value in row] for row in solution],
                    explanation="Усі обмеження виконані. ШІ знайшов розв'язок!",
                    phase="solved",
                ))

            return SolverResult(
                solution=solution,
                steps=self.steps,
                nodes=self.nodes,
                message=message,
                alternate_solution=self._alternate_solution,
                total_steps=self.total_steps,
                omitted_steps=self.omitted_steps,
                cancelled=cancelled,
                solutions_found=self.solutions_found,
                unique=unique,
                search_exhausted=search_exhausted,
                node_limit_reached=self._node_limit_reached,
                decisions=self.decisions,
                backtracks=self.backtracks,
            )

        if any(not domain for domain in self._row_patterns + self._col_patterns):
            return SolverResult(
                None,
                [],
                0,
                "Підказки неможливі: для деякого рядка або стовпця немає варіантів.",
                search_exhausted=True,
            )

        solution = self.search(
            [domain[:] for domain in self._row_patterns],
            [domain[:] for domain in self._col_patterns],
        )
        cancelled = self.cancel_event.is_set()
        search_exhausted = (
            not cancelled
            and not self._node_limit_reached
            and not self._solution_limit_reached
        )
        unique = (
            False if self.solutions_found > 1
            else True if self.solutions_found == 1 and search_exhausted
            else None
        )
        if cancelled:
            message = "Пошук скасовано."
        elif self._node_limit_reached:
            message = "Досягнуто ліміту вузлів пошуку; повний результат не встановлено."
        elif self.solutions_found > 1:
            message = "Знайдено кілька розв'язків."
        elif solution:
            message = (
                "Знайдено єдиний розв'язок."
                if unique
                else "Розв'язок знайдено; унікальність не перевірено."
            )
        else:
            message = "Розв'язок не знайдено."

        if solution is not None:
            explanation = (
                "Усі обмеження виконані. Знайдено кілька розв'язків."
                if self.solutions_found > 1
                else "Усі обмеження виконані. ШІ знайшов розв'язок!"
            )
            self._record_step(VisualizationStep(
                board=[[value for value in row] for row in solution],
                explanation=explanation,
                phase="solved",
            ))

        return SolverResult(
            solution=solution,
            steps=self.steps,
            nodes=self.nodes,
            message=message,
            alternate_solution=self._alternate_solution,
            total_steps=self.total_steps,
            omitted_steps=self.omitted_steps,
            cancelled=cancelled,
            solutions_found=self.solutions_found,
            unique=unique,
            search_exhausted=search_exhausted,
            node_limit_reached=self._node_limit_reached,
            decisions=self.decisions,
            backtracks=self.backtracks,
        )
