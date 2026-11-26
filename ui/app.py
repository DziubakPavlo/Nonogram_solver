from __future__ import annotations

import tkinter as tk
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Callable

from PIL import Image, ImageDraw, ImageTk

from core.generator import GeneratedPuzzle, generate_unique_puzzle
from core.image_puzzle import load_1bit_image_grid
from core.puzzle_library import (
    PuzzleLibraryEntry,
    delete_saved_puzzle,
    list_puzzles,
    save_puzzle,
)
from core.solver import NonogramSolver, SolverResult, VisualizationStep
from core.models import DEMO, MAX_PUZZLE_SIZE, MIN_PUZZLE_SIZE, Puzzle

CELL = 38
DEFAULT_LARGE_SEARCH_NODE_LIMIT = 2_500_000
COLORS = {
    "background": "#0b1220",
    "panel": "#111c2f",
    "panel_light": "#172338",
    "border": "#26364d",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "accent": "#38bdf8",
    "success": "#34d399",
    "warning": "#fbbf24",
    "error": "#fb7185",
}


def resize_grid(grid: list[list[int]], height: int, width: int) -> list[list[int]]:
    return [
        [
            grid[row][column] if row < len(grid) and column < len(grid[0]) else 0
            for column in range(width)
        ]
        for row in range(height)
    ]


class NonogramApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Nonogram AI Solver")
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        window_width = max(640, min(1280, screen_width - 40))
        window_height = max(480, min(820, screen_height - 80))
        self.root.geometry(f"{window_width}x{window_height}")
        self.root.minsize(min(760, window_width), min(560, window_height))
        self.root.configure(bg=COLORS["background"])

        self.puzzle = Puzzle.from_grid(DEMO)
        self.solution_grid = [[int(cell) for cell in row] for row in DEMO]
        self.height = self.puzzle.height
        self.width = self.puzzle.width
        self.row_clues = self.puzzle.row_clues
        self.col_clues = self.puzzle.col_clues
        self.editing = False
        self.drawing_grid = [row[:] for row in self.solution_grid]
        self.zoom_scale = 1.0
        self.fit_mode = True
        self.update_board_geometry()

        self.visible_grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        self.steps: list[VisualizationStep] = []
        self.step_index = -1
        self.playing = False
        self.solved = False
        self.after_id = None
        self.resize_after_id = None
        self.solve_thread: Thread | None = None
        self.solve_cancel_event: Event | None = None
        self.background_task: str | None = None
        self.pending_image_import: tuple[Puzzle, list[list[int]]] | None = None
        self.recheck_image_uniqueness_on_apply = False
        self.solve_result_queue: Queue = Queue(maxsize=1)
        self.solve_progress_queue: Queue = Queue(maxsize=1)
        self.solve_poll_after_id = None
        self._last_layout_signature: tuple[int, int, int, int, int, int, float, bool] | None = None
        self._progress_last_time = 0.0
        self._progress_last_nodes = 0
        self._progress_rate = 0.0
        self.omitted_steps = 0
        self.total_trace_steps = 0

        self.build_ui()
        self.draw_board()
        self.root.bind("<Configure>", self.on_root_configure)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=8)
        style.configure(
            "TNotebook",
            background=COLORS["panel"],
            borderwidth=0,
        )
        style.configure(
            "TNotebook.Tab",
            background=COLORS["panel_light"],
            foreground=COLORS["muted"],
            padding=(10, 8),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["panel"])],
            foreground=[("selected", COLORS["accent"])],
        )
        style.configure(
            "Treeview",
            background=COLORS["panel"],
            fieldbackground=COLORS["panel"],
            foreground=COLORS["text"],
            rowheight=25,
            borderwidth=0,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=COLORS["panel_light"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.configure(
            "Sidebar.Vertical.TScrollbar",
            background=COLORS["panel_light"],
            troughcolor=COLORS["background"],
            arrowcolor=COLORS["muted"],
            bordercolor=COLORS["panel"],
            width=14,
        )
        style.map(
            "Treeview",
            background=[("selected", "#164e63")],
            foreground=[("selected", "#f0f9ff")],
        )

        header = tk.Frame(self.root, bg=COLORS["background"])
        header.pack(fill="x", padx=20, pady=(16, 10))
        tk.Label(
            header,
            text="NONOGRAM  /  AI STUDIO",
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Constraint propagation  ·  Backtracking  ·  MRV",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        workspace = tk.Frame(self.root, bg=COLORS["background"])
        workspace.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        self.sidebar = tk.Frame(
            workspace,
            bg=COLORS["panel"],
            width=190,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.sidebar.pack(side="left", fill="y", padx=(0, 10))
        self.sidebar.pack_propagate(False)
        self.sidebar_view = tk.Frame(self.sidebar, bg=COLORS["panel"])
        self.sidebar_view.pack(fill="both", expand=True)
        self.sidebar_footer = tk.Frame(self.sidebar, bg=COLORS["panel"])
        self.sidebar_footer.pack(side="bottom", fill="x")
        self.sidebar_canvas = tk.Canvas(
            self.sidebar_view,
            bg=COLORS["panel"],
            highlightthickness=0,
            yscrollincrement=24,
        )
        self.sidebar_scrollbar = ttk.Scrollbar(
            self.sidebar_view,
            orient="vertical",
            command=self.sidebar_canvas.yview,
            style="Sidebar.Vertical.TScrollbar",
        )
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_scrollbar.set)
        self.sidebar_canvas.pack(side="left", fill="both", expand=True)
        self.sidebar_scrollbar.pack(side="right", fill="y")
        self.sidebar_content = tk.Frame(self.sidebar_canvas, bg=COLORS["panel"])
        self.sidebar_window = self.sidebar_canvas.create_window(
            (0, 0),
            window=self.sidebar_content,
            anchor="nw",
        )
        self.sidebar_content.bind("<Configure>", self.update_sidebar_scrollregion)
        self.sidebar_canvas.bind("<Configure>", self.resize_sidebar_content)
        self.sidebar.bind("<Enter>", self.bind_sidebar_wheel)
        self.sidebar.bind("<Leave>", self.unbind_sidebar_wheel)
        self.sidebar_scrollbar.bind("<Enter>", self.bind_sidebar_wheel)
        self.sidebar_scrollbar.bind("<Leave>", self.unbind_sidebar_wheel)
        self.sidebar_footer.bind("<Enter>", self.bind_sidebar_wheel)
        self.sidebar_footer.bind("<Leave>", self.unbind_sidebar_wheel)

        self.board_panel = tk.Frame(
            workspace,
            bg=COLORS["background"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.board_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.inspector = tk.Frame(
            workspace,
            bg=COLORS["panel"],
            width=350,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.inspector.pack(side="right", fill="y")
        self.inspector.pack_propagate(False)

        self.build_sidebar()
        self.build_board_panel()
        self.build_inspector()
        self.apply_responsive_layout()

    def build_sidebar(self):
        parent = self.sidebar_content
        tk.Label(
            parent,
            text="SOLVER CONTROL",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=14, pady=(16, 12))

        self.solve_button = ttk.Button(parent, text="▶  Solve puzzle", command=self.solve)
        self.solve_button.pack(fill="x", padx=12, pady=4)
        self.previous_button = ttk.Button(parent, text="‹  Previous step", command=self.previous_step)
        self.previous_button.pack(fill="x", padx=12, pady=4)
        self.next_button = ttk.Button(parent, text="Next step  ›", command=self.next_step)
        self.next_button.pack(fill="x", padx=12, pady=4)
        self.play_button = ttk.Button(parent, text="▶  Auto play", command=self.toggle_play)
        self.play_button.pack(fill="x", padx=12, pady=4)
        self.reset_button = ttk.Button(parent, text="↺  Reset", command=self.reset)
        self.reset_button.pack(fill="x", padx=12, pady=4)
        self.cancel_solve_button = ttk.Button(
            parent,
            text="Cancel search",
            command=self.cancel_solve,
            state="disabled",
        )
        self.cancel_solve_button.pack(fill="x", padx=12, pady=4)

        tk.Frame(parent, bg=COLORS["border"], height=1).pack(fill="x", padx=12, pady=16)
        tk.Label(
            parent,
            text="PUZZLE TOOLS",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=14, pady=(0, 8))
        self.edit_button = ttk.Button(parent, text="✎  Edit solution", command=self.start_editing)
        self.edit_button.pack(fill="x", padx=12, pady=4)
        self.apply_button = ttk.Button(
            parent,
            text="✓  Apply drawing",
            command=self.apply_drawing,
            state="disabled",
        )
        self.apply_button.pack(fill="x", padx=12, pady=4)
        self.cancel_edit_button = ttk.Button(
            parent,
            text="Cancel editing",
            command=self.cancel_editing,
            state="disabled",
        )
        self.cancel_edit_button.pack(fill="x", padx=12, pady=4)
        self.resize_button = ttk.Button(
            parent,
            text="Resize field",
            command=self.resize_editing_field,
            state="disabled",
        )
        self.resize_button.pack(fill="x", padx=12, pady=4)
        self.generate_button = ttk.Button(parent, text="✦  Generate puzzle", command=self.generate_puzzle)
        self.generate_button.pack(fill="x", padx=12, pady=4)
        self.image_button = ttk.Button(
            parent,
            text="▧  Load 1-bit image",
            command=self.load_1bit_image,
        )
        self.image_button.pack(fill="x", padx=12, pady=4)
        self.library_button = ttk.Button(
            parent,
            text="▤  Puzzle library",
            command=self.open_puzzle_library,
        )
        self.library_button.pack(fill="x", padx=12, pady=4)
        self.save_puzzle_button = ttk.Button(
            parent,
            text="＋  Save puzzle",
            command=self.save_current_puzzle,
        )
        self.save_puzzle_button.pack(fill="x", padx=12, pady=4)

        footer = self.sidebar_footer
        tk.Frame(footer, bg=COLORS["border"], height=1).pack(fill="x", padx=12, pady=(8, 10))
        tk.Label(
            footer,
            text="RUN STATUS",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=14)
        self.status = tk.Label(
            footer,
            text="Ready",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
            wraplength=160,
            justify="left",
        )
        self.status.pack(fill="x", padx=14, pady=(5, 6))

        self.step_counter = tk.Label(
            footer,
            text="Steps: — / —",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            anchor="w",
            wraplength=160,
            justify="left",
        )
        self.step_counter.pack(fill="x", padx=14, pady=2)
        self.node_counter = tk.Label(
            footer,
            text="Search nodes: —",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.node_counter.pack(fill="x", padx=14, pady=2)
        self.progress = ttk.Progressbar(footer, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=14, pady=(6, 8))

        self.puzzle_info = tk.Label(
            footer,
            text=f"{self.width} × {self.height}  ·  CSP",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            justify="left",
        )
        self.puzzle_info.pack(anchor="w", padx=14, pady=(0, 8))

    def update_sidebar_scrollregion(self, _event=None):
        bounds = self.sidebar_canvas.bbox(self.sidebar_window)
        if bounds is not None:
            self.sidebar_canvas.configure(scrollregion=bounds)
            self.sidebar_canvas.yview_moveto(
                min(self.sidebar_canvas.yview()[0], 1.0)
            )

    def resize_sidebar_content(self, event):
        self.sidebar_canvas.itemconfigure(self.sidebar_window, width=event.width)

    def bind_sidebar_wheel(self, _event=None):
        self.root.bind_all("<MouseWheel>", self.scroll_sidebar)
        self.root.bind_all("<Button-4>", self.scroll_sidebar)
        self.root.bind_all("<Button-5>", self.scroll_sidebar)

    def unbind_sidebar_wheel(self, _event=None):
        self.root.unbind_all("<MouseWheel>")
        self.root.unbind_all("<Button-4>")
        self.root.unbind_all("<Button-5>")

    def scroll_sidebar(self, event):
        if getattr(event, "num", None) == 4:
            amount = -1
        elif getattr(event, "num", None) == 5:
            amount = 1
        else:
            delta = getattr(event, "delta", 0)
            amount = -1 if delta > 0 else 1
        self.sidebar_canvas.yview_scroll(amount, "units")
        return "break"

    def build_board_panel(self):
        board_header = tk.Frame(self.board_panel, bg=COLORS["background"])
        board_header.pack(fill="x", padx=16, pady=(14, 4))
        tk.Label(
            board_header,
            text="PUZZLE BOARD",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        zoom_controls = tk.Frame(board_header, bg=COLORS["background"])
        zoom_controls.pack(side="right")
        ttk.Button(
            zoom_controls,
            text="−",
            width=3,
            command=lambda: self.zoom_board(0.8),
        ).pack(side="left", padx=(0, 4))
        self.zoom_label = tk.Label(
            zoom_controls,
            text="100%",
            width=6,
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=("Segoe UI", 9),
        )
        self.zoom_label.pack(side="left", padx=2)
        ttk.Button(
            zoom_controls,
            text="+",
            width=3,
            command=lambda: self.zoom_board(1.25),
        ).pack(side="left", padx=(4, 4))
        ttk.Button(
            zoom_controls,
            text="Fit",
            width=5,
            command=self.fit_board,
        ).pack(side="left")

        board_view = tk.Frame(self.board_panel, bg=COLORS["panel_light"])
        board_view.pack(fill="both", expand=True, padx=10, pady=8)
        self.canvas = tk.Canvas(
            board_view,
            bg=COLORS["panel_light"],
            highlightthickness=0,
            xscrollincrement=20,
            yscrollincrement=20,
        )
        self.board_xscroll = ttk.Scrollbar(board_view, orient="horizontal", command=self.canvas.xview)
        self.board_yscroll = ttk.Scrollbar(board_view, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(
            xscrollcommand=self.board_xscroll.set,
            yscrollcommand=self.board_yscroll.set,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.board_yscroll.grid(row=0, column=1, sticky="ns")
        self.board_xscroll.grid(row=1, column=0, sticky="ew")
        board_view.grid_rowconfigure(0, weight=1)
        board_view.grid_columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self.paint_cell)
        self.canvas.bind("<B1-Motion>", self.paint_cell)
        self.canvas.bind("<Button-3>", self.erase_cell)
        self.canvas.bind("<B3-Motion>", self.erase_cell)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.bind("<MouseWheel>", self.on_board_mousewheel)
        self.canvas.bind("<Control-MouseWheel>", self.on_board_mousewheel)
        self.canvas.bind("<Button-4>", lambda event: self.on_board_mousewheel(event, 120))
        self.canvas.bind("<Button-5>", lambda event: self.on_board_mousewheel(event, -120))

        self.explanation = tk.Label(
            self.board_panel,
            text="Start the solver to inspect its reasoning.",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10),
            wraplength=570,
            justify="left",
            padx=14,
            pady=12,
            anchor="w",
        )
        self.explanation.pack(fill="x", padx=12, pady=(4, 12))

    def update_board_geometry(self, viewport_width: int = 0, viewport_height: int = 0):
        longest_row_clue = max((len(" ".join(map(str, clue))) for clue in self.row_clues), default=1)
        max_column_clues = max((len(clue) for clue in self.col_clues), default=1)
        desired_left = max(48, min(190, longest_row_clue * 9 + 24))
        desired_top = max(46, min(160, max_column_clues * 18 + 24))

        if viewport_width <= 1 and hasattr(self, "canvas"):
            viewport_width = self.canvas.winfo_width()
        if viewport_height <= 1 and hasattr(self, "canvas"):
            viewport_height = self.canvas.winfo_height()
        if viewport_width <= 1:
            viewport_width = max(240, self.root.winfo_width() - 600)
        if viewport_height <= 1:
            viewport_height = max(180, self.root.winfo_height() - 250)

        self.board_left = min(desired_left, max(44, int(viewport_width * 0.3)))
        self.board_top = min(desired_top, max(42, int(viewport_height * 0.3)))
        available_width = max(0, viewport_width - self.board_left - 20)
        available_height = max(0, viewport_height - self.board_top - 20)
        fit_cell_size = max(
            1,
            min(CELL, available_width // self.width, available_height // self.height),
        )
        self.cell_size = (
            max(1, fit_cell_size)
            if self.fit_mode
            else max(1, min(80, fit_cell_size * self.zoom_scale))
        )
        self.update_zoom_label()

    def update_zoom_label(self):
        if hasattr(self, "zoom_label"):
            self.zoom_label.configure(
                text="Fit" if self.fit_mode else f"{round(self.zoom_scale * 100)}%"
            )

    def zoom_board(self, factor: float):
        if not hasattr(self, "canvas"):
            return

        viewport_width = self.canvas.winfo_width()
        viewport_height = self.canvas.winfo_height()
        anchor_x = self.canvas.canvasx(viewport_width // 2)
        anchor_y = self.canvas.canvasy(viewport_height // 2)
        old_cell = self.cell_size
        old_left = self.board_left
        old_top = self.board_top

        self.fit_mode = False
        self.zoom_scale = max(0.5, min(4.0, self.zoom_scale * factor))
        self.update_board_geometry(viewport_width, viewport_height)
        self.draw_board()

        local_column = (anchor_x - old_left) / old_cell
        local_row = (anchor_y - old_top) / old_cell
        new_anchor_x = self.board_left + local_column * self.cell_size
        new_anchor_y = self.board_top + local_row * self.cell_size
        scroll_width = self.board_left + self.width * self.cell_size + 4
        scroll_height = self.board_top + self.height * self.cell_size + 4

        x_fraction = max(0.0, min(1.0, (new_anchor_x - viewport_width / 2) / scroll_width))
        y_fraction = max(0.0, min(1.0, (new_anchor_y - viewport_height / 2) / scroll_height))
        self.canvas.xview_moveto(x_fraction)
        self.canvas.yview_moveto(y_fraction)

    def fit_board(self):
        self.fit_mode = True
        self.zoom_scale = 1.0
        self.update_board_geometry(
            self.canvas.winfo_width(),
            self.canvas.winfo_height(),
        )
        self.draw_board()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def on_board_mousewheel(self, event, delta: int | None = None):
        wheel_delta = delta if delta is not None else getattr(event, "delta", 0)
        if wheel_delta == 0:
            return "break"

        viewport_width = self.canvas.winfo_width()
        viewport_height = self.canvas.winfo_height()
        anchor_x = self.canvas.canvasx(event.x)
        anchor_y = self.canvas.canvasy(event.y)
        old_cell = self.cell_size
        old_left = self.board_left
        old_top = self.board_top
        factor = 1.25 if wheel_delta > 0 else 0.8

        self.fit_mode = False
        self.zoom_scale = max(0.5, min(4.0, self.zoom_scale * factor))
        self.update_board_geometry(viewport_width, viewport_height)
        self.draw_board()

        local_column = (anchor_x - old_left) / old_cell
        local_row = (anchor_y - old_top) / old_cell
        new_anchor_x = self.board_left + local_column * self.cell_size
        new_anchor_y = self.board_top + local_row * self.cell_size
        scroll_width = self.board_left + self.width * self.cell_size + 4
        scroll_height = self.board_top + self.height * self.cell_size + 4

        self.canvas.xview_moveto(max(0.0, min(1.0, (new_anchor_x - event.x) / scroll_width)))
        self.canvas.yview_moveto(max(0.0, min(1.0, (new_anchor_y - event.y) / scroll_height)))
        return "break"

    def on_root_configure(self, event):
        if event.widget is not self.root:
            return
        if self.resize_after_id is not None:
            self.root.after_cancel(self.resize_after_id)
        self.resize_after_id = self.root.after(100, self.apply_responsive_layout)

    def on_canvas_configure(self, _event):
        if self.resize_after_id is not None:
            self.root.after_cancel(self.resize_after_id)
        self.resize_after_id = self.root.after(80, self.apply_responsive_layout)

    def apply_responsive_layout(self):
        self.resize_after_id = None
        if not self.root.winfo_exists():
            return

        window_width = max(640, self.root.winfo_width())
        sidebar_width = max(140, min(190, int(window_width * 0.15)))
        inspector_width = max(230, min(350, int(window_width * 0.28)))
        self.sidebar.configure(width=sidebar_width)
        self.inspector.configure(width=inspector_width)
        self.status.configure(wraplength=max(110, sidebar_width - 28))
        self.step_counter.configure(wraplength=max(110, sidebar_width - 28))
        self.node_counter.configure(wraplength=max(110, sidebar_width - 28))
        self.explanation.configure(wraplength=max(240, self.board_panel.winfo_width() - 36))

        self.update_board_geometry(self.canvas.winfo_width(), self.canvas.winfo_height())
        layout_signature = (
            self.root.winfo_width(),
            self.root.winfo_height(),
            self.canvas.winfo_width(),
            self.canvas.winfo_height(),
            self.width,
            self.height,
            self.zoom_scale,
            self.fit_mode,
        )
        if layout_signature != self._last_layout_signature:
            self._last_layout_signature = layout_signature
            self.draw_board()

    def start_editing(self):
        if self.editing:
            return
        self.pause_play()
        self.reset_trace()
        self.editing = True
        self.drawing_grid = [row[:] for row in self.solution_grid]
        self.edit_button.config(state="disabled")
        self.apply_button.config(state="normal")
        self.cancel_edit_button.config(state="normal")
        self.resize_button.config(state="normal")
        self.status.config(text="Editing solution · left-click to fill, right-click to erase", fg=COLORS["warning"])
        self.explanation.config(
            text="Draw the solution on the grid. Left-click or drag to fill cells; right-click or drag to erase. Resize the field if needed, then apply to generate clues."
        )
        self.draw_board()

    def paint_cell(self, event):
        if not self.editing:
            return
        column = int((self.canvas.canvasx(event.x) - self.board_left) // self.cell_size)
        row = int((self.canvas.canvasy(event.y) - self.board_top) // self.cell_size)
        if 0 <= row < self.height and 0 <= column < self.width:
            if self.drawing_grid[row][column] != 1:
                self.drawing_grid[row][column] = 1
                self.draw_board()

    def erase_cell(self, event):
        if not self.editing:
            return
        column = int((self.canvas.canvasx(event.x) - self.board_left) // self.cell_size)
        row = int((self.canvas.canvasy(event.y) - self.board_top) // self.cell_size)
        if 0 <= row < self.height and 0 <= column < self.width:
            if self.drawing_grid[row][column] != 0:
                self.drawing_grid[row][column] = 0
                self.draw_board()

    def finish_editing(self):
        self.editing = False
        self.edit_button.config(state="normal")
        self.apply_button.config(state="disabled")
        self.cancel_edit_button.config(state="disabled")
        self.resize_button.config(state="disabled")

    def resize_editing_field(self):
        if not self.editing:
            return
        dimensions = self.ask_puzzle_dimensions(
            title="Resize field",
            confirm_text="Resize",
        )
        if dimensions is None:
            return

        height, width = dimensions
        if (height, width) == (self.height, self.width):
            return

        cropped_cells = sum(
            value == 1
            for row_index, row in enumerate(self.drawing_grid)
            for column_index, value in enumerate(row)
            if row_index >= height or column_index >= width
        )
        if cropped_cells and not messagebox.askyesno(
            "Confirm field resize",
            f"Resizing will remove {cropped_cells} filled "
            f"{'cell' if cropped_cells == 1 else 'cells'}. Continue?",
            parent=self.root,
        ):
            return

        self.drawing_grid = resize_grid(self.drawing_grid, height, width)
        self.height = height
        self.width = width
        self.puzzle_info.config(text=f"{self.width} × {self.height}  ·  CSP")
        self.fit_mode = True
        self.zoom_scale = 1.0
        self.update_board_geometry()
        self.draw_board()

    def apply_drawing(self):
        try:
            new_puzzle = Puzzle.from_grid(self.drawing_grid)
        except ValueError as error:
            messagebox.showerror("Invalid drawing", str(error), parent=self.root)
            return
        recheck_image_uniqueness = self.recheck_image_uniqueness_on_apply
        self.recheck_image_uniqueness_on_apply = False
        self.finish_editing()
        self.set_puzzle(new_puzzle, self.drawing_grid, "Drawing applied; clues were generated.")
        if recheck_image_uniqueness:
            self.start_image_uniqueness_check(new_puzzle, self.drawing_grid)

    def cancel_editing(self):
        if not self.editing:
            return
        self.finish_editing()
        self.recheck_image_uniqueness_on_apply = False
        self.height = self.puzzle.height
        self.width = self.puzzle.width
        self.row_clues = self.puzzle.row_clues
        self.col_clues = self.puzzle.col_clues
        self.drawing_grid = [row[:] for row in self.solution_grid]
        self.puzzle_info.config(text=f"{self.width} × {self.height}  ·  CSP")
        self.update_board_geometry()
        self.status.config(text="Editing cancelled", fg=COLORS["muted"])
        self.draw_board()

    def generate_puzzle(self):
        if self.solve_thread is not None and self.solve_thread.is_alive():
            return
        dimensions = self.ask_puzzle_dimensions()
        if dimensions is None:
            return
        height, width = dimensions
        self.pause_play()
        self.start_background_task(
            "generate",
            "Generating unique puzzle…",
            "The generator is checking candidate puzzles in the background. You can cancel it.",
            lambda cancel_event, report_progress: generate_unique_puzzle(
                height,
                width=width,
                cancel_event=cancel_event,
                progress_callback=report_progress,
            ),
        )

    def load_1bit_image(self):
        if self.solve_thread is not None and self.solve_thread.is_alive():
            return
        path = filedialog.askopenfilename(
            title="Load 1-bit image",
            parent=self.root,
            filetypes=[
                ("Images", "*.png *.bmp *.gif *.jpg *.jpeg *.tif *.tiff"),
                ("PNG", "*.png"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            grid = load_1bit_image_grid(path)
            puzzle = Puzzle.from_grid(grid)
        except (OSError, ValueError) as error:
            messagebox.showerror("Load 1-bit image", str(error), parent=self.root)
            return

        self.start_image_uniqueness_check(puzzle, grid)

    def start_image_uniqueness_check(
        self,
        puzzle: Puzzle,
        grid: list[list[int]],
    ):
        max_nodes = None
        if puzzle.height * puzzle.width >= 10000:
            node_limit = simpledialog.askinteger(
                "Check image uniqueness",
                "Maximum search nodes (enter 0 for no limit). "
                "The check may take a long time; you can cancel it while it runs.",
                initialvalue=DEFAULT_LARGE_SEARCH_NODE_LIMIT,
                minvalue=0,
                parent=self.root,
            )
            if node_limit is None:
                return
            max_nodes = node_limit or None

        self.pause_play()
        self.pending_image_import = (puzzle, [row[:] for row in grid])
        self.start_background_task(
            "image_check",
            "Checking image uniqueness…",
            "Checking whether another solution satisfies the image clues. You can cancel the check.",
            lambda cancel_event, report_progress: NonogramSolver(
                puzzle,
                max_steps=2,
                max_candidates_per_step=1,
                max_solutions=2,
                max_nodes=max_nodes,
                cancel_event=cancel_event,
                progress_callback=report_progress,
            ).solve(),
        )

    def start_manual_image_correction(self, dialog: tk.Toplevel):
        dialog.destroy()
        self.recheck_image_uniqueness_on_apply = True
        self.start_editing()

    def finish_image_import(self, result: SolverResult):
        pending = self.pending_image_import
        self.pending_image_import = None
        if pending is None:
            messagebox.showerror(
                "Image uniqueness check",
                "The imported image data is unavailable.",
                parent=self.root,
            )
            return

        puzzle, original_grid = pending
        if result.unique is True:
            self.set_puzzle(
                puzzle,
                original_grid,
                f"Loaded image: {puzzle.width} × {puzzle.height} · unique solution.",
            )
            self.explanation.config(
                text=f"The imported image is the only solution. "
                f"Checked {result.nodes:,} search nodes."
            )
            return

        if result.unique is False:
            alternatives = (result.solution, result.alternate_solution)
            alternate = next(
                (
                    candidate
                    for candidate in alternatives
                    if candidate is not None and candidate != original_grid
                ),
                None,
            )
            if alternate is None:
                self.set_puzzle(
                    puzzle,
                    original_grid,
                    "Image imported; uniqueness check reported multiple solutions.",
                )
                messagebox.showerror(
                    "Image uniqueness check",
                    "The solver found multiple solutions but could not provide "
                    "an alternative grid.",
                    parent=self.root,
                )
                return

            difference_count = 0
            difference_sample: list[tuple[int, int]] = []
            for row in range(puzzle.height):
                for column in range(puzzle.width):
                    if original_grid[row][column] != alternate[row][column]:
                        difference_count += 1
                        if len(difference_sample) < 30:
                            difference_sample.append((row, column))
            self.set_puzzle(
                puzzle,
                original_grid,
                f"Image has multiple solutions · {difference_count:,} differing cells.",
            )
            self.explanation.config(
                text=(
                    f"Another valid solution differs from the imported image in "
                    f"{difference_count:,} cells. The differences are highlighted."
                )
            )
            self.show_alternative_solution(
                puzzle,
                original_grid,
                alternate,
                difference_count,
                difference_sample,
            )
            return

        self.set_puzzle(
            puzzle,
            original_grid,
            "Image imported; uniqueness was not determined.",
        )
        self.status.config(text="Uniqueness not determined", fg=COLORS["warning"])
        self.explanation.config(
            text=(
                f"Imported image retained after {result.nodes:,} search nodes. "
                f"{result.message}"
            )
        )

    def show_alternative_solution(
        self,
        puzzle: Puzzle,
        original_grid: list[list[int]],
        alternate: list[list[int]],
        difference_count: int,
        difference_sample: list[tuple[int, int]],
        *,
        heading: str = "Alternative solution",
        apply_text: str = "Use alternative",
        apply_status: str = "Alternative valid solution selected.",
        explanation: str = (
            "Blue: filled in both grids · Coral: filled only in the alternative · "
            "Yellow: filled only in the imported image."
        ),
    ):
        dialog = tk.Toplevel(self.root)
        dialog.title(heading)
        dialog.transient(self.root)
        dialog.geometry("860x700")
        dialog.minsize(620, 480)
        dialog.configure(bg=COLORS["panel"])

        tk.Label(
            dialog,
            text=(
                f"{heading} · {difference_count:,} cells differ "
                "from the imported image"
            ),
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", padx=14, pady=(14, 6))
        tk.Label(
            dialog,
            text=explanation,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 8))

        width, height = puzzle.width, puzzle.height
        scale = max(1, min(16, 720 // width, 500 // height))
        pixels = bytearray(width * height)
        for row in range(height):
            for column in range(width):
                original_value = original_grid[row][column]
                alternate_value = alternate[row][column]
                if original_value != alternate_value:
                    pixel = 2 if alternate_value else 3
                else:
                    pixel = 1 if alternate_value else 0
                pixels[row * width + column] = pixel

        image = Image.frombytes("P", (width, height), bytes(pixels))
        image.putpalette(
            [
                248, 250, 252,
                56, 189, 248,
                251, 113, 133,
                251, 191, 36,
            ] + [0] * (768 - 12)
        )
        image = image.convert("RGB")
        if scale > 1:
            image = image.resize(
                (width * scale, height * scale),
                Image.Resampling.NEAREST,
            )
        if scale >= 4:
            drawing = ImageDraw.Draw(image)
            for x in range(0, image.width, scale):
                drawing.line((x, 0, x, image.height - 1), fill="#94a3b8")
            for y in range(0, image.height, scale):
                drawing.line((0, y, image.width - 1, y), fill="#94a3b8")
        preview = ImageTk.PhotoImage(image)

        board = tk.Frame(dialog, bg=COLORS["panel"])
        board.pack(fill="both", expand=True, padx=10, pady=4)
        canvas = tk.Canvas(
            board,
            bg="#f8fafc",
            highlightthickness=0,
            xscrollincrement=scale,
            yscrollincrement=scale,
        )
        horizontal = ttk.Scrollbar(board, orient="horizontal", command=canvas.xview)
        vertical = ttk.Scrollbar(board, orient="vertical", command=canvas.yview)
        canvas.configure(
            xscrollcommand=horizontal.set,
            yscrollcommand=vertical.set,
            scrollregion=(0, 0, image.width, image.height),
        )
        canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        board.rowconfigure(0, weight=1)
        board.columnconfigure(0, weight=1)
        canvas.create_image(0, 0, image=preview, anchor="nw")
        dialog.comparison_preview = preview

        coordinates = ", ".join(
            f"({row + 1},{column + 1})"
            for row, column in difference_sample
        )
        if difference_count > len(difference_sample):
            coordinates += f", … and {difference_count - len(difference_sample):,} more"
        tk.Label(
            dialog,
            text=f"Different cells (row,column): {coordinates}",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=14, pady=6)

        buttons = tk.Frame(dialog, bg=COLORS["panel"])
        buttons.pack(fill="x", padx=14, pady=(4, 14))

        def keep_imported():
            dialog.destroy()

        def use_alternative():
            self.set_puzzle(
                puzzle,
                alternate,
                apply_status,
            )
            dialog.destroy()

        ttk.Button(
            buttons,
            text="Keep imported image",
            command=keep_imported,
        ).pack(side="right")
        ttk.Button(
            buttons,
            text=apply_text,
            command=use_alternative,
        ).pack(side="right", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Correct image and recheck",
            command=lambda: self.start_manual_image_correction(dialog),
        ).pack(side="left")
        dialog.protocol("WM_DELETE_WINDOW", keep_imported)
        dialog.grab_set()
        dialog.focus_set()

    def ask_puzzle_dimensions(
        self,
        *,
        title: str = "Generate puzzle",
        confirm_text: str = "Generate",
    ) -> tuple[int, int] | None:
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.configure(bg=COLORS["panel"])

        tk.Label(
            dialog,
            text=f"Choose dimensions ({MIN_PUZZLE_SIZE}–{MAX_PUZZLE_SIZE})",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=16, pady=(16, 10))

        values = tk.Frame(dialog, bg=COLORS["panel"])
        values.pack(fill="x", padx=16)
        height_var = tk.StringVar(value=str(self.height))
        width_var = tk.StringVar(value=str(self.width))

        for column, label, variable in (
            (0, "Height (rows)", height_var),
            (1, "Width (columns)", width_var),
        ):
            field = tk.Frame(values, bg=COLORS["panel"])
            field.grid(row=0, column=column, padx=(0, 12) if column == 0 else 0)
            tk.Label(
                field,
                text=label,
                bg=COLORS["panel"],
                fg=COLORS["muted"],
                font=("Segoe UI", 9),
            ).pack(anchor="w", pady=(0, 4))
            ttk.Spinbox(
                field,
                from_=MIN_PUZZLE_SIZE,
                to=MAX_PUZZLE_SIZE,
                textvariable=variable,
                width=8,
            ).pack(anchor="w")

        result: list[tuple[int, int] | None] = [None]

        def generate():
            try:
                height, width = int(height_var.get()), int(width_var.get())
            except ValueError:
                messagebox.showerror(
                    "Invalid dimensions",
                    "Enter a whole number for both dimensions.",
                    parent=dialog,
                )
                return
            if not (
                MIN_PUZZLE_SIZE <= height <= MAX_PUZZLE_SIZE
                and MIN_PUZZLE_SIZE <= width <= MAX_PUZZLE_SIZE
            ):
                messagebox.showerror(
                    "Invalid dimensions",
                    f"Dimensions must be between {MIN_PUZZLE_SIZE} and {MAX_PUZZLE_SIZE}.",
                    parent=dialog,
                )
                return
            result[0] = (height, width)
            dialog.destroy()

        buttons = tk.Frame(dialog, bg=COLORS["panel"])
        buttons.pack(fill="x", padx=16, pady=16)
        ttk.Button(buttons, text=confirm_text, command=generate).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(
            side="right",
            padx=(0, 8),
        )

        dialog.bind("<Return>", lambda _event: generate())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        dialog.wait_window()
        return result[0]

    def save_current_puzzle(self):
        if self.solve_thread is not None and self.solve_thread.is_alive():
            return
        name = simpledialog.askstring(
            "Save puzzle",
            "Name this puzzle:",
            parent=self.root,
        )
        if name is None:
            return
        try:
            existing = next(
                (
                    entry
                    for entry in list_puzzles()
                    if not entry.builtin and entry.name.casefold() == name.strip().casefold()
                ),
                None,
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("Save puzzle", str(error), parent=self.root)
            return
        if existing is not None and not messagebox.askyesno(
            "Replace saved puzzle",
            f"A puzzle named “{existing.name}” already exists. Replace it?",
            parent=self.root,
        ):
            return
        grid = self.drawing_grid if self.editing else self.solution_grid
        try:
            save_puzzle(name, grid)
        except (OSError, ValueError) as error:
            messagebox.showerror("Save puzzle", str(error), parent=self.root)
            return
        self.status.config(text=f"Saved “{name.strip()}”", fg=COLORS["success"])

    def open_puzzle_library(self):
        if self.solve_thread is not None and self.solve_thread.is_alive():
            return
        try:
            entries = list_puzzles()
        except (OSError, ValueError) as error:
            messagebox.showerror("Puzzle library", str(error), parent=self.root)
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Puzzle library")
        dialog.transient(self.root)
        dialog.configure(bg=COLORS["panel"])
        dialog.minsize(360, 300)
        dialog.geometry("440x420")

        tk.Label(
            dialog,
            text="Choose a built-in or saved puzzle",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=14, pady=(14, 8))

        container = tk.Frame(dialog, bg=COLORS["panel"])
        container.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        puzzle_list = tk.Listbox(
            container,
            bg="#0b1220",
            fg=COLORS["text"],
            selectbackground="#164e63",
            selectforeground="#f0f9ff",
            relief="flat",
            activestyle="none",
            font=("Segoe UI", 10),
        )
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=puzzle_list.yview)
        puzzle_list.configure(yscrollcommand=scrollbar.set)
        puzzle_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        for entry in entries:
            source = "Built-in" if entry.builtin else "Saved"
            puzzle_list.insert(
                "end",
                f"{entry.name}  ·  {len(entry.grid[0])}×{len(entry.grid)}  ·  {source}",
            )
        puzzle_list.selection_set(0)

        button_row = tk.Frame(dialog, bg=COLORS["panel"])
        button_row.pack(fill="x", padx=14, pady=(0, 14))

        def selected_entry() -> PuzzleLibraryEntry | None:
            selection = puzzle_list.curselection()
            return entries[selection[0]] if selection else None

        def load_selected(_event=None):
            entry = selected_entry()
            if entry is None:
                messagebox.showinfo("Puzzle library", "Select a puzzle first.", parent=dialog)
                return
            self.set_puzzle(
                Puzzle.from_grid(entry.grid),
                entry.grid,
                f"Loaded {entry.name} from the puzzle library.",
            )
            dialog.destroy()

        def remove_selected():
            selection = puzzle_list.curselection()
            entry = selected_entry()
            if entry is None or entry.builtin:
                messagebox.showinfo(
                    "Puzzle library",
                    "Select a saved puzzle to remove.",
                    parent=dialog,
                )
                return
            if not messagebox.askyesno(
                "Delete saved puzzle",
                f"Delete “{entry.name}” from the library?",
                parent=dialog,
            ):
                return
            try:
                delete_saved_puzzle(entry.name)
                entries.remove(entry)
                puzzle_list.delete(selection[0])
                if entries:
                    puzzle_list.selection_set(min(selection[0], len(entries) - 1))
            except (OSError, ValueError) as error:
                messagebox.showerror("Puzzle library", str(error), parent=dialog)

        ttk.Button(button_row, text="Load", command=load_selected).pack(side="left")
        ttk.Button(button_row, text="Delete saved", command=remove_selected).pack(side="left", padx=8)
        ttk.Button(button_row, text="Close", command=dialog.destroy).pack(side="right")
        puzzle_list.bind("<Double-Button-1>", load_selected)
        dialog.bind("<Return>", load_selected)
        dialog.grab_set()
        dialog.focus_set()

    def set_puzzle(self, puzzle: Puzzle, solution: list[list[int]], status: str):
        self.finish_editing()
        self.puzzle = puzzle
        self.solution_grid = [row[:] for row in solution]
        self.drawing_grid = [row[:] for row in solution]
        self.height = puzzle.height
        self.width = puzzle.width
        self.row_clues = puzzle.row_clues
        self.col_clues = puzzle.col_clues
        self.puzzle_info.config(text=f"{self.width} × {self.height}  ·  CSP")
        self.fit_mode = True
        self.zoom_scale = 1.0
        self.update_board_geometry()
        self.reset_trace()
        self.status.config(text=status, fg=COLORS["success"])
        self.explanation.config(text="Solve the puzzle or edit the solution to create another one.")
        self.draw_board()

    def reset_trace(self):
        self.steps = []
        self.step_index = -1
        self.solved = False
        self.omitted_steps = 0
        self.total_trace_steps = 0
        self.visible_grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        self.step_counter.config(text="Steps: — / —")
        self.node_counter.config(text="Search nodes: —")
        self.progress["value"] = 0
        self.state_tree.delete(*self.state_tree.get_children())
        self.decision_tree.delete(*self.decision_tree.get_children())
        self.candidate_list.delete(0, "end")
        self.candidate_title.config(text="Candidates for the selected line")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def build_inspector(self):
        self.notebook = ttk.Notebook(self.inspector)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        state_tab = tk.Frame(self.notebook, bg=COLORS["panel"])
        candidates_tab = tk.Frame(self.notebook, bg=COLORS["panel"])
        decisions_tab = tk.Frame(self.notebook, bg=COLORS["panel"])
        self.notebook.add(state_tab, text="AI state")
        self.notebook.add(candidates_tab, text="Candidates")
        self.notebook.add(decisions_tab, text="Decisions")

        tk.Label(
            state_tab,
            text="Remaining line domains",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=10, pady=(10, 6))
        self.state_tree = ttk.Treeview(
            state_tab,
            columns=("line", "clues", "count"),
            show="headings",
            height=9,
        )
        for column, title, width in (
            ("line", "Line", 55),
            ("clues", "Clues", 145),
            ("count", "Options", 65),
        ):
            self.state_tree.heading(column, text=title)
            self.state_tree.column(column, width=width, anchor="w" if column == "clues" else "center")
        self.state_tree.pack(fill="x", padx=8)

        tk.Label(
            state_tab,
            text="Reasoning log",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=10, pady=(12, 6))
        self.log_text = tk.Text(
            state_tab,
            height=10,
            bg="#0b1220",
            fg="#cbd5e1",
            insertbackground=COLORS["text"],
            relief="flat",
            wrap="word",
            font=("Consolas", 9),
            padx=8,
            pady=8,
            state="disabled",
        )
        self.log_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.candidate_title = tk.Label(
            candidates_tab,
            text="Candidates for the selected line",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            wraplength=300,
            justify="left",
        )
        self.candidate_title.pack(anchor="w", padx=10, pady=(12, 8))
        candidate_container = tk.Frame(candidates_tab, bg=COLORS["panel"])
        candidate_container.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.candidate_list = tk.Listbox(
            candidate_container,
            bg="#0b1220",
            fg=COLORS["text"],
            selectbackground="#164e63",
            selectforeground="#f0f9ff",
            relief="flat",
            font=("Consolas", 10),
            activestyle="none",
        )
        candidate_scroll = ttk.Scrollbar(candidate_container, orient="vertical", command=self.candidate_list.yview)
        self.candidate_list.configure(yscrollcommand=candidate_scroll.set)
        self.candidate_list.pack(side="left", fill="both", expand=True)
        candidate_scroll.pack(side="right", fill="y")

        tk.Label(
            decisions_tab,
            text="MRV branch decisions",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=10, pady=(12, 8))
        self.decision_tree = ttk.Treeview(
            decisions_tab,
            columns=("step", "line", "choice"),
            show="headings",
        )
        for column, title, width in (
            ("step", "Step", 50),
            ("line", "Selected line", 105),
            ("choice", "Candidate", 145),
        ):
            self.decision_tree.heading(column, text=title)
            self.decision_tree.column(column, width=width, anchor="center")
        self.decision_tree.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def current_focus(self):
        if self.step_index < 0 or self.step_index >= len(self.steps):
            return None
        return self.steps[self.step_index].focus

    def update_inspector(self):
        if self.step_index < 0 or self.step_index >= len(self.steps):
            return

        step = self.steps[self.step_index]
        self.state_tree.delete(*self.state_tree.get_children())
        self.state_tree.tag_configure("focused", background="#123047")

        focused_kind, focused_index = step.focus if step.focus else (None, -1)
        for index, (clue, count) in enumerate(zip(self.row_clues, step.row_domain_sizes)):
            self.state_tree.insert(
                "",
                "end",
                iid=f"R{index + 1}",
                values=(f"Row {index + 1}", " ".join(map(str, clue)), count),
                tags=("focused",) if focused_kind == "row" and focused_index == index else (),
            )
        for index, (clue, count) in enumerate(zip(self.col_clues, step.col_domain_sizes)):
            self.state_tree.insert(
                "",
                "end",
                iid=f"C{index + 1}",
                values=(f"Col {index + 1}", " ".join(map(str, clue)), count),
                tags=("focused",) if focused_kind == "col" and focused_index == index else (),
            )

        if step.focus:
            line_kind, line_index = step.focus
            line_name = "row" if line_kind == "row" else "column"
            candidate_count = step.candidate_total or len(step.candidate_patterns)
            self.candidate_title.config(
                text=f"Candidates for {line_name} {line_index + 1}  ·  {candidate_count:,} options"
            )
        else:
            self.candidate_title.config(text="Candidates for the selected line")

        self.candidate_list.delete(0, "end")
        if step.candidate_patterns:
            for candidate in step.candidate_patterns:
                marker = "  ✓  " if candidate == step.selected_candidate else "      "
                self.candidate_list.insert("end", f"{marker}{candidate}")
                if candidate == step.selected_candidate:
                    self.candidate_list.itemconfig("end", fg=COLORS["success"])
            if step.candidate_total > len(step.candidate_patterns):
                self.candidate_list.insert(
                    "end",
                    f"… {step.candidate_total - len(step.candidate_patterns):,} more omitted",
                )
        else:
            self.candidate_list.insert("end", "No active candidate set at this step.")

        self.decision_tree.delete(*self.decision_tree.get_children())
        current_decision = None
        for index, decision in enumerate(self.steps[:self.step_index + 1]):
            if decision.phase != "decision" or not decision.focus:
                continue
            kind, line_index = decision.focus
            label = f"{'Row' if kind == 'row' else 'Column'} {line_index + 1}"
            choice = f"{decision.candidate_number}: {decision.selected_candidate}"
            item_id = f"D{index}"
            self.decision_tree.insert(
                "",
                "end",
                iid=item_id,
                values=(index + 1, label, choice),
            )
            if index == self.step_index:
                current_decision = item_id
        if current_decision:
            self.decision_tree.selection_set(current_decision)
            self.decision_tree.see(current_decision)

        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        for index, entry in enumerate(self.steps[:self.step_index + 1], start=1):
            if self.omitted_steps and index == len(self.steps):
                self.log_text.insert(
                    "end",
                    f"… {self.omitted_steps:,} intermediate steps omitted by the trace limit …\n\n",
                )
            marker = {
                "state": "STATE",
                "decision": "DECISION",
                "contradiction": "CONFLICT",
                "solved": "SOLVED",
            }.get(entry.phase, "INFO")
            self.log_text.insert("end", f"{index:03d}  [{marker}] {entry.explanation}\n\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def draw_board(self):
        self.canvas.delete("all")
        cell = self.cell_size
        cell_line_width = max(1, round(cell / 38))
        cross_line_width = max(1, round(cell / 18))
        divider_line_width = max(1, round(cell / 12))
        focus_line_width = max(1, round(cell / 12))
        block_size = max(5, int(round(12 / max(1, cell)) * 5))
        block_size = min(block_size, max(5, max(self.width, self.height)))
        left = self.board_left
        top = self.board_top
        board_right = left + self.width * cell
        board_bottom = top + self.height * cell
        self.canvas.configure(scrollregion=(0, 0, board_right + 4, board_bottom + 4))
        focus = self.current_focus()
        if cell < 4:
            self.canvas.create_rectangle(
                left,
                top,
                board_right,
                board_bottom,
                fill="#f8fafc",
                outline="",
                width=0,
            )

        for c in range(self.width):
            clue = self.col_clues[c] if c < len(self.col_clues) else ()
            x = left + c * cell + cell / 2
            for j, value in enumerate(clue):
                y = top - (len(clue) - j) * min(18, max(13, cell // 2))
                self.canvas.create_text(
                    x,
                    y,
                    text=str(value),
                    fill="#cbd5e1",
                    font=("Segoe UI", max(8, min(10, cell // 3)), "bold"),
                )

        for r in range(self.height):
            clue = self.row_clues[r] if r < len(self.row_clues) else ()
            y = top + r * cell + cell / 2
            clue_text = " ".join(str(v) for v in clue)
            self.canvas.create_text(
                left - 12,
                y,
                text=clue_text,
                fill="#cbd5e1",
                anchor="e",
                font=("Segoe UI", max(8, min(10, cell // 3)), "bold"),
            )

            if cell < 4:
                run_start = None
                for c in range(self.width + 1):
                    value = None
                    if c < self.width:
                        value = (
                            self.drawing_grid[r][c] if self.editing
                            else self.visible_grid[r][c]
                        )
                        if self.editing and value == 0:
                            value = None
                    if value == 1:
                        if run_start is None:
                            run_start = c
                    elif run_start is not None:
                        y1 = top + r * cell
                        y2 = y1 + cell
                        self.canvas.create_rectangle(
                            left + run_start * cell,
                            y1,
                            left + c * cell,
                            y2,
                            fill=COLORS["accent"] if not self.editing else "#34d399",
                            outline="",
                            width=0,
                        )
                        run_start = None
                continue

            for c in range(self.width):
                x1 = left + c * cell
                y1 = top + r * cell
                x2, y2 = x1 + cell, y1 + cell
                value = (
                    self.drawing_grid[r][c] if self.editing
                    else self.visible_grid[r][c]
                )
                if self.editing and value == 0:
                    value = None

                if focus and focus[0] == "row" and focus[1] == r:
                    highlight = "#dbeafe"
                elif focus and focus[0] == "col" and focus[1] == c:
                    highlight = "#ede9fe"
                else:
                    highlight = "#f8fafc"

                if value == 1:
                    fill = COLORS["accent"] if not self.editing else "#34d399"
                elif value == 0:
                    fill = "#26364d"
                else:
                    fill = highlight

                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=fill,
                    outline="#64748b" if cell >= 4 else "",
                    width=cell_line_width if cell >= 4 else 0,
                )
                if value == 0 and cell >= 6:
                    self.canvas.create_line(
                        x1 + cell * 0.3, y1 + cell * 0.3,
                        x2 - cell * 0.3, y2 - cell * 0.3,
                        fill="#64748b",
                        width=cross_line_width,
                    )
                    self.canvas.create_line(
                        x1 + cell * 0.3, y2 - cell * 0.3,
                        x2 - cell * 0.3, y1 + cell * 0.3,
                        fill="#64748b",
                        width=cross_line_width,
                    )

        if focus:
            kind, index = focus
            if kind == "row":
                y_top = top + index * cell
                self.canvas.create_rectangle(
                    left,
                    y_top,
                    board_right,
                    y_top + cell,
                    outline="#7dd3fc",
                    width=focus_line_width,
                    fill="",
                )
            else:
                x_left = left + index * cell
                self.canvas.create_rectangle(
                    x_left,
                    top,
                    x_left + cell,
                    board_bottom,
                    outline="#c4b5fd",
                    width=focus_line_width,
                    fill="",
                )

        vertical_boundaries = set(range(0, self.width + 1, block_size))
        vertical_boundaries.add(self.width)
        for i in sorted(vertical_boundaries):
            x = left + i * cell
            self.canvas.create_line(
                x, top, x, board_bottom,
                fill="#0f172a",
                width=divider_line_width,
            )
        horizontal_boundaries = set(range(0, self.height + 1, block_size))
        horizontal_boundaries.add(self.height)
        for i in sorted(horizontal_boundaries):
            y = top + i * cell
            self.canvas.create_line(
                left, y, board_right, y,
                fill="#0f172a",
                width=divider_line_width,
            )

    def solve(self):
        if self.solve_thread is not None and self.solve_thread.is_alive():
            return
        if self.editing:
            self.apply_drawing()
        self.pause_play()
        puzzle = self.puzzle
        max_nodes = None
        if puzzle.height * puzzle.width >= 10000:
            node_limit = simpledialog.askinteger(
                "Large puzzle search limit",
                "Maximum search nodes (enter 0 for no limit):",
                initialvalue=DEFAULT_LARGE_SEARCH_NODE_LIMIT,
                minvalue=0,
                parent=self.root,
            )
            if node_limit is None:
                return
            max_nodes = node_limit or None
        self.reset_trace()

        self.start_background_task(
            "solve",
            "Solving…",
            "The search is running in the background. You can cancel it at any time.",
            lambda cancel_event, report_progress: NonogramSolver(
                puzzle,
                max_nodes=max_nodes,
                cancel_event=cancel_event,
                progress_callback=report_progress,
            ).solve(),
        )

    def start_background_task(
        self,
        task: str,
        status: str,
        explanation: str,
        operation: Callable[
            [Event, Callable[[int], None]],
            SolverResult | GeneratedPuzzle,
        ],
    ):
        cancel_event = Event()
        self.solve_cancel_event = cancel_event
        self.background_task = task
        self.solve_result_queue = Queue(maxsize=1)
        self.solve_progress_queue = Queue(maxsize=1)
        self._progress_last_time = monotonic()
        self._progress_last_nodes = 0
        self._progress_rate = 0.0

        def report_progress(nodes: int) -> None:
            try:
                self.solve_progress_queue.put_nowait(nodes)
            except Full:
                try:
                    self.solve_progress_queue.get_nowait()
                except Empty:
                    pass
                self.solve_progress_queue.put_nowait(nodes)

        def run_solver() -> None:
            try:
                result = operation(cancel_event, report_progress)
                self.solve_result_queue.put(result)
            except Exception as error:
                self.solve_result_queue.put(error)

        self.solve_thread = Thread(target=run_solver, name=f"nonogram-{task}", daemon=True)
        self.solve_thread.start()
        self.set_solver_controls(busy=True)
        self.status.config(text=status, fg=COLORS["accent"])
        self.explanation.config(text=explanation)
        self.cancel_solve_button.config(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start(10)
        self.solve_poll_after_id = self.root.after(100, self.poll_solver)

    def cancel_solve(self):
        if self.solve_cancel_event is not None:
            self.solve_cancel_event.set()
            self.status.config(text="Cancelling task…", fg=COLORS["warning"])

    def poll_solver(self):
        self.solve_poll_after_id = None
        if not self.root.winfo_exists():
            return

        try:
            nodes = self.solve_progress_queue.get_nowait()
        except Empty:
            nodes = None
        if nodes is not None:
            label = (
                "Generation nodes"
                if self.background_task == "generate"
                else "Uniqueness nodes"
                if self.background_task == "image_check"
                else "Search nodes"
            )
            now = monotonic()
            elapsed = now - self._progress_last_time
            if self._progress_last_nodes and elapsed > 0:
                self._progress_rate = (nodes - self._progress_last_nodes) / elapsed
            self._progress_last_time = now
            self._progress_last_nodes = nodes
            rate_text = (
                f" ({self._progress_rate:,.0f} nodes/s)"
                if self._progress_rate > 0
                else ""
            )
            self.node_counter.config(text=f"{label}: {nodes:,}{rate_text}")

        try:
            outcome = self.solve_result_queue.get_nowait()
        except Empty:
            outcome = None

        if outcome is None:
            if self.solve_thread is not None and self.solve_thread.is_alive():
                self.solve_poll_after_id = self.root.after(100, self.poll_solver)
                return
            task = self.background_task
            self.finish_solver_ui()
            title = "Generation error" if task == "generate" else "Solver error"
            messagebox.showerror(title, "The background task stopped without returning a result.", parent=self.root)
            return

        task = self.background_task
        self.finish_solver_ui()
        if isinstance(outcome, Exception):
            if task == "generate" and str(outcome) == "Puzzle generation was cancelled.":
                self.status.config(text="Generation cancelled", fg=COLORS["warning"])
                self.explanation.config(text="No new puzzle was loaded.")
                return
            if task == "image_check" and self.pending_image_import is not None:
                puzzle, grid = self.pending_image_import
                self.pending_image_import = None
                self.set_puzzle(
                    puzzle,
                    grid,
                    "Image imported; uniqueness check failed.",
                )
            title = (
                "Generation error"
                if task == "generate"
                else "Solver error"
            )
            self.status.config(text=title, fg=COLORS["error"])
            messagebox.showerror(title, str(outcome), parent=self.root)
            return

        if task == "image_check":
            if not isinstance(outcome, SolverResult):
                pending = self.pending_image_import
                self.pending_image_import = None
                if pending is not None:
                    puzzle, grid = pending
                    self.set_puzzle(
                        puzzle,
                        grid,
                        "Image imported; uniqueness check returned an invalid result.",
                    )
                messagebox.showerror(
                    "Image uniqueness check",
                    "The background task returned an unexpected result.",
                    parent=self.root,
                )
                return
            self.finish_image_import(outcome)
            return

        if isinstance(outcome, GeneratedPuzzle):
            self.node_counter.config(text=f"Uniqueness nodes: {outcome.nodes:,}")
            self.set_puzzle(
                outcome.puzzle,
                outcome.solution,
                f"Generated uniquely solvable {outcome.puzzle.width}×{outcome.puzzle.height} "
                f"puzzle in {outcome.attempts} attempt(s) "
                f"({outcome.decisions} decisions, {outcome.backtracks} backtracks).",
            )
            return

        result = outcome
        self.steps = result.steps
        self.step_index = -1
        self.solved = result.solution is not None
        self.omitted_steps = result.omitted_steps
        self.total_trace_steps = result.total_steps
        rate_text = (
            f" ({self._progress_rate:,.0f} nodes/s)"
            if self._progress_rate > 0
            else ""
        )
        self.node_counter.config(text=f"Search nodes: {result.nodes:,}{rate_text}")

        if result.cancelled:
            self.status.config(text="Search cancelled", fg=COLORS["warning"])
            if self.steps:
                self.next_step()
            else:
                self.explanation.config(text="Search cancelled before any visualization steps were recorded.")
            return

        if not self.steps:
            if result.node_limit_reached:
                self.status.config(text="Search limit reached", fg=COLORS["warning"])
                self.explanation.config(text=result.message)
                return
            self.status.config(text="No solution", fg=COLORS["error"])
            messagebox.showerror("AI Solver", result.message, parent=self.root)
            return

        self.status.config(
            text=(
                "Solution found"
                if self.solved
                else "Search limit reached"
                if result.node_limit_reached
                else "No solution"
            ),
            fg=(
                COLORS["success"]
                if self.solved
                else COLORS["warning"]
                if result.node_limit_reached
                else COLORS["error"]
            ),
        )
        self.next_step()
        if result.node_limit_reached:
            current_explanation = self.explanation.cget("text")
            self.explanation.config(
                text=f"{current_explanation}\n\n{result.message}"
            )
            self.status.config(text="Search limit reached", fg=COLORS["warning"])

    def finish_solver_ui(self):
        if self.solve_poll_after_id is not None:
            self.root.after_cancel(self.solve_poll_after_id)
            self.solve_poll_after_id = None
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.cancel_solve_button.config(state="disabled")
        self.solve_thread = None
        self.solve_cancel_event = None
        self.background_task = None
        self.set_solver_controls(busy=False)

    def set_solver_controls(self, *, busy: bool):
        state = "disabled" if busy else "normal"
        for button in (
            self.solve_button,
            self.previous_button,
            self.next_button,
            self.play_button,
            self.reset_button,
            self.generate_button,
            self.image_button,
            self.library_button,
            self.save_puzzle_button,
            self.resize_button,
        ):
            button.config(state=state)
        self.edit_button.config(state="disabled" if busy or self.editing else "normal")
        self.apply_button.config(state="normal" if self.editing and not busy else "disabled")
        self.cancel_edit_button.config(state="normal" if self.editing and not busy else "disabled")
        self.resize_button.config(state="normal" if self.editing and not busy else "disabled")
        self.cancel_solve_button.config(state="normal" if busy else "disabled")

    def close(self):
        self.cancel_solve()
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        if self.resize_after_id is not None:
            self.root.after_cancel(self.resize_after_id)
        if self.solve_poll_after_id is not None:
            self.root.after_cancel(self.solve_poll_after_id)
        self.root.destroy()

    def render_step(self):
        if self.step_index < 0 or self.step_index >= len(self.steps):
            return

        step = self.steps[self.step_index]
        self.visible_grid = [row[:] for row in step.board]
        self.draw_board()
        explanation = step.explanation
        if self.omitted_steps and self.step_index == len(self.steps) - 1:
            explanation += (
                f"\n\n{self.omitted_steps:,} intermediate visualization steps were omitted "
                "to keep the trace within its memory limit."
            )
        self.explanation.config(text=explanation)
        trace_label = f"Steps: {self.step_index + 1} / {len(self.steps)}"
        if self.omitted_steps:
            trace_label += f"  (+{self.omitted_steps:,} omitted)"
        self.step_counter.config(text=trace_label)
        self.progress["value"] = ((self.step_index + 1) / len(self.steps)) * 100
        self.update_inspector()

        phase_status = {
            "state": ("Analyzing constraints", COLORS["accent"]),
            "decision": ("Testing candidate", COLORS["warning"]),
            "contradiction": ("Backtracking", COLORS["error"]),
            "solved": ("Solved", COLORS["success"]),
        }
        status_text, status_color = phase_status.get(step.phase, ("Running", COLORS["text"]))
        if not self.solved and step.phase == "solved":
            status_text, status_color = "Search complete", COLORS["text"]
        self.status.config(text=status_text, fg=status_color)

    def next_step(self):
        self.pause_play()

        if not self.steps:
            self.explanation.config(text="Choose “Solve puzzle” to start the solver.")
            return

        if self.step_index + 1 >= len(self.steps):
            self.status.config(text="End of trace", fg=COLORS["muted"])
            return

        self.step_index += 1
        self.render_step()

    def previous_step(self):
        self.pause_play()
        if not self.steps or self.step_index <= 0:
            return
        self.step_index -= 1
        self.render_step()

    def toggle_play(self):
        if self.playing:
            self.pause_play()
            return

        if not self.steps:
            self.solve()
            if not self.steps:
                return

        self.playing = True
        self.play_button.config(text="Ⅱ  Pause")
        self.play_tick()

    def play_tick(self):
        self.after_id = None
        if not self.playing:
            return

        if self.step_index + 1 >= len(self.steps):
            self.pause_play()
            return

        self.step_index += 1
        self.render_step()
        if self.step_index + 1 < len(self.steps):
            self.after_id = self.root.after(450, self.play_tick)
        else:
            self.pause_play()

    def pause_play(self):
        self.playing = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.play_button.config(text="▶  Auto play")

    def reset(self):
        self.pause_play()
        if self.editing:
            self.finish_editing()
            self.drawing_grid = [row[:] for row in self.solution_grid]
        self.visible_grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        self.steps = []
        self.step_index = -1
        self.solved = False
        self.omitted_steps = 0
        self.total_trace_steps = 0
        self.status.config(text="Ready", fg=COLORS["text"])
        self.step_counter.config(text="Steps: — / —")
        self.node_counter.config(text="Search nodes: —")
        self.progress["value"] = 0
        self.explanation.config(text="Start the solver to inspect its reasoning.")
        self.state_tree.delete(*self.state_tree.get_children())
        self.decision_tree.delete(*self.decision_tree.get_children())
        self.candidate_list.delete(0, "end")
        self.candidate_title.config(text="Candidates for the selected line")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self.draw_board()


def main():
    root = tk.Tk()
    NonogramApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
