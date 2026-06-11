import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ══════════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════════
BG_DARK   = "#0f0f1a"
BG_PANEL  = "#1a1a2e"
BG_CARD   = "#16213e"
ACCENT    = "#7c5cbf"
ACCENT_LT = "#a07de0"
TEXT_MAIN = "#e8e0f0"
TEXT_DIM  = "#8a80a0"
BORDER    = "#2e2a45"
SUCCESS   = "#4caf82"
ERROR     = "#e06c75"

FONT_TITLE  = ("Segoe UI", 15, "bold")
FONT_LABEL  = ("Segoe UI", 10)
FONT_SMALL  = ("Segoe UI", 9)
FONT_MONO   = ("Consolas", 9)
FONT_BUTTON = ("Segoe UI", 10, "bold")

# ══════════════════════════════════════════════════════════════════
#  CURVE METADATA
# ══════════════════════════════════════════════════════════════════
CURVE_FIELDS = {
    "Circle": [
        ("Center X",  "xc", "0"),
        ("Center Y",  "yc", "0"),
        ("Radius",    "r",  "5"),
    ],
    "Ellipse": [
        ("Center X",    "xc", "0"),
        ("Center Y",    "yc", "0"),
        ("Semi-axis a", "a",  "6"),
        ("Semi-axis b", "b",  "4"),
    ],
    "Parabola": [
        ("Vertex X",      "xp", "0"),
        ("Vertex Y",      "yp", "0"),
        ("Focus param a", "a",  "1"),
    ],
    "Hyperbola": [
        ("Center X",    "xc", "0"),
        ("Center Y",    "yc", "0"),
        ("Semi-axis a", "a",  "4"),
        ("Semi-axis b", "b",  "3"),
    ],
}

CURVE_FORMULAS = {
    "Circle": (
        " Standard Equation:\n"
        " (x-xc)² + (y-yc)² = r²\n\n"
        " Parametric Equation:\n"
        " x(θ) = xc + r · cos(θ)\n"
        " y(θ) = yc + r · sin(θ)\n"
        " θ ∈ [0, 2π]"
    ),
    "Ellipse": (
        " Standard Equation:\n"
        " (x-xc)²/a² + (y-yc)²/b² = 1\n\n"
        " Parametric Equation:\n"
        " x(θ) = xc + a · cos(θ)\n"
        " y(θ) = yc + b · sin(θ)\n"
        " θ ∈ [0, 2π]"
    ),
    "Parabola": (
        " Standard Equation:\n"
        " (y-yp)² = 4a(x-xp)\n\n"
        " Parametric Equation:\n"
        " x(t) = xp + a · t²\n"
        " y(t) = yp + 2a · t\n"
        " t ∈ (-∞, +∞)"
    ),
    "Hyperbola": (
        " Standard Equation:\n"
        " (x-xc)²/a² - (y-yc)²/b² = 1\n\n"
        " Parametric Equation:\n"
        " x(θ) = xc ± a · sec(θ)\n"
        " y(θ) = yc + b · tan(θ)\n"
        " θ ∈ (-π/2, π/2)"
    ),
}

CURVE_COLORS = {
    "Circle":    "#a07de0",
    "Ellipse":   "#4caf82",
    "Parabola":  "#e0a060",
    "Hyperbola": "#e06c75",
}

CURVE_ICONS = {
    "Circle":    "○",
    "Ellipse":   "⬭",
    "Parabola":  "⌒",
    "Hyperbola": "⌇",
}

# Jumlah marker yang ditampilkan di atas kurva
MARKER_COUNT = 24

# ══════════════════════════════════════════════════════════════════
#  MATH
# ══════════════════════════════════════════════════════════════════
def compute_curve(curve: str, params: dict):
    """Return list of (x, y) branches."""
    if curve == "Circle":
        if params["r"] <= 0:
            raise ValueError("Radius (r) harus > 0.")
        θ = np.linspace(0, 2 * np.pi, 360)
        x = params["xc"] + params["r"] * np.cos(θ)
        y = params["yc"] + params["r"] * np.sin(θ)
        return [(x, y)]

    elif curve == "Ellipse":
        if params["a"] <= 0 or params["b"] <= 0:
            raise ValueError("Semi-axis a dan b harus > 0.")
        θ = np.linspace(0, 2 * np.pi, 360)
        x = params["xc"] + params["a"] * np.cos(θ)
        y = params["yc"] + params["b"] * np.sin(θ)
        return [(x, y)]

    elif curve == "Parabola":
        if params["a"] == 0:
            raise ValueError("Parameter a tidak boleh 0.")
        t = np.linspace(-5, 5, 200)
        x = params["xp"] + params["a"] * t**2
        y = params["yp"] + 2 * params["a"] * t
        return [(x, y)]

    elif curve == "Hyperbola":
        if params["a"] <= 0 or params["b"] <= 0:
            raise ValueError("Semi-axis a dan b harus > 0.")
        θ = np.linspace(-np.pi/2 + 0.05, np.pi/2 - 0.05, 300)
        sec_θ = 1 / np.cos(θ)
        xc, yc, a, b = params["xc"], params["yc"], params["a"], params["b"]
        x1 = xc + a * sec_θ
        x2 = xc - a * sec_θ
        y  = yc + b * np.tan(θ)
        return [(x1, y), (x2, y)]

    return []


def sample_markers(x: np.ndarray, y: np.ndarray, n: int):
    """Ambil n titik yang tersebar merata dari array kurva."""
    idx = np.linspace(0, len(x) - 1, n, dtype=int)
    return x[idx], y[idx]


# ══════════════════════════════════════════════════════════════════
#  APP
# ══════════════════════════════════════════════════════════════════
class ConicApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Parametric Conic Curve Generator")
        self.geometry("1120x740")
        self.minsize(950, 650)
        self.configure(bg=BG_DARK)
        self.resizable(True, True)

        self._style_ttk()
        self._build_ui()
        self._on_curve_change()

    # ── TTK styling ──────────────────────────────────────────────
    def _style_ttk(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TCombobox",
            fieldbackground=BG_CARD, background=BG_CARD,
            foreground=TEXT_MAIN, selectbackground=ACCENT,
            selectforeground=TEXT_MAIN, bordercolor=BORDER,
            arrowcolor=ACCENT_LT, relief="flat",
            padding=(8, 6), font=FONT_LABEL,
        )
        s.map("TCombobox",
            fieldbackground=[("readonly", BG_CARD)],
            background=[("readonly", BG_CARD)],
        )
        s.configure("Treeview",
            background=BG_CARD, foreground=TEXT_MAIN,
            fieldbackground=BG_CARD, bordercolor=BORDER,
            rowheight=24, font=FONT_MONO,
        )
        s.configure("Treeview.Heading",
            background=BG_PANEL, foreground=ACCENT_LT,
            relief="flat", font=("Segoe UI", 9, "bold"),
        )
        s.map("Treeview",
            background=[("selected", ACCENT)],
            foreground=[("selected", TEXT_MAIN)],
        )
        s.configure("Vertical.TScrollbar",
            background=BG_PANEL, troughcolor=BG_DARK,
            arrowcolor=ACCENT_LT, bordercolor=BORDER, relief="flat",
        )

    # ── Master layout ────────────────────────────────────────────
    def _build_ui(self):
        hbar = tk.Frame(self, bg=BG_PANEL, height=56)
        hbar.pack(fill="x")
        hbar.pack_propagate(False)
        tk.Label(hbar, text="◈  CONIC CURVE GENERATOR",
                 font=FONT_TITLE, bg=BG_PANEL, fg=TEXT_MAIN
                 ).pack(side="left", padx=20, pady=14)
        tk.Label(hbar, text="Parametric — Circle · Ellipse · Parabola · Hyperbola",
                 font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM
                 ).pack(side="right", padx=20, pady=18)
        tk.Frame(self, bg=ACCENT, height=2).pack(fill="x")

        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=18, pady=14)

        sidebar = tk.Frame(body, bg=BG_PANEL, width=280)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        right = tk.Frame(body, bg=BG_DARK)
        right.pack(side="left", fill="both", expand=True)
        self._build_right(right)

    # ── Sidebar ──────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        def sep(): tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16, pady=6)
        def sec(txt): tk.Label(parent, text=txt, font=("Segoe UI", 8, "bold"),
                               bg=BG_PANEL, fg=TEXT_DIM
                               ).pack(anchor="w", padx=16, pady=(10, 2))

        sec("CURVE TYPE")
        self.curve_var = tk.StringVar(value="Circle")
        combo = ttk.Combobox(parent, textvariable=self.curve_var,
                             values=list(CURVE_FIELDS.keys()),
                             state="readonly", width=24)
        combo.pack(fill="x", padx=16, pady=(0, 8))
        combo.bind("<<ComboboxSelected>>", lambda _: self._on_curve_change())

        self.badge_lbl = tk.Label(parent, text="○  Circle",
                                  font=("Segoe UI", 11, "bold"),
                                  bg=BG_CARD, fg=ACCENT_LT, pady=8)
        self.badge_lbl.pack(fill="x", padx=16)

        sep()
        sec("PARAMETERS")
        self.input_frame = tk.Frame(parent, bg=BG_PANEL)
        self.input_frame.pack(fill="x", padx=16, pady=4)
        self.entries: dict[str, tk.Entry] = {}

        sep()
        sec("MATH FORMULA")
        self.formula_card = tk.Frame(parent, bg=BG_CARD, padx=10, pady=8)
        self.formula_card.pack(fill="x", padx=16, pady=(0, 4))
        self.formula_lbl = tk.Label(self.formula_card, text="",
                                    font=FONT_MONO, bg=BG_CARD,
                                    fg=TEXT_MAIN, justify="left", anchor="w")
        self.formula_lbl.pack(fill="x")

        sep()

        # Marker toggle
        self.show_markers = tk.BooleanVar(value=True)
        mk_row = tk.Frame(parent, bg=BG_PANEL)
        mk_row.pack(fill="x", padx=16, pady=(0, 4))
        tk.Checkbutton(mk_row, text=" Tampilkan marker titik",
                       variable=self.show_markers,
                       font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_MAIN,
                       selectcolor=BG_CARD, activebackground=BG_PANEL,
                       activeforeground=TEXT_MAIN, bd=0,
                       command=self._refresh_markers
                       ).pack(anchor="w")

        # Marker size slider
        slider_row = tk.Frame(parent, bg=BG_PANEL)
        slider_row.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(slider_row, text="Ukuran marker:",
                 font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM
                 ).pack(side="left")
        self.marker_size = tk.IntVar(value=5)
        tk.Scale(slider_row, variable=self.marker_size,
                 from_=2, to=12, orient="horizontal",
                 bg=BG_PANEL, fg=TEXT_DIM, troughcolor=BG_CARD,
                 highlightthickness=0, bd=0, showvalue=True,
                 font=FONT_SMALL, length=100,
                 command=lambda _: self._refresh_markers()
                 ).pack(side="right")

        sep()

        self.gen_btn = tk.Button(
            parent, text="▶  Generate Curve",
            font=FONT_BUTTON, bg=ACCENT, fg="white",
            activebackground=ACCENT_LT, activeforeground="white",
            relief="flat", bd=0, cursor="hand2",
            command=self.generate, pady=10,
        )
        self.gen_btn.pack(fill="x", padx=16, pady=4)

        tk.Button(parent, text="✕  Clear",
                  font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM,
                  activebackground=BG_CARD, activeforeground=TEXT_MAIN,
                  relief="flat", bd=0, cursor="hand2",
                  command=self._clear, pady=6,
                  ).pack(fill="x", padx=16)

        self.status_var = tk.StringVar(value="Siap — pilih kurva lalu klik Generate.")
        self.status_lbl = tk.Label(parent, textvariable=self.status_var,
                                   font=FONT_SMALL, bg=BG_PANEL, fg=SUCCESS,
                                   wraplength=240, justify="left")
        self.status_lbl.pack(anchor="w", padx=16, pady=(10, 0))

    # ── Right area ───────────────────────────────────────────────
    def _build_right(self, parent):
        gcrd = tk.Frame(parent, bg=BG_CARD)
        gcrd.pack(fill="both", expand=True, pady=(0, 10))

        ghead = tk.Frame(gcrd, bg=BG_CARD)
        ghead.pack(fill="x", padx=12, pady=(8, 0))
        tk.Label(ghead, text="Graph Preview",
                 font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=ACCENT_LT
                 ).pack(side="left")
        self.coord_lbl = tk.Label(ghead, text="X: —  Y: —",
                                  font=FONT_MONO, bg=BG_CARD, fg=TEXT_DIM)
        self.coord_lbl.pack(side="right")

        self.fig, self.ax = plt.subplots(figsize=(5, 3.5))
        self.fig.patch.set_facecolor(BG_CARD)
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=gcrd)
        self.canvas.get_tk_widget().configure(bg=BG_CARD, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        # Table
        tcrd = tk.Frame(parent, bg=BG_CARD)
        tcrd.pack(fill="x")
        tk.Label(tcrd, text="Coordinate Table  (max 100 sample points)",
                 font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=ACCENT_LT
                 ).pack(anchor="w", padx=12, pady=(8, 4))

        tf = tk.Frame(tcrd, bg=BG_CARD)
        tf.pack(fill="x", padx=8, pady=(0, 8))

        self.table = ttk.Treeview(tf, columns=("No","X","Y"),
                                   show="headings", height=6)
        for col, w in [("No",50),("X",160),("Y",160)]:
            self.table.heading(col, text=col)
            self.table.column(col, width=w, anchor="center")
        vsb = ttk.Scrollbar(tf, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=vsb.set)
        self.table.pack(side="left", fill="x", expand=True)
        vsb.pack(side="right", fill="y")

    # ── Axes styling ─────────────────────────────────────────────
    def _style_axes(self):
        ax = self.ax
        ax.set_facecolor(BG_DARK)
        ax.tick_params(colors=TEXT_DIM, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.6, linestyle="--", alpha=0.7)
        self.fig.tight_layout(pad=1.2)

    # ── Curve change ─────────────────────────────────────────────
    def _on_curve_change(self):
        curve = self.curve_var.get()
        color = CURVE_COLORS.get(curve, ACCENT_LT)
        icon  = CURVE_ICONS.get(curve, "")

        self.badge_lbl.config(text=f"{icon}  {curve}", fg=color)
        self.formula_lbl.config(text=CURVE_FORMULAS.get(curve, ""), fg=color)

        for w in self.input_frame.winfo_children():
            w.destroy()
        self.entries.clear()

        for i, (label, key, default) in enumerate(CURVE_FIELDS[curve]):
            tk.Label(self.input_frame, text=label,
                     font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM, anchor="w"
                     ).grid(row=i, column=0, sticky="w", pady=3)
            ent = tk.Entry(self.input_frame,
                           font=FONT_MONO, bg=BG_CARD, fg=TEXT_MAIN,
                           insertbackground=ACCENT_LT,
                           relief="flat", bd=0,
                           highlightthickness=1,
                           highlightbackground=BORDER,
                           highlightcolor=ACCENT,
                           width=12)
            ent.insert(0, default)
            ent.grid(row=i, column=1, sticky="ew", padx=(8, 0), pady=3)
            self.entries[key] = ent

        self.input_frame.columnconfigure(1, weight=1)
        self._set_status("Siap — masukkan parameter lalu klik Generate.")

    # ── Mouse tracker ────────────────────────────────────────────
    def _on_mouse_move(self, event):
        if event.inaxes:
            self.coord_lbl.config(text=f"X: {event.xdata:.3f}  Y: {event.ydata:.3f}")
        else:
            self.coord_lbl.config(text="X: —  Y: —")

    # ── Generate ─────────────────────────────────────────────────
    def generate(self):
        curve  = self.curve_var.get()
        params = {}
        try:
            for _, key, _ in CURVE_FIELDS[curve]:
                v = self.entries[key].get().strip()
                if not v:
                    raise ValueError(f"Field '{key}' tidak boleh kosong.")
                params[key] = float(v)
        except ValueError as e:
            self._set_status(f"⚠  {e}", error=True); return

        try:
            branches = compute_curve(curve, params)
        except Exception as e:
            self._set_status(f"⚠  {e}", error=True); return

        # ── store for refresh
        self._last_branches = branches
        self._last_curve    = curve

        self._draw(branches, curve)
        self._fill_table(branches)

    # ── Draw (curve + markers) ───────────────────────────────────
    def _draw(self, branches, curve):
        color = CURVE_COLORS.get(curve, ACCENT_LT)
        ms    = self.marker_size.get()
        show  = self.show_markers.get()

        self.ax.clear()
        self._style_axes()

        for bi, (x, y) in enumerate(branches):
            # ── kurva utama
            self.ax.plot(x, y, color=color, linewidth=2,
                         label=curve if bi == 0 else None,
                         zorder=2)

            # ── marker titik
            if show:
                mx, my = sample_markers(x, y, MARKER_COUNT)
                self.ax.scatter(mx, my,
                                s=ms**2,          # luas marker
                                color="white",
                                edgecolors=color,
                                linewidths=1.2,
                                zorder=3)

        self.ax.set_title(f"Parametric {curve}", color=TEXT_MAIN,
                          fontsize=11, pad=8)
        self.ax.set_aspect("equal", adjustable="datalim")

        # Formula annotation di pojok grafik
        formula_lines = CURVE_FORMULAS[curve].strip().split("\n")
        param_line = formula_lines[-1].strip()   # mis: "θ ∈ [0, 2π]"
        eq_x = [l for l in formula_lines if "x(" in l or "x =" in l]
        eq_y = [l for l in formula_lines if "y(" in l or "y =" in l]
        annot = ""
        if eq_x: annot += eq_x[0].strip() + "\n"
        if eq_y: annot += eq_y[0].strip() + "\n"
        annot += param_line
        self.ax.annotate(annot,
                         xy=(0.01, 0.03), xycoords="axes fraction",
                         fontsize=7.5, color=color, fontfamily="monospace",
                         bbox=dict(boxstyle="round,pad=0.35", fc=BG_PANEL,
                                   ec=color, alpha=0.85, lw=0.8))

        self.fig.tight_layout(pad=1.2)
        self.canvas.draw()

    # ── Refresh markers tanpa recompute ─────────────────────────
    def _refresh_markers(self):
        if hasattr(self, "_last_branches"):
            self._draw(self._last_branches, self._last_curve)

    # ── Fill table ───────────────────────────────────────────────
    def _fill_table(self, branches):
        self.table.delete(*self.table.get_children())
        x0, y0 = branches[0]

        if len(branches) > 1:
            # Hyperbola: 50 dari masing-masing cabang
            half = 50
            idx  = np.linspace(0, len(x0)-1, half, dtype=int)
            rows = [(x0[i], y0[i]) for i in idx]
            x1, y1 = branches[1]
            rows += [(x1[i], y1[i]) for i in idx]
        else:
            limit = min(len(x0), 100)
            idx   = np.linspace(0, len(x0)-1, limit, dtype=int)
            rows  = [(x0[i], y0[i]) for i in idx]

        for i, (xv, yv) in enumerate(rows):
            tag = "odd" if i % 2 else "even"
            self.table.insert("", "end", values=(i+1, f"{xv:.4f}", f"{yv:.4f}"),
                              tags=(tag,))

        self.table.tag_configure("odd",  background=BG_DARK)
        self.table.tag_configure("even", background=BG_CARD)
        self._set_status(f"✓  {self._last_curve} — {len(rows)} titik dimuat.")

    # ── Clear ────────────────────────────────────────────────────
    def _clear(self):
        self.table.delete(*self.table.get_children())
        self.ax.clear()
        self._style_axes()
        self.canvas.draw()
        if hasattr(self, "_last_branches"):
            del self._last_branches
        self._set_status("Grafik dan tabel dibersihkan.")

    # ── Status ───────────────────────────────────────────────────
    def _set_status(self, msg: str, error: bool = False):
        self.status_var.set(msg)
        self.status_lbl.config(fg=ERROR if error else SUCCESS)

    def destroy(self):
        plt.close(self.fig)
        super().destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = ConicApp()
    app.mainloop()