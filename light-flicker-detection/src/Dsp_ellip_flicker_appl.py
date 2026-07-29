# =============================================================================
# DSP Project – Light Flicker Detection  |  Project 6  |  Task 4 (Definitive)
# Dsp_final.py
#
# 7-Chart Layout (3 top + 2 mid + 2 bot):
#   ax1  Top-Left    │ Raw Input Signal (Time Domain)        [DC-removed, Cyan]
#   ax2  Top-Centre  │ Filtered Output Signal (Time Domain)  [Lime Green]
#   ax3  Top-Right   │ Z-Plane (Poles × / Zeros ○)
#   ax4  Mid-Left    │ Input Spectrogram  (NFFT=128, noverlap=96, cmap='magma')
#   ax5  Mid-Right   │ Filtered Spectrogram  (shows filter effect)
#   ax6  Bot-Left    │ BONUS – Wavelet Scalogram (CWT Morlet)
#   ax7  Bot-Right   │ Filter Frequency Response (Magnitude dB, cutoff line)
#
# Key Task-4 Requirements:
#   • fs = 500 Hz strictly; time = np.linspace(0, N/500, N)
#   • Variable filter order: UI redraws coefficient boxes on Order change
#   • b has Order+1 coefficients; a has Order+1 (a[0] fixed = 1)
#   • Manual coefficient editing + Apply → updates Z-plane & filtered output
#   • DC removal: sig = raw − mean(raw) for all charts
#   • Stability: any |pole| ≥ 1 → RED status bar "SYSTEM UNSTABLE"
#   • Status bar: Detected Flicker Freq (FFT) + Flicker Index
#   • High-end dark theme: BG=#0b0d14, accent=#00d4ff
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
from scipy.signal import ellip, lfilter, tf2zpk, freqz
# ── Configuration ─────────────────────────────────────────────────────────────
FOLDER_PATH  = "."
SIGNAL_FILES = [f"signal_{i}.csv" for i in range(1, 11)]
SIGNAL_NAMES = [
    "1 – 50 Hz Sine Flicker",
    "2 – 60 Hz Sine Flicker",
    "3 – 100 Hz Harmonic Flicker",
    "4 – 120 Hz Harmonic Flicker",
    "5 – 200 Hz PWM LED Dimmer",
    "6 – 5 Hz Slow Drift Flicker",
    "7 – 50 Hz Flicker + Noise",
    "8 – AM Modulated 50 Hz Flicker",
    "9 – Random Pulse Flicker",
    "10 – 50 Hz + 150 Hz Harmonics",
]
FS      = 500           # Strictly 500 Hz – project specification
NYQUIST = FS / 2.0      # 250 Hz
# Wavelet: 60 log-spaced frequencies, 5 Hz → 240 Hz (Morlet w0 = 5)
_W0            = 5.0
_DT            = 1.0 / FS
WAVELET_FREQS  = np.logspace(np.log10(5), np.log10(240), 60)
WAVELET_SCALES = _W0 / (2.0 * np.pi * WAVELET_FREQS * _DT)
# ── Colour palette ────────────────────────────────────────────────────────────
BG   = "#0b0d14"
CARD = "#131620"
ACC  = "#00d4ff"
GRN  = "#00e5a0"
ORG  = "#ff9800"
FG   = "#e8eaf6"
DIM  = "#5c6a8a"
RED  = "#ff3030"
YEL  = "#ffd740"
PURP = "#b388ff"
PINK = "#ff6eb4"
# ── DSP helpers ───────────────────────────────────────────────────────────────
def load_signal(index: int) -> np.ndarray:
    path = os.path.join(FOLDER_PATH, SIGNAL_FILES[index])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found.\n"
            "Run signals.py to generate the CSV files first.\n"
            f"Expected directory: {os.path.abspath(FOLDER_PATH)}"
        )
    df = pd.read_csv(path)
    return df["value"].values
def make_time_axis(data: np.ndarray) -> np.ndarray:
    """Time axis: always N/500 seconds regardless of N."""
    return np.linspace(0, len(data) / FS, len(data))
def design_elliptic(cutoff_hz: float, order: int):
    """Return (b, a) for an IIR Elliptic Lowpass filter of given order."""
    rp_db = 1.0      # passband ripple in dB
    rs_db = 40.0     # stopband attenuation in dB
    wn = float(np.clip(cutoff_hz / NYQUIST, 1e-4, 0.9999))
    return ellip(order, rp_db, rs_db, wn, btype="low", analog=False)
def detect_dominant_freq(signal: np.ndarray) -> float:
    mag   = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / FS)
    mag[0] = 0.0  # suppress DC
    return float(round(freqs[np.argmax(mag)], 1))
def calc_flicker_index(signal: np.ndarray) -> float:
    mx, mn = signal.max(), signal.min()
    denom  = abs(mx) + abs(mn)
    return float((mx - mn) / denom) if denom > 1e-12 else float("nan")
def _morlet_kernel(M: int, s: float) -> np.ndarray:
    """Inline complex Morlet kernel — works across all scipy versions."""
    x = (np.arange(M) - (M - 1) / 2.0) / s
    return np.exp(1j * _W0 * x) * np.exp(-0.5 * x ** 2) / np.sqrt(s)
def compute_cwt_scalogram(signal: np.ndarray) -> np.ndarray:
    """CWT power scalogram via convolution with complex Morlet wavelets. 
    Returns array shape (n_freqs, n_samples) where row 0 = WAVELET_FREQS[0]
    (lowest frequency, ~5 Hz) and row -1 = WAVELET_FREQS[-1] (highest, ~240 Hz).
    WAVELET_SCALES are ordered high-freq→low-freq (large scale = low freq),
    so we iterate by index and return in WAVELET_FREQS order (low→high).
    """
    n = len(signal)
    # Reorder: iterate scales from highest freq (smallest scale) to lowest
    # so that power[k] always corresponds to WAVELET_FREQS[k]
    power = np.zeros((len(WAVELET_SCALES), n), dtype=float)
    for k, (scale, freq) in enumerate(zip(WAVELET_SCALES, WAVELET_FREQS)):
        M = min(int(10 * scale), n)
        if M < 3:
            continue
        kernel = _morlet_kernel(M, scale)
        coeff  = np.convolve(signal, np.conj(kernel[::-1]), mode="same")
        power[k] = np.abs(coeff) ** 2
    return power
# ── Application ───────────────────────────────────────────────────────────────
class FlickerApp:
    # Maximum filter order the coefficient editor will handle
    MAX_ORDER = 12
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(
            "Light Flicker Detection – DSP Project 6  |  Task 4 (Definitive)"
        )
        self.root.configure(bg=BG)
        self.root.resizable(True, True)
        # State
        self.signal_var  = tk.StringVar(value=SIGNAL_NAMES[0])
        self.cutoff_var  = tk.StringVar(value="100")
        self.order_var   = tk.StringVar(value="2")
        self._last_order = 2
        # Coefficient StringVar pools (MAX_ORDER+1 each)
        self.b_vars = [tk.StringVar(value="0.0") for _ in range(self.MAX_ORDER + 1)]
        self.a_vars = [tk.StringVar(value="0.0") for _ in range(self.MAX_ORDER + 1)]
        # Colorbar axis reference — persisted so we can reuse it
        self._cax_wavelet = None
        self._build_ui()
        self._generate_then_apply()
    # ─────────────────────────────────────────────────────────────────────────
    # UI helpers
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _lbl(parent, text, fg=None, bg=None, font_extra=""):
        fg = fg or DIM
        bg = bg or CARD
        return tk.Label(
            parent, text=text, bg=bg, fg=fg,
            font=("Courier New", 8, font_extra) if font_extra else ("Courier New", 8)
        )
    @staticmethod
    def _ent(parent, var, w=11, fg=FG):
        return tk.Entry(
            parent, textvariable=var, width=w,
            bg="#1c2030", fg=fg, insertbackground=ACC,
            relief="flat", font=("Courier New", 8), bd=3
        )
    def _style_ax(self, ax, grid: bool = True):
        ax.cla()
        ax.set_facecolor("#0f1220")
        for sp in ax.spines.values():
            sp.set_color("#252a3d")
        ax.tick_params(colors=DIM, labelsize=6)
        if grid:
            ax.grid(True, color="#1b1f30", linewidth=0.4, linestyle="--")
    # ─────────────────────────────────────────────────────────────────────────
    # Dynamic coefficient editor
    # ─────────────────────────────────────────────────────────────────────────
    def _rebuild_coeff_editor(self, order: int):
        for widget in self.coeff_frame.winfo_children():
            widget.destroy()
        n = order + 1
        COLS_PER_ROW = 7
        # ── b[ ] Section ──
        self._lbl(self.coeff_frame, "b[ ] :", fg=ACC, font_extra="bold"
                  ).grid(row=0, column=0, sticky="nw", padx=(0, 10), pady=5)
        bf = tk.Frame(self.coeff_frame, bg=CARD)
        bf.grid(row=0, column=1, sticky="w")
        for i in range(n):
            r, c = divmod(i, COLS_PER_ROW)
            unit = tk.Frame(bf, bg=CARD)
            unit.grid(row=r, column=c, padx=2, pady=2)
            self._lbl(unit, f"b{i}", fg=DIM).pack(side="left")
            self._ent(unit, self.b_vars[i], w=10, fg=GRN).pack(side="left")
        # ── a[ ] Section ──
        start_row_a = (n // COLS_PER_ROW) + 1
        self._lbl(self.coeff_frame, "a[ ] :", fg=ORG, font_extra="bold"
                  ).grid(row=start_row_a, column=0, sticky="nw", padx=(0, 10), pady=5)
        af = tk.Frame(self.coeff_frame, bg=CARD)
        af.grid(row=start_row_a, column=1, sticky="w")
        unit0 = tk.Frame(af, bg=CARD)
        unit0.grid(row=0, column=0, padx=2, pady=2)
        self._lbl(unit0, "a0", fg=DIM).pack(side="left")
        tk.Label(unit0, text="1.0 [fix]", font=("Courier New", 8, "bold"),
                 bg="#181d2e", fg=YEL, padx=3).pack(side="left")
        for i in range(1, n):
            r, c = divmod(i, COLS_PER_ROW)
            unit = tk.Frame(af, bg=CARD)
            unit.grid(row=r, column=c, padx=2, pady=2)
            self._lbl(unit, f"a{i}", fg=DIM).pack(side="left")
            self._ent(unit, self.a_vars[i], w=10, fg=ORG).pack(side="left")
        self._last_order = order
    # ─────────────────────────────────────────────────────────────────────────
    # Full UI construction
    # ─────────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Title bar ─────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=BG)
        hdr.pack(fill="x", padx=16, pady=(10, 2))
        tk.Label(
            hdr, text="⚡  Light Flicker Detection  –  DSP Diagnostic Dashboard  [Task 4]",
            font=("Courier New", 12, "bold"), bg=BG, fg=ACC
        ).pack(side="left")
        tk.Label(
            hdr,
            text="fs = 500 Hz  |  Variable-Order IIR Elliptic LP  |  7 Charts  |  CWT Morlet Bonus",
            font=("Courier New", 8), bg=BG, fg=DIM
        ).pack(side="right", pady=3)
        # ── Row 1: signal + filter params ─────────────────────────────────────
        r1 = tk.Frame(self.root, bg=CARD, padx=10, pady=7)
        r1.pack(fill="x", padx=16, pady=(3, 1))
        c = 0
        self._lbl(r1, "Signal:").grid(row=0, column=c, sticky="w", padx=(0,3)); c+=1
        ttk.Combobox(
            r1, textvariable=self.signal_var, values=SIGNAL_NAMES,
            state="readonly", width=28, font=("Courier New", 8)
        ).grid(row=0, column=c, padx=(0,12)); c+=1
        self._lbl(r1, "Filter:").grid(row=0, column=c, sticky="w", padx=(0,3)); c+=1
        tk.Label(
            r1, text="Elliptic LP (IIR)",
            font=("Courier New", 8, "bold"), bg=CARD, fg=GRN
        ).grid(row=0, column=c, padx=(0,12)); c+=1
        self._lbl(r1, "Cutoff (Hz):").grid(row=0, column=c, sticky="w", padx=(0,3)); c+=1
        self._ent(r1, self.cutoff_var, w=7).grid(row=0, column=c, padx=(0,12)); c+=1
        self._lbl(r1, "Order:").grid(row=0, column=c, sticky="w", padx=(0,3)); c+=1
        self._ent(r1, self.order_var, w=4).grid(row=0, column=c, padx=(0,12)); c+=1
        tk.Button(
            r1, text=" Generate Coefficients ",
            command=self._generate_then_apply,
            bg="#1e3a7a", fg=ACC, activebackground="#2a4fa0",
            font=("Courier New", 8, "bold"), relief="flat",
            cursor="hand2", padx=6, pady=4
        ).grid(row=0, column=c, padx=(0,6)); c+=1
        tk.Button(
            r1, text="Reset",
            command=self._generate_then_apply,
            bg="#222636", fg=DIM, activebackground="#2e3348",
            font=("Courier New", 8), relief="flat",
            cursor="hand2", padx=5, pady=4
        ).grid(row=0, column=c)
        # ── Row 2: dynamic coefficient editor ─────────────────────────────────
        r2 = tk.Frame(self.root, bg=CARD, padx=10, pady=6)
        r2.pack(fill="x", padx=16, pady=(1, 3))
        self.coeff_frame = tk.Frame(r2, bg=CARD)
        self.coeff_frame.pack(side="left", fill="x", expand=True)
        tk.Button(
            r2, text="  Apply Coefficients  ",
            command=self._apply_coeffs,
            bg=ACC, fg="#000000", activebackground="#00bbdd",
            font=("Courier New", 8, "bold"), relief="flat",
            cursor="hand2", padx=8, pady=4
        ).pack(side="right", padx=(12, 0))
        # Initial coefficient editor (order=2)
        self._rebuild_coeff_editor(2)
        # ── 7-chart Matplotlib figure ─────────────────────────────────────────
        chart_wrap = tk.Frame(self.root, bg=BG)
        chart_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 3))
        self.fig = plt.figure(figsize=(14, 8.5), facecolor=BG)
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(
            3, 4,
            figure=self.fig,
            hspace=0.52, wspace=0.38,
            left=0.05, right=0.975,
            top=0.945, bottom=0.065
        )
        self.ax1 = self.fig.add_subplot(gs[0, 0:2])   # Raw signal
        self.ax2 = self.fig.add_subplot(gs[0, 2:4])   # Filtered signal
        self.ax3 = self.fig.add_subplot(gs[1, 0:2])   # Input spectrogram
        self.ax4 = self.fig.add_subplot(gs[1, 2:4])   # Filtered spectrogram
        self.ax5 = self.fig.add_subplot(gs[2, 0:1])   # Z-Plane
        self.ax6 = self.fig.add_subplot(gs[2, 1:3])   # Wavelet scalogram
        self.ax7 = self.fig.add_subplot(gs[2, 3:4])   # Freq response
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_wrap)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # ── Status bar ─────────────────────────────────────────────────────────
        self.status_var  = tk.StringVar(value="  Initialising …")
        self._status_lbl = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Courier New", 8, "bold"), bg="#0d1018", fg=GRN,
            anchor="w", padx=12, pady=5
        )
        self._status_lbl.pack(fill="x", side="bottom")
    # ─────────────────────────────────────────────────────────────────────────
    # Actions
    # ─────────────────────────────────────────────────────────────────────────
    def _parse_order(self) -> int | None:
        try:
            order = int(self.order_var.get())
            if order < 1 or order > self.MAX_ORDER:
                raise ValueError
            return order
        except ValueError:
            messagebox.showerror(
                "Input Error",
                f"Filter Order must be an integer between 1 and {self.MAX_ORDER}."
            )
            return None
    def _parse_cutoff(self) -> float | None:
        try:
            cf = float(self.cutoff_var.get())
            if not (1.0 <= cf <= NYQUIST - 1.0):
                raise ValueError
            return cf
        except ValueError:
            messagebox.showerror(
                "Input Error",
                f"Cutoff must be a number between 1 and {int(NYQUIST - 1)} Hz."
            )
            return None
    def _generate_coeffs(self):
        order = self._parse_order()
        if order is None:
            return None, None
        cutoff = self._parse_cutoff()
        if cutoff is None:
            return None, None
        try:
            b, a = design_elliptic(cutoff, order)
        except Exception as exc:
            messagebox.showerror("Elliptic Filter Design Error", str(exc))
            return None, None
        if order != self._last_order:
            self._rebuild_coeff_editor(order)
        n = order + 1
        for i in range(n):
            self.b_vars[i].set(f"{b[i]:.10f}")
        self.a_vars[0].set("1.0000000000")
        for i in range(1, n):
            self.a_vars[i].set(f"{a[i]:.10f}")
        return b, a
    def _generate_then_apply(self):
        b, a = self._generate_coeffs()
        if b is not None:
            self._apply_coeffs(b_override=b, a_override=a)
    def _apply_coeffs(self, b_override=None, a_override=None):
        # ── 1. Resolve coefficients ───────────────────────────────────────────
        order = self._parse_order()
        if order is None:
            return
        n = order + 1
        if b_override is not None and a_override is not None:
            b = np.asarray(b_override, dtype=float)
            a = np.asarray(a_override, dtype=float)
        else:
            try:
                b = np.array([float(self.b_vars[i].get()) for i in range(n)])
                a = np.array(
                    [1.0] + [float(self.a_vars[i].get()) for i in range(1, n)]
                )
            except ValueError:
                messagebox.showerror(
                    "Coefficient Error",
                    "All coefficient fields must contain valid numbers."
                )
                return
        if b.size == 0 or a.size == 0:
            messagebox.showerror("Coefficient Error", "b or a array is empty.")
            return
        # ── 2. Load signal & time axis ────────────────────────────────────────
        sig_idx  = SIGNAL_NAMES.index(self.signal_var.get())
        sig_name = SIGNAL_NAMES[sig_idx]
        try:
            raw = load_signal(sig_idx)
        except FileNotFoundError as exc:
            messagebox.showerror("File Not Found", str(exc))
            return
        time = make_time_axis(raw)
        # ── 3. DC bias removal ────────────────────────────────────────────────
        sig = raw - np.mean(raw)
        # ── 4. IIR filter ─────────────────────────────────────────────────────
        filtered = lfilter(b, a, sig)
        # ── 5. Poles, zeros & stability ───────────────────────────────────────
        zeros, poles, _ = tf2zpk(b, a)
        is_stable = bool(np.all(np.abs(poles) < 1.0))
        # ── 6. Frequency response ─────────────────────────────────────────────
        w_hz, H = freqz(b, a, worN=2048, fs=FS)
        # ── 7. Detection metrics ──────────────────────────────────────────────
        dom_hz = detect_dominant_freq(filtered)
        fi     = calc_flicker_index(filtered)
        # ── 8. Wavelet scalogram ──────────────────────────────────────────────
        cwt_power = compute_cwt_scalogram(sig)
        # ── 9. Clear and restyle all axes ─────────────────────────────────────
        for ax in (self.ax1, self.ax2, self.ax3, self.ax4,
                   self.ax5, self.ax6, self.ax7):
            self._style_ax(ax, grid=True)
        t0, t1 = time[0], time[-1]
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 1 – Raw Input Signal (DC-removed, time domain)            ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self.ax1.plot(time, sig, color=ACC, linewidth=0.7, alpha=0.92)
        self.ax1.set_title("(1) Raw Input Signal  [DC removed]",
                            color=FG, fontsize=8, fontweight="bold", pad=4)
        self.ax1.set_xlabel("Time (s)", color=DIM, fontsize=7)
        self.ax1.set_ylabel("Amplitude", color=DIM, fontsize=7)
        self.ax1.set_xlim(t0, t1)
        self.ax1.text(
            0.99, 0.97, sig_name.split("–")[-1].strip(),
            transform=self.ax1.transAxes,
            ha="right", va="top", fontsize=5.5, color=DIM, style="italic"
        )
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 2 – Filtered Output Signal (time domain)                 ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self.ax2.plot(time, filtered, color=GRN, linewidth=0.7, alpha=0.92)
        self.ax2.set_title(
            f"(2) Filtered Output  [Elliptic LP, Order={order}]",
            color=FG, fontsize=8, fontweight="bold", pad=4
        )
        self.ax2.set_xlabel("Time (s)", color=DIM, fontsize=7)
        self.ax2.set_ylabel("Amplitude", color=DIM, fontsize=7)
        self.ax2.set_xlim(t0, t1)
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 3 – Input Spectrogram                                    ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self._style_ax(self.ax3, grid=False)
        self.ax3.specgram(
            sig, Fs=FS, NFFT=128, noverlap=96,
            cmap="magma", scale="dB"
        )
        self.ax3.set_title("(3) Input Spectrogram  [DC removed, dB]",
                            color=FG, fontsize=8, fontweight="bold", pad=4)
        self.ax3.set_xlabel("Time (s)", color=DIM, fontsize=7)
        self.ax3.set_ylabel("Freq (Hz)", color=DIM, fontsize=7)
        self.ax3.set_xlim(t0, t1)
        self.ax3.set_ylim(0, NYQUIST)
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 4 – Filtered Spectrogram (shows filter effect)           ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self._style_ax(self.ax4, grid=False)
        self.ax4.specgram(
            filtered, Fs=FS, NFFT=128, noverlap=96,
            cmap="magma", scale="dB"
        )
        self.ax4.set_title("(4) Filtered Spectrogram  [LP applied, dB]",
                            color=FG, fontsize=8, fontweight="bold", pad=4)
        self.ax4.set_xlabel("Time (s)", color=DIM, fontsize=7)
        self.ax4.set_ylabel("Freq (Hz)", color=DIM, fontsize=7)
        self.ax4.set_xlim(t0, t1)
        self.ax4.set_ylim(0, NYQUIST)
        try:
            cf = float(self.cutoff_var.get())
            self.ax4.axhline(cf, color=ACC, linewidth=0.8, linestyle="--",
                              alpha=0.75, label=f"Cutoff {cf:.0f} Hz")
            self.ax4.legend(fontsize=5.5, facecolor="#13162a",
                             edgecolor="#252a3d", labelcolor=FG, loc="upper right")
        except ValueError:
            pass
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 5 – Z-Plane                                              ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self._style_ax(self.ax5, grid=True)
        self.ax5.add_patch(
            Circle((0, 0), 1.0, color="#3d4565",
                   fill=False, linewidth=1.0, linestyle="--")
        )
        self.ax5.axhline(0, color="#252a3d", linewidth=0.6)
        self.ax5.axvline(0, color="#252a3d", linewidth=0.6)
        self.ax5.scatter(
            np.real(zeros), np.imag(zeros),
            marker="o", s=60, color=GRN,
            edgecolors="white", linewidths=0.5, zorder=6,
            label=f"Zeros ({len(zeros)})"
        )
        visible_poles = poles[np.abs(poles) < 1e6]
        if visible_poles.size:
            pole_col = RED if not is_stable else PURP
            self.ax5.scatter(
                np.real(visible_poles), np.imag(visible_poles),
                marker="x", s=65, color=pole_col,
                linewidths=1.8, zorder=6,
                label=f"Poles ({len(visible_poles)})"
            )
        self.ax5.set_title("(5) Z-Plane",
                            color=FG, fontsize=8, fontweight="bold", pad=4)
        self.ax5.set_xlabel("Real", color=DIM, fontsize=7)
        self.ax5.set_ylabel("Imaginary", color=DIM, fontsize=7)
        self.ax5.set_aspect("equal")
        self.ax5.set_xlim(-1.7, 1.7)
        self.ax5.set_ylim(-1.7, 1.7)
        self.ax5.legend(fontsize=5.5, facecolor="#13162a",
                         edgecolor="#252a3d", labelcolor=FG, loc="upper right")
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 6 – BONUS Wavelet Scalogram (CWT Morlet)  [FIXED v2]     ║
        # ║  Uses pcolormesh so each row is placed at its TRUE frequency.   ║
        # ║  imshow+extent was wrong because it linearly stretches log-     ║
        # ║  spaced rows → 100 Hz signal appeared at ~188 Hz on screen.     ║
        # ╚══════════════════════════════════════════════════════════════════╝
        self._style_ax(self.ax6, grid=False)
        fmin = float(WAVELET_FREQS[0])    # ≈ 5 Hz
        fmax = float(WAVELET_FREQS[-1])   # ≈ 240 Hz
        # Build coordinate grids for pcolormesh:
        #   X: time axis (N+1 edges from t0→t1)
        #   Y: frequency edges derived from WAVELET_FREQS (60 centres → 61 edges)
        time_edges = np.linspace(t0, t1, cwt_power.shape[1] + 1)
        # Compute bin edges by midpoint between adjacent log-spaced centres
        freq_centres = WAVELET_FREQS                          # shape (60,)
        freq_edges   = np.concatenate([
            [freq_centres[0]  - (freq_centres[1]  - freq_centres[0])  / 2],
            (freq_centres[:-1] + freq_centres[1:]) / 2,
            [freq_centres[-1] + (freq_centres[-1] - freq_centres[-2]) / 2],
        ])                                                    # shape (61,)
        # pcolormesh: rows of cwt_power[k] are plotted at Y = freq_centres[k]
        img = self.ax6.pcolormesh(
            time_edges,
            freq_edges,
            cwt_power,          # shape (60, N) — row k → freq_centres[k]
            cmap="viridis",
            vmin=0,
            vmax=12,
            shading="flat",
        )
        # ── Colorbar: reuse axes to prevent shrinking on regenerate ───────────
        if self._cax_wavelet is not None:
            self._cax_wavelet.cla()
            self.fig.colorbar(img, cax=self._cax_wavelet)
            self._cax_wavelet.tick_params(labelsize=5, colors=DIM)
            self._cax_wavelet.set_ylabel("Power", color=DIM, fontsize=6)
        else:
            cb = self.fig.colorbar(img, ax=self.ax6, pad=0.02, fraction=0.022)
            self._cax_wavelet = cb.ax
            self._cax_wavelet.tick_params(labelsize=5, colors=DIM)
            cb.set_label("Power", color=DIM, fontsize=6)
        self.ax6.set_title("(6) BONUS: Wavelet Scalogram  [CWT Morlet]",
                            color=YEL, fontsize=8, fontweight="bold", pad=4)
        self.ax6.set_xlabel("Time (s)", color=DIM, fontsize=7)
        self.ax6.set_ylabel("Freq (Hz)", color=DIM, fontsize=7)
        self.ax6.set_xlim(t0, t1)
        self.ax6.set_ylim(fmin, fmax)
        # ╔══════════════════════════════════════════════════════════════════╗
        # ║  Chart 7 – Filter Frequency Response (dB Magnitude)             ║
        # ╚══════════════════════════════════════════════════════════════════╝
        mag_db = 20.0 * np.log10(np.abs(H) + 1e-12)
        self.ax7.plot(w_hz, mag_db, color=ORG, linewidth=1.0)
        try:
            cf = float(self.cutoff_var.get())
            self.ax7.axvline(cf, color=ACC, linewidth=0.9, linestyle="--",
                              alpha=0.85, label=f"Cutoff {cf:.0f} Hz")
        except ValueError:
            pass
        self.ax7.axhline(-3, color=DIM, linewidth=0.7, linestyle=":",
                          alpha=0.7, label="−3 dB")
        self.ax7.set_title("(7) Frequency Response",
                            color=FG, fontsize=8, fontweight="bold", pad=4)
        self.ax7.set_xlabel("Freq (Hz)", color=DIM, fontsize=7)
        self.ax7.set_ylabel("Magnitude (dB)", color=DIM, fontsize=7)
        self.ax7.set_ylim(-90, 5)
        self.ax7.set_xlim(0, NYQUIST)
        self.ax7.legend(fontsize=5.5, facecolor="#13162a",
                         edgecolor="#252a3d", labelcolor=FG)

        self.canvas.draw()
        # ── Status bar ────────────────────────────────────────────────────────
        fi_str = f"{fi:.4f}" if not np.isnan(fi) else "N/A"
        if is_stable:
            txt = (
                f"  ✔  STABLE   |   "
                f"Order: {order}   |   "
                f"Cutoff: {self.cutoff_var.get()} Hz   |   "
                f"Detected Flicker Freq: {dom_hz} Hz   |   "
                f"Flicker Index: {fi_str}   |   "
                f"Signal: {sig_name}"
            )
            self._status_lbl.config(bg="#0d1018", fg=GRN)
        else:
            txt = (
                f"  ✖  SYSTEM UNSTABLE – POLES OUTSIDE UNIT CIRCLE   |   "
                f"Order: {order}   |   "
                f"Flicker Freq: {dom_hz} Hz   |   "
                f"Flicker Index: {fi_str}   |   "
                f"Signal: {sig_name}"
            )
            self._status_lbl.config(bg=RED, fg="#ffffff")
        self.status_var.set(txt)

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1500x920")
    FlickerApp(root)
    root.mainloop()