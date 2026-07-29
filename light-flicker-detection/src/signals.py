import numpy as np
import csv

# =====================================================
# DSP Project – Light Flicker Detection
# signals.py  →  generates 10 signal CSV files
# fs = 500 Hz  (matches project spec)
# =====================================================

fs = 500                        # sample rate (Hz)
t  = np.arange(0, 1, 1/fs)     # 1 second of data

signals     = []
signal_names = []

# 1 – Pure 50 Hz flicker (mains frequency, Europe/Qatar)
signals.append(np.sin(2*np.pi*50*t))
signal_names.append("50Hz_Sine_Flicker")

# 2 – Pure 60 Hz flicker (mains frequency, US standard)
signals.append(np.sin(2*np.pi*60*t))
signal_names.append("60Hz_Sine_Flicker")

# 3 – 100 Hz flicker (2nd harmonic of 50 Hz mains – fluorescent lights)
signals.append(np.sin(2*np.pi*100*t))
signal_names.append("100Hz_Harmonic_Flicker")

# 4 – 120 Hz flicker (2nd harmonic of 60 Hz mains)
signals.append(np.sin(2*np.pi*120*t))
signal_names.append("120Hz_Harmonic_Flicker")

# 5 – LED PWM dimming at 200 Hz (common PWM dimmer frequency)
signals.append(0.5 + 0.5*np.sign(np.sin(2*np.pi*200*t)))
signal_names.append("200Hz_PWM_LED_Dimmer")

# 6 – Slow intensity drift (5 Hz) simulating faulty power supply
signals.append(0.5 + 0.5*np.sin(2*np.pi*5*t))
signal_names.append("5Hz_Slow_Drift_Flicker")

# 7 – Mixed 50 Hz + noise (realistic LDR signal in noisy environment)
noise = np.random.normal(0, 0.1, len(t))
signals.append(0.7*np.sin(2*np.pi*50*t) + 0.3*noise)
signal_names.append("50Hz_Flicker_with_Noise")

# 8 – Amplitude-modulated flicker (flickering lamp with varying brightness)
signals.append((1 + 0.4*np.sin(2*np.pi*3*t)) * np.sin(2*np.pi*50*t))
signal_names.append("AM_Modulated_50Hz_Flicker")

# 9 – Random pulse flicker (intermittent fault in light source)
pulse = (np.random.rand(len(t)) > 0.85).astype(float)
signals.append(pulse)
signal_names.append("Random_Pulse_Flicker")

# 10 – Multi-frequency flicker (50 Hz + 150 Hz harmonics)
signals.append(0.6*np.sin(2*np.pi*50*t) + 0.4*np.sin(2*np.pi*150*t))
signal_names.append("50Hz_plus_150Hz_Harmonics")

# ── Save each signal as a CSV ──────────────────────────────────────────────
for i, (s, name) in enumerate(zip(signals, signal_names)):
    filename = f"signal_{i+1}.csv"
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "value"])
        for ti, vi in zip(t, s):
            writer.writerow([round(ti, 6), round(float(vi), 6)])
    print(f"Saved: {filename}  ({name})")

print("\nAll 10 signal CSV files generated successfully!")
print("Signal descriptions:")
for i, name in enumerate(signal_names):
    print(f"  signal_{i+1}.csv  →  {name}")