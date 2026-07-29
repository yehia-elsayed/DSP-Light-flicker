# Light Flicker Detection System

IIR Elliptic filtering, time-frequency, and wavelet analysis of light-intensity signals, referenced against IEEE Std 1789-2015 flicker risk criteria. Built as a DSP coursework project.

## Overview

Light flicker — periodic or intermittent variation in light intensity from mains-driven or PWM-dimmed sources — can produce measurable adverse effects (headaches, eye strain, and in sensitive individuals, seizures) at certain frequency and modulation-depth combinations. IEEE Std 1789-2015 defines risk zones for this based on percent flicker and frequency.

This project simulates an LDR-sampled light signal at 500 Hz, applies a configurable-order IIR Elliptic lowpass filter, and analyzes the flicker content through FFT, spectrogram, and continuous wavelet transform (CWT), all visualized in an interactive Tkinter dashboard.

## Features

- 7-chart real-time dashboard: raw signal, filtered signal, input/filtered spectrograms, Z-plane pole-zero map, CWT wavelet scalogram, and filter frequency response
- Variable filter order (1–12) with dynamic coefficient input fields
- Manual b/a coefficient editing — live update of Z-plane and filtered output on Apply
- Stability check: flags "SYSTEM UNSTABLE" if any pole magnitude ≥ 1
- Dominant flicker frequency detection via FFT
- Flicker index calculation
- CWT scalogram computed with a hand-implemented complex Morlet wavelet kernel (60 log-spaced frequencies, 5–240 Hz) via direct convolution — not `scipy.signal.cwt`
- 10 synthetic test signals covering mains flicker (50/60 Hz), harmonics, PWM dimming, slow drift, noise, amplitude modulation, and random pulse faults

## How it works

1. **Signal generation** — `signals.py` produces 10 synthetic 1-second signals at fs = 500 Hz representing common light-flicker sources (mains frequency, harmonics, PWM dimming, faults).
2. **Filtering** — an IIR Elliptic lowpass (`scipy.signal.ellip`) is designed with configurable order, 1 dB passband ripple, 40 dB stopband attenuation, and a user-set cutoff.
3. **Stability / structure** — poles and zeros are extracted (`tf2zpk`) and plotted on the z-plane; any pole outside the unit circle flags instability.
4. **Frequency-domain analysis** — dominant flicker frequency via FFT, magnitude spectrograms (STFT, NFFT=128) before and after filtering.
5. **Time-frequency localization** — a custom complex Morlet CWT gives a scalogram showing how flicker frequency content evolves over time, useful for non-stationary flicker that STFT resolution can miss.
6. **Metrics** — flicker index computed as `(max - min) / (max + min)` of the signal, consistent with the general form used in IEEE 1789-2015 risk assessment.

## Project structure

```
light-flicker-detection/
├── src/
│   ├── signals.py             # generates the 10 test signal CSVs
│   ├── flicker_dashboard.py   # main Tkinter dashboard application
|   └── signal_1.csv ... signal_10.csv
├── data/
│   └── signal_1.csv ... signal_10.csv
├── docs/
│   └── screenshots/
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/yehia-elsayed/light-flicker-detection.git
cd light-flicker-detection
pip install -r requirements.txt
```

## Usage

```bash
# (optional) regenerate the CSVs — signals.py writes to the current directory,
# so it must be run from data/, not src/
cd data
python ../src/signals.py

# launch the dashboard
cd ../src
python flicker_dashboard.py
```

Select a signal from the dropdown, set filter order and cutoff frequency, and click Apply. Coefficients can also be edited directly for manual filter experimentation.

## Standards reference

IEEE Std 1789-2015, *IEEE Recommended Practices for Modulating Current in High-Brightness LEDs for Mitigating Health Risks to Viewers*.

