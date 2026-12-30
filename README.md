# xiaozhi-aec

Lightweight, open-source **hybrid linear + Int8 neural Acoustic Echo Cancellation (AEC)** engine for **ESP32-S3 / ESP32-P4** and portable C++17 hosts.

Designed for compact smart speakers and AI voice assistants (such as [`xiaozhi-esp32`](https://github.com/78/xiaozhi-esp32)), `xiaozhi-aec` eliminates high-volume self-interruption at **80%–100% speaker volume**, preserves full **16 kHz wideband voice clarity** (`+0.00 dB` at `4–8 kHz`), and runs on a single ESP32-S3 core at **`16.8%` average CPU** (`1.05%` idle, `19.3%` peak continuous echo) using only **`37.5 KB` internal SRAM**.

---

## Highlights

- **Zero `esp-sr` dependency**: Depends only on [`espressif/dl_fft`](https://components.espressif.com/components/espressif/dl_fft) on ESP-IDF, and builds with **zero external dependencies** on Linux / macOS / Windows via standard CMake.
- **Full 16 kHz Bandwidth**: Native 16 kHz processing (`256`-sample / `16 ms` hop, `512`-point Sqrt-Hann WOLA) with lossless unity-gain deep-idle passthrough (`+0.00 dB` at `4–8 kHz`, `corr = 0.9997`).
- **128 ms Two-Path PBFDKF + 58.4 KB Int8 Neural RES**: Combines a `128 ms` Kalman-adapted linear filter (`2x` typical 64 ms embedded tails) with a `59,801`-parameter causal GRU residual echo suppressor (`XiaozhiAecNet`) built to suppress compact-speaker nonlinear harmonic distortion.
- **Hand-Tuned ESP32-S3 PIE SIMD & L1-DCache Layout**: Fused 1-cycle `ee.vmulas.s8.accx.ld.ip` int8×int8 matrix-vector kernels, `16`-bit block-floating-point PIE real FFTs, and a `24.1 KB` interleaved main filter that stays resident inside ESP32-S3's `32 KB` L1 data cache.
- **Three Configurable Memory Modes**: Tune SRAM vs. PSRAM placement from **`37.5 KB` internal SRAM** (lean mode, recommended) up to **`133.9 KB` all-SRAM** (`13.4%` peak CPU, `0 KB` PSRAM).
- **Caller-Stack Safe**: All working buffers live inside the instance struct; `xz_aec_process()` uses `< 1.5 KB` of stack and runs cleanly inside standard FreeRTOS audio tasks.

---

## Architecture & How It Works

```mermaid
flowchart LR
    MIC["Mic 16 kHz PCM"] --> HPF["25 Hz DC-HPF\nClip & Overdrive Detector"]
    REF["Ref 16 kHz PCM"] --> HPF
    HPF --> IDLE{"Far-End Silent\n>= 0.8 s?"}
    IDLE -- "Yes (1.05% CPU)" --> BYPASS["Lossless Unity-Gain\nWOLA Passthrough"]
    IDLE -- "No" --> PBFDKF["Two-Path PBFDKF Linear Stage\n128 ms Kalman Main (8x16 ms)\n+ 64 ms Gated Shadow NLMS"]
    PBFDKF --> FEAT["Sqrt-Hann WOLA Analysis\n24 ERB Bands -> 128-dim Features\n(Incl. 2-8 kHz Cross-Band Ratios)"]
    FEAT --> NN["XiaozhiAecNet (58.4 KB Int8)\nLinear(128->64)+SiLU+2xGRU(64)+Linear(64->25)\nESP32-S3 PIE SIMD"]
    NN -- "z^-1 DT Step-Size Throttle" --> PBFDKF
    NN -- "24 Band Gains + 4-State DTD" --> SYNTH["Bin Interpolation + Fast CNI\nWOLA Synthesis -> 16 kHz PCM"]
```

### 1. Input Conditioning & Deep-Idle Bypass
- Both microphone and reference frames (`256` samples = `16 ms` @ `16 kHz`) pass through a lightweight `25 Hz` DC high-pass filter, ADC clipping detector (`clip_hangover`), and reference overdrive envelope tracker.
- When the far-end reference remains silent for `>= 50` consecutive frames (`0.8 s`, avoiding brief pauses between TTS sentences), `xiaozhi-aec` transitions into a **lossless unity-gain WOLA passthrough** (`1.05%` CPU on ESP32-S3, `+0.00 dB` across `4–8 kHz`) while keeping background noise PSD tracking active. As soon as far-end audio resumes, processing wakes immediately with zero hangover lag.

### 2. Two-Path PBFDKF Linear Front-End (`128 ms` Tail)
- **Main Filter (`8` partitions = `128 ms`)**: Partitioned-Block Frequency-Domain Kalman Filter (PBFDKF) with interleaved `{W.r, W.i, P}` tap storage (`24.1 KB`, fitting inside ESP32-S3's `32 KB` L1 data cache). Adaptation is automatically frozen on detected ADC clipping and throttled during double-talk via the neural stage's previous-frame near-end probability ($z^{-1}$ feedback).
- **Gated Shadow Filter (`4` partitions = `64 ms`)**: Fast-converging NLMS shadow filter that runs during initial convergence and echo-path changes, then gates off once the main filter converges to save CPU. Whenever the shadow filter outperforms the main filter, its weights are copied across.
- **Exact FFT Reduction**: Because `e = d - y_hat`, the WOLA microphone spectrum is recovered directly by linearity (`Dw = Ew + Yw`) without an extra forward FFT. Far-end reference spectra are stored compactly in SRAM as `int16` block-floating-point frames (`8 KB`).

### 3. 58.4 KB Int8 Neural Residual Echo Suppressor (`XiaozhiAecNet`)
- **128-dim Scale-Invariant Feature Vector**:
  - `24` ERB-spaced frequency bands × `5` per-band features: `log(E)`, residual-to-echo ratio `log(E / Y_tail)`, residual-to-ref ratio `log(E / X_tail)`, linear ERLE `log(D / E)`, and complex microphone-to-echo coherence `rho_dy`.
  - `8` global cross-band & hardware cues: low-band (`250–1800 Hz`) residual/echo/ref envelopes, **high-band (`2–8 kHz`) residual vs. low-band echo/ref excitation ratios** (specifically targeting compact-speaker harmonic breakup), speaker overdrive envelope, ADC clipping flag, and broadband residual SNR.
- **Compact Causal Network (`59,801` parameters)**:
  `Linear(128 -> 64) + SiLU -> GRU(64) [residual] -> GRU(64) [residual] -> Linear(64 -> 25)` predicting `24` ERB band gains and `1` near-end speech probability logit (driving the 4-state classifier: `SILENCE`, `NEAR_SPEECH`, `FAR_ECHO`, `DOUBLE_TALK`).
- **Embedded Inference Optimizations**:
  - Per-output-channel symmetric Int8 weights (`alignas(16)`), loaded into PSRAM or SRAM at initialization.
  - Fused 1-cycle ESP32-S3 PIE SIMD `ee.vmulas.s8.accx.ld.ip` kernels keeping input activations resident in `q0..q5` registers with zero reloads.
  - 256-entry `sigmoid`/`tanh` lookup tables, fast IEEE-754 `log10f`/`rsqrtf`, 64-entry LUT comfort noise injection (CNI), and `16`-bit block-floating-point `dl_rfft_s16_hp_run` / `dl_irfft_s16_hp_run` transforms with overflow-safe headroom scaling.

---

## Training Pipeline (`v3` Pretrained Weights)

The shipped `v3` weights (`src/xz_aec_weights.h`) were trained with PyTorch using the pipeline in [`training/`](training/README.md):

1. **Multi-Corpus Mixing (`16,000 × 6 s` clips = `26.7 h`)**: Clean far-end and near-end speech sampled from **LibriSpeech** (`train-clean-100` + `train-clean-360`), **AISHELL-1**, **AISHELL-3**, **AliMeeting** (near-field speech & far-field ambient noise), and real ESP32 microphone recordings.
2. **Acoustic & Compact-Speaker Nonlinear Simulation**:
   - `400` synthetic Shoebox RIRs plus parametric tails covering `0–200 ms` acoustic delays (`RT60 = 30–420 ms`), with mid-clip echo-path changes in `25%` of clips.
   - Multi-mode small-speaker distortion simulator modeling `tanh` soft overdrive, quadratic harmonics, PA clipping, enclosure resonance, and **cross-band `200–1500 Hz -> 2–7 kHz` diaphragm breakup**.
   - Mixed with real device hardware echo captures (`18%` of clips, strictly disjoint from evaluation captures) across `-16 dB` to `+14 dB` signal-to-echo ratios (SER).
3. **Matched Front-End Features & Multi-Objective Loss**: Every training clip runs through the exact Python reference Two-Path PBFDKF (`training/xz_linear_fe.py`) before training `XiaozhiAecNet` for `85` epochs (AdamW + cosine schedule, QAT-lite activation noise) with:
   - Compressed spectral magnitude ($c = 0.30$) + L1 loss;
   - Strict zero-target far-end single-talk loss (eliminating residual bursts that trigger downstream VAD);
   - Asymmetric double-talk loss (`1.45x` penalty on near-end over-suppression vs. `1.05x` on leakage);
   - Temporal gain smoothness loss and 4-state near-end BCE loss.
4. **Symmetric Per-Channel Int8 Export**: Quantizes all linear/GRU weight matrices to `int8_t` with per-channel float scales and exports directly to `src/xz_aec_weights.h`.

---

## Hardware Case Study: Solving 80%–100% Volume Self-Interruption on Lichuang ESP32-S3

During full-duplex testing on the **Lichuang ESP32-S3 Dev Board** (`lckfb/szpi-esp32s3`, ES8311 DAC + compact 20 mm speaker + ES7210 TDM microphone & hardware loopback reference), conventional AEC repeatedly self-interrupted whenever playback volume exceeded `80%`. Hardware acoustic characterization revealed three physical causes:

1. **Microphone ADC Hard Clipping at Default `28 dB` Gain**:
   - At `70%` volume, MIC1 stayed unclipped (`peak = 22,500`). At `80%`, `90%`, and `100%` volume, MIC1 clipped `736`, `3,964`, and `7,387` samples respectively against the `±32768` ceiling — cutting the theoretical linear FIR ERLE upper bound in half (from `34.0 dB` at `50%` down to `17.3 dB` at `100%`).
2. **Severe Compact-Speaker Cross-Band Nonlinear Distortion (`200–1500 Hz -> 2–8 kHz`)**:
   - Even after eliminating ADC clipping completely, real Mandarin TTS playback still capped the optimal linear FIR ERLE at only **`10.2–12.7 dB`**.
   - Sub-band spectral analysis showed that strong `200–1500 Hz` vowel energy drove the miniature speaker diaphragm and amplifier into severe harmonic breakup (`HD3 = -13.8 dB`), radiating **`+8` to `+15.5 dB`** excess energy into `2–8 kHz` relative to the loopback reference. Over `94%` of residual echo energy escaping a linear filter resided in `2–8 kHz`, repeatedly tripping VAD.
3. **Mild DAC Overdrive at `100%` Volume**:
   - Loopback distortion rose from `HD3 = -85 dB` (`50%–80%` volume) to `-26.3 dB` at `100%` volume.

### End-to-End Resolution
- **Hardware Gain Tuning**: Lowering ES7210 MIC1 gain from `28 dB` to **`20 dB`** completely eliminated MIC1 ADC clipping (`0` clipped samples at `100%` volume), kept the noise floor at `-72.8 dBFS`, and immediately recovered **`+5.7 dB`** of linear ERLE.
- **Cross-Band Neural Suppression**: Feeding explicit `2–8 kHz` vs. `200–1500 Hz` cross-band features, overdrive envelopes, and clipping flags into `XiaozhiAecNet` crushed the remaining nonlinear high-frequency echo bursts — achieving **`60–63 dB` ERLE** and **`0` VAD3 false triggers** at `80%–100%` volume (both at the tuned `20 dB` gain and even under clipped `28 dB` gain).

---

## Benchmarks & Comparisons (Measured on ESP32-S3 @ 240 MHz)

All on-chip timing, memory, and acoustic metrics below were measured directly on an **ESP32-S3 @ 240 MHz** (`32 KB` L1 DCache, `8 MB` Octal PSRAM @ `80 MHz`). Third-party engines (ESP-SR and SeekAudio) were benchmarked as black-box binaries under the same hardware and test signals.

### 1. Memory Footprint, Latency & Single-Core CPU Usage

| Engine / Configuration | Internal SRAM | PSRAM | Linear Tail | Mean Frame Time / Hop | Single-Core CPU (10-Case Avg / 100% Echo Peak / Idle) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ESP-SR `AEC_MODE_FD_LOW_COST` | `18 KB` | `102 KB` | `64 ms` | `7.44 ms` / `32 ms` | `23.2%` / `23.2%` / — |
| SeekAudio A1 (`ns`) | `67–75 KB` | `196 KB` | `64 ms` | `7.04 ms` / `32 ms` | `22.0%` / `22.0%` / — |
| SeekAudio A2 (`ai`) | `193 KB` | `196 KB` | `64 ms` | `9.28 ms` / `32 ms` | `29.0%` / `29.0%` / — |
| **`xiaozhi-aec` `LEAN_SRAM` (`mode=0`, default)** | **`37.5 KB`** | `96.4 KB` | **`128 ms`** | **`2.69 ms` / `16 ms`** | **`16.8%` / `19.3%` / `1.05%`** |
| **`xiaozhi-aec` `BALANCED` (`mode=2`)** | `68.3 KB` | `65.6 KB` | **`128 ms`** | `2.79 ms` / `16 ms` | — / **`17.4%`** / `1.05%` |
| **`xiaozhi-aec` `ALL_SRAM` (`mode=1`)** | `133.9 KB` | **`0 KB`** | **`128 ms`** | `2.15 ms` / `16 ms` | — / **`13.4%`** / `1.05%` |

### 2. Unseen 10-Case Microsoft AEC Challenge Blind Set (On-Chip ESP32-S3, AECMOS)

Evaluated across all 10 unseen Microsoft AEC Challenge test cases (`FE_Echo`, `NE_Other`, `DT_Echo`, `DT_Other` via official AECMOS ONNX):

| Engine | Internal SRAM | Single-Core CPU | `FE_ERLE` | **`FE_Echo`** | `NE_Other` | `DT_Echo` | `DT_Other` | **Overall MOS** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ESP-SR B1 (`fd_high`) | — | — | `9.3 dB` | `2.88` | `3.42` | `3.74` | `3.84` | `3.47` |
| ESP-SR B2 (`fd_high + ns_pro`) | — | — | `16.2 dB` | `3.51` | `3.50` | `4.07` | `3.83` | `3.73` |
| SeekAudio A1 (`ns`, closed-source) | `67–75 KB` | `22.0%` | `20.6 dB` | `3.85` | `3.34` | `4.05` | `3.52` | `3.69` |
| SeekAudio A2 (`ai`, closed-source) | `193 KB` | `29.0%` | `30.4 dB` | `3.91` | `3.08` | `4.32` | `3.31` | `3.65` |
| **`xiaozhi-aec` v3 (`mode=0`, open-source)** | **`37.5 KB`** | **`16.8%`** | `18.7 dB` | **`4.31`** | `3.21` | `4.04` | `3.22` | **`3.70`** |

### 3. Lichuang ESP32-S3 Real Hardware Captures (`80%–100%` Max Volume)

#### A. Held-Out `80%–100%` Volume Mandarin TTS Playback (On-Chip ESP32-S3, `mode=0`)

| Hardware Condition | Single-Core CPU | ERLE | Residual Floor (`Peak`) | AECMOS (`FE`) | `VAD3` False Triggers |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `80%` vol / `28 dB` mic gain | `19.2%` | `59.9 dB` | `-87.2 dBFS` (`pk=745`) | **`4.83`** | **`0`** |
| `90%` vol / `28 dB` mic gain | `19.4%` | `60.2 dB` | `-83.1 dBFS` (`pk=1300`) | **`4.78`** | **`0`** |
| `100%` vol / `28 dB` mic gain (clipped) | `19.3%` | `60.9 dB` | `-80.0 dBFS` (`pk=200`) | **`4.71`** | **`0`** |
| `100%` vol / `18 dB` mic gain (unclipped) | `20.0%` | `60.7 dB` | `-88.6 dBFS` (`pk=155`) | **`4.76`** | **`0`** (`VAD0 = 0`) |

#### B. 30 s `100%` Max-Volume Pure TTS Comparison (Same Captured Audio)

| Hardware Gain | Engine | ERLE | Residual Floor (`Peak`) | AECMOS (`FE`) |
| :--- | :--- | :---: | :---: | :---: |
| **`100%` vol / `28 dB`** (clipped) | ESP-SR `fd_low_va` | `22.0 dB` | `-40.5 dBFS` (`pk=7360`) | `3.10` |
| | SeekAudio A1 (`ns`) | `22.1 dB` | `-40.6 dBFS` (`pk=7219`) | `3.22` |
| | **`xiaozhi-aec` v3** | **`62.9 dB`** | **`-81.5 dBFS` (`pk=158`)** | **`4.41`** |
| **`100%` vol / `20 dB`** (recommended) | ESP-SR `fd_low_va` | `20.7 dB` | `-48.2 dBFS` (`pk=3006`) | `3.47` |
| | SeekAudio A1 (`ns`) | `20.3 dB` | `-47.8 dBFS` (`pk=3889`) | `3.29` |
| | **`xiaozhi-aec` v3** | **`61.9 dB`** | **`-89.4 dBFS` (`pk=63`)** | **`4.49`** |

#### C. 30 s `100%` Max-Volume Physical Acoustic Double-Talk (Far-Field Barge-In at `-25` to `-30 dB` NER)

Continuous `100%` max-volume TTS playback on Lichuang ESP32-S3 while a separate desk speaker plays far-field human speech at low level (`-59.3 dBFS` at the device mic under `20 dB` gain):

| Hardware Gain | Engine | Far-End-Only Residual (`1–5 s` / `14–28 s`) | Double-Talk Output (`6–13 s`) | **Barge-In Contrast `DT − FE`** |
| :--- | :--- | :---: | :---: | :---: |
| **`100%` vol / `28 dB`** | ESP-SR `fd_low_va` | `-31.3 / -45.1 dBFS` | `-35.7 dBFS` | `-4.4 dB` (echo louder than user) |
| | SeekAudio A1 (`ns`) | `-47.5 / -44.3 dBFS` | `-33.8 dBFS` | `+10.5 dB` |
| | **`xiaozhi-aec` v3** | **`-73.5 / -76.4 dBFS`** | **`-45.5 dBFS` (`pk=2627`)** | **`+28.0 to +30.9 dB`** |
| **`100%` vol / `20 dB`** | ESP-SR `fd_low_va` | `-40.7 / -54.0 dBFS` | `-45.6 dBFS` | `-4.9 dB` |
| | SeekAudio A1 (`ns`) | `-53.8 / -53.1 dBFS` | `-43.8 dBFS` | `+9.4 dB` |
| | **`xiaozhi-aec` v3** | **`-82.0 / -89.0 dBFS`** | **`-59.6 dBFS` (`pk=346`)** | **`+22.4 to +29.3 dB`** |

### 4. Pure Near-End Voice Bandwidth & Fidelity (`16 kHz`)

| Engine | `4–8 kHz` High-Band Response | Notes |
| :--- | :---: | :--- |
| ESP-SR `AEC_MODE_VOIP_HIGH_PERF` | `-51.94 dB` | Effectively band-limited to `4 kHz` (`8 kHz` telephone quality) |
| ESP-SR `AEC_MODE_FD_LOW_COST` | `-0.08 dB` | Native `16 kHz` bandwidth |
| **`xiaozhi-aec` v3 (active / idle)** | **`+0.05 dB` / `+0.00 dB`** | Native `16 kHz`, `SI-SNR = +18.42 dB`, idle `corr = 0.999732` |

---

## Target Devices & Cloud/Server AEC Notes

- **Supported Device-Side Targets (`ESP32-S3`, `ESP32-P4`)**: Full-duplex device-side AEC requires running simultaneous Opus encode + Opus decode + AEC in real time. Single-core MCUs without SIMD (such as **ESP32-C3**) do not have enough compute headroom for full-duplex Opus + AEC; device-side AEC targets dual-core / PIE-accelerated chips such as **ESP32-S3** and **ESP32-P4** (`dl_fft` provides PIE hardware acceleration on both targets).
- **Portable Host / Server-Side Reference**: Outside ESP-IDF, `xiaozhi-aec` compiles cleanly as a standalone C++17 static library with a built-in radix-2 FFT fallback and zero external dependencies — making the exact same algorithm, feature pipeline, and training methodology directly reusable as a reference for server-side / cloud AEC pipelines.

---

## Quick Start

### ESP-IDF

Add `xiaozhi-aec` to your project's `main/idf_component.yml`:

```yaml
dependencies:
  78/xiaozhi-aec:
    version: "~0.1.0"
    rules:
      - if: target in [esp32s3, esp32p4, esp32s31]
```

Or directly from GitHub:

```yaml
dependencies:
  xiaozhi-aec:
    git: https://github.com/78/xiaozhi-aec.git
```

Include `<xiaozhi_aec.h>` (compatible with both C99 and C++17):

```c
#include "xiaozhi_aec.h"

xz_aec_config_t cfg = xz_aec_default_config();
cfg.mem_mode = XZ_AEC_MEM_LEAN_SRAM;  // ~37.5 KB internal SRAM + ~96.4 KB PSRAM
cfg.enable_cni = true;

xz_aec_t* aec = xz_aec_create(&cfg);
int hop = xz_aec_get_chunksize(aec);  // 256 samples (16 ms @ 16 kHz)

// Feed aligned 16 kHz mono int16 mic and playback reference frames:
int16_t mic[256], ref[256], out[256];
xz_aec_process(aec, mic, ref, out);   // out may alias mic

xz_aec_state_t state = xz_aec_get_last_state(aec);
// XZ_AEC_STATE_SILENCE | NEAR_SPEECH | FAR_ECHO | DOUBLE_TALK

// Reset between sessions without reallocating:
xz_aec_reset(aec);

// Release memory on shutdown:
xz_aec_destroy(aec);
```

### Portable CMake & Host Tests

Build as a zero-dependency C++17 static library on Linux / macOS / Windows:

```sh
cmake -B build && cmake --build build
```

Run the host C99/C++17 unit test suite:

```sh
./tests/run_tests.sh
```

---

## License

MIT License — see [LICENSE](LICENSE).
