#!/usr/bin/env python3
"""
Training & Symmetric Int8 Export Pipeline for XiaozhiAecNet (59,801 params, 58.4 KB Int8).

Supports:
  - Prepacked 16 kHz int16 .pcm shards (compatible with xiaozhi-wake's prep_data.py)
    or standard .wav/.flac audio directories
  - Optional shoebox RIR archive (.npz with key 'rirs') + parametric RIR fallback
  - Optional real device hardware echo capture pairs (*_mic.wav / *_ref.wav)
  - Direct export to C++ header (src/xz_aec_weights.h) and quantized .npz archive
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy import signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from xz_linear_fe import (
    BAND_EDGES,
    FEAT_DIM,
    HOP,
    N_BANDS,
    SQRT_HANN,
    SR,
    XiaozhiLinearFE,
)


class XiaozhiAecNet(nn.Module):
    """59,801-parameter causal neural residual echo suppressor matching src/xz_aec.cc."""

    def __init__(self, in_dim=FEAT_DIM, hid=64, n_bands=N_BANDS):
        super().__init__()
        self.fc_in = nn.Linear(in_dim, hid)
        self.gru1 = nn.GRU(hid, hid, batch_first=True)
        self.gru2 = nn.GRU(hid, hid, batch_first=True)
        self.fc_out = nn.Linear(hid, n_bands + 1)

    def forward(self, x, h1=None, h2=None):
        z = F.silu(self.fc_in(x))
        if self.training:
            z = z + 0.004 * z.detach().abs().amax(dim=-1, keepdim=True) * torch.randn_like(z)
        z1, h1 = self.gru1(z, h1)
        z2, h2 = self.gru2(z1 + z, h2)
        out_in = z2 + z1
        if self.training:
            out_in = (
                out_in
                + 0.004 * out_in.detach().abs().amax(dim=-1, keepdim=True) * torch.randn_like(out_in)
            )
        out = self.fc_out(out_in)
        gains = torch.sigmoid(out[..., :-1])
        ne_logit = out[..., -1]
        return gains, ne_logit, h1, h2


def compute_target_bands(target_i16):
    n_frames = len(target_i16) // HOP
    t_f = target_i16.astype(np.float32) / 32768.0
    a = 0.990
    x1, y1 = 0.0, 0.0
    t_hpf = np.empty_like(t_f)
    for i in range(len(t_f)):
        xi = float(t_f[i])
        yi = a * (y1 + xi - x1)
        t_hpf[i] = yi
        x1, y1 = xi, yi

    prev = np.zeros(HOP, dtype=np.float32)
    bands = np.zeros((n_frames, N_BANDS), dtype=np.float32)
    for i in range(n_frames):
        cur = t_hpf[i * HOP : (i + 1) * HOP]
        w = np.concatenate([prev, cur]) * SQRT_HANN
        prev = cur
        W = np.fft.rfft(w)
        P = (W.real * W.real + W.imag * W.imag).astype(np.float32)
        for b in range(N_BANDS):
            bands[i, b] = float(np.sum(P[BAND_EDGES[b] : BAND_EDGES[b + 1]]))
    return bands


_G = {}


def _init_worker(cfg):
    global _G
    _G = {
        "speech_sources": cfg["speech_sources"],
        "extra_ne_sources": cfg["extra_ne_sources"],
        "ambient_sources": cfg["ambient_sources"],
        "rirs": (
            np.load(cfg["rir_path"])["rirs"].astype(np.float32)
            if cfg["rir_path"] and os.path.exists(cfg["rir_path"])
            else None
        ),
        "hw_pairs": [],
        "fe_obj": XiaozhiLinearFE(n_blocks=cfg["n_blocks"]),
    }
    if cfg["hw_dir"]:
        for p in sorted(glob.glob(os.path.join(cfg["hw_dir"], "*_mic.wav"))):
            rp = p.replace("_mic.wav", "_ref.wav")
            if os.path.exists(rp):
                m, _ = sf.read(p, dtype="int16")
                r, _ = sf.read(rp, dtype="int16")
                n = min(len(m), len(r))
                if n > SR * 2:
                    _G["hw_pairs"].append(
                        (m[:n].astype(np.float32) / 32768.0, r[:n].astype(np.float32) / 32768.0)
                    )


def _read_audio_slice(source_list, length, rng):
    """Read a random active 16 kHz slice from either a .pcm shard or a .wav/.flac file."""
    for _ in range(10):
        kind, path, n_samp = source_list[int(rng.integers(0, len(source_list)))]
        if kind == "pcm":
            if n_samp <= length:
                continue
            off = int(rng.integers(0, n_samp - length))
            with open(path, "rb") as f:
                f.seek(off * 2)
                raw = np.frombuffer(f.read(length * 2), dtype="<i2").astype(np.float32) / 32768.0
        else:
            audio, file_sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio[:, 0]
            if file_sr != SR:
                audio = signal.resample_poly(audio, SR, file_sr).astype(np.float32)
            if len(audio) < length:
                reps = (length + len(audio) - 1) // max(1, len(audio))
                audio = np.tile(audio, reps)
            off = int(rng.integers(0, max(1, len(audio) - length + 1)))
            raw = audio[off : off + length]

        rms = float(np.sqrt(np.mean(raw * raw) + 1e-12))
        if rms > 0.008:
            raw = raw * (0.10 / (rms + 1e-8))
            return np.clip(raw, -0.98, 0.98).astype(np.float32)
    return np.zeros(length, dtype=np.float32)


def _synth_rir(rng, real_rirs):
    u_del = rng.random()
    if u_del < 0.25:
        delay = int(rng.integers(0, int(0.012 * SR)))  # Embedded hardware ref (0..12 ms)
    elif u_del < 0.90:
        delay = int(rng.integers(0, int(0.115 * SR)))  # Inside 128 ms linear tail
    else:
        delay = int(rng.integers(int(0.125 * SR), int(0.200 * SR)))  # Beyond-tail stress

    if real_rirs is not None and rng.random() < 0.50:
        ir = real_rirs[int(rng.integers(0, len(real_rirs)))].copy()
        pk = int(np.argmax(np.abs(ir)))
        ir = ir[pk : min(pk + int(0.22 * SR), len(ir))]
        if len(ir) < 64:
            ir = np.pad(ir, (0, 64 - len(ir)))
    else:
        rt60 = float(rng.uniform(0.03, 0.42))
        tail_len = int(min(rt60 * SR, 0.22 * SR))
        t = np.arange(tail_len, dtype=np.float32) / SR
        decay = np.exp(-6.9 * t / max(rt60, 0.015))
        ir = rng.standard_normal(tail_len).astype(np.float32) * decay
        direct_amp = float(rng.uniform(0.3, 4.0))
        ir[0] += direct_amp * (1.0 if rng.random() > 0.5 else -1.0)

    fc_lo = float(rng.uniform(70.0, 480.0))
    b_hp, a_hp = signal.butter(2, fc_lo / (SR / 2), btype="high")
    ir = signal.lfilter(b_hp, a_hp, ir).astype(np.float32)
    ir /= np.linalg.norm(ir) + 1e-8
    full = np.zeros(delay + len(ir), dtype=np.float32)
    full[delay:] = ir
    return full


def _apply_speaker_nl(x, rng):
    """Simulate compact smart-speaker nonlinearities: soft overdrive, harmonic breakup, PA clip."""
    kind = rng.random()
    pk = float(np.max(np.abs(x)) + 1e-6)
    xn = x / pk
    if kind < 0.25:
        return x.copy()
    if kind < 0.55:
        drive = float(rng.uniform(1.4, 5.5))
        y = np.tanh(drive * xn) / np.tanh(drive)
        if rng.random() < 0.5:
            a2 = float(rng.uniform(0.04, 0.22))
            y = y + a2 * (xn * xn - np.mean(xn * xn))
        return (y * pk).astype(np.float32)
    if kind < 0.85:
        # Compact-speaker low-to-high cross-band diaphragm breakup (200-1500 Hz -> 2-7 kHz)
        drive = float(rng.uniform(2.0, 6.5))
        y = np.tanh(drive * xn) / np.tanh(drive)
        a2 = float(rng.uniform(0.05, 0.28))
        y = y + a2 * (xn * xn - np.mean(xn * xn))
        b_lp, a_lp = signal.butter(2, 1600.0 / (SR / 2), btype="low")
        low_env = np.abs(signal.lfilter(b_lp, a_lp, xn))
        f_lo = float(rng.uniform(1800.0, 2600.0))
        f_hi = float(rng.uniform(5500.0, 7400.0))
        b_bp, a_bp = signal.butter(3, [f_lo / (SR / 2), f_hi / (SR / 2)], btype="band")
        buzz = signal.lfilter(b_bp, a_bp, rng.standard_normal(len(x)))
        buzz /= np.std(buzz) + 1e-6
        buzz_amt = float(rng.uniform(0.08, 0.38))
        y = y + buzz_amt * (low_env ** float(rng.uniform(1.2, 1.8))) * buzz
        return (y * pk).astype(np.float32)

    thr = float(rng.uniform(0.25, 0.65))
    y = np.clip(xn, -thr, thr) / thr
    f0 = float(rng.uniform(1800.0, 3800.0))
    b_pk, a_pk = signal.iirpeak(f0 / (SR / 2), float(rng.uniform(2.5, 6.0)))
    y = y + float(rng.uniform(0.15, 0.45)) * signal.lfilter(b_pk, a_pk, y)
    return (y * pk).astype(np.float32)


def _make_noise(length, rng, level_db):
    if _G["ambient_sources"] and rng.random() < 0.45:
        w = _read_audio_slice(_G["ambient_sources"], length, rng)
    else:
        w = rng.standard_normal(length).astype(np.float32)
        b, a = signal.butter(1, float(rng.uniform(250.0, 3200.0)) / (SR / 2), btype="low")
        w = signal.lfilter(b, a, w).astype(np.float32)
    rms = float(np.sqrt(np.mean(w * w)) + 1e-9)
    return (w / rms) * float(10.0 ** (level_db / 20.0))


def _sample_ne(length, rng, mode):
    if mode == "fe_only":
        return np.zeros(length, dtype=np.float32)
    if _G["extra_ne_sources"] and rng.random() < 0.40:
        raw = _read_audio_slice(_G["extra_ne_sources"], length, rng)
    else:
        raw = _read_audio_slice(_G["speech_sources"], length, rng)

    s = np.zeros(length, dtype=np.float32)
    if mode == "ne_full":
        s[:] = raw
    else:
        n_seg = int(rng.choice([1, 2]))
        for _ in range(n_seg):
            a = int(rng.integers(int(0.35 * SR), int(length * 0.72)))
            dur = int(rng.integers(int(1.0 * SR), int(length * 0.58)))
            b = min(a + dur, length)
            s[a:b] = raw[a:b]
    if rng.random() < 0.45:
        fc = float(rng.uniform(90.0, 380.0))
        bh, ah = signal.butter(1, fc / (SR / 2), btype="high")
        s = signal.lfilter(bh, ah, s).astype(np.float32)
    return s


def _generate_chunk(args):
    worker_seed, n_clips, clip_sec = args
    rng = np.random.default_rng(worker_seed)
    length = int(clip_sec * SR)
    n_frames = length // HOP
    fe = _G["fe_obj"]
    hw_pairs = _G["hw_pairs"]
    rirs = _G["rirs"]

    X = np.zeros((n_clips, n_frames, FEAT_DIM), dtype=np.float16)
    Eb = np.zeros((n_clips, n_frames, N_BANDS), dtype=np.float32)
    Tb = np.zeros((n_clips, n_frames, N_BANDS), dtype=np.float32)
    Nb = np.zeros((n_clips, n_frames, N_BANDS), dtype=np.float32)
    Fa = np.zeros((n_clips, n_frames), dtype=np.uint8)
    Na = np.zeros((n_clips, n_frames), dtype=np.uint8)

    for idx in range(n_clips):
        u = rng.random()
        if u < 0.18 and hw_pairs:
            # Real device hardware echo + clean near-end mixture
            m_hw, r_hw = hw_pairs[int(rng.integers(0, len(hw_pairs)))]
            off = int(rng.integers(0, max(1, len(m_hw) - length)))
            echo = m_hw[off : off + length].copy() * float(rng.uniform(0.50, 1.50))
            ref = r_hw[off : off + length].copy() * float(rng.uniform(0.40, 1.45))

            if rng.random() < 0.38:
                ne = np.zeros(length, dtype=np.float32)
            else:
                ne = _sample_ne(length, rng, "dt_partial" if rng.random() < 0.80 else "ne_full")
                e_rms = float(np.sqrt(np.mean(echo**2) + 1e-10))
                n_rms = float(np.sqrt(np.mean(ne[ne != 0] ** 2) + 1e-10)) if np.any(ne != 0) else 1.0
                ser_db = float(rng.uniform(-14.0, 12.0))
                ne *= (e_rms / n_rms) * float(10.0 ** (ser_db / 20.0))

            noise = (
                _make_noise(length, rng, float(rng.uniform(-64.0, -38.0)))
                if rng.random() < 0.5
                else np.zeros(length, dtype=np.float32)
            )
            mic = np.clip(echo + ne + noise, -1.0, 0.9999)
            ref = np.clip(ref, -1.0, 0.9999)
        elif u < 0.85:
            # Multi-room / multi-speaker / wide-ERL / nonlinear speaker echo
            ref = _read_audio_slice(_G["speech_sources"], length, rng)
            ref *= float(10.0 ** (rng.uniform(-32.0, -10.0) / 20.0)) / (
                float(np.sqrt(np.mean(ref**2))) + 1e-8
            )
            ref = np.clip(ref, -0.99, 0.99)
            if rng.random() < 0.25:
                zlen = int(rng.integers(int(0.5 * SR), int(2.2 * SR)))
                if rng.random() < 0.5:
                    ref[:zlen] = 0.0
                else:
                    ref[-zlen:] = 0.0

            x_nl = _apply_speaker_nl(ref, rng)
            rir1 = _synth_rir(rng, rirs)
            erl = float(10.0 ** (rng.uniform(-22.0, 14.0) / 20.0))
            echo = signal.lfilter(rir1, [1.0], x_nl).astype(np.float32) * erl
            epk = float(np.max(np.abs(echo)) + 1e-8)
            if epk > 1.6:
                echo *= 1.6 / epk

            # Simulate echo-path change in 25% of clips
            if rng.random() < 0.25:
                chg = int(rng.integers(int(1.2 * SR), int(4.5 * SR)))
                rir2 = _synth_rir(rng, rirs)
                echo2 = signal.lfilter(rir2, [1.0], x_nl).astype(np.float32) * erl
                e2pk = float(np.max(np.abs(echo2)) + 1e-8)
                if e2pk > 1.6:
                    echo2 *= 1.6 / e2pk
                fade = min(400, length - chg)
                echo[chg : chg + fade] = echo[chg : chg + fade] * np.linspace(1, 0, fade) + echo2[
                    chg : chg + fade
                ] * np.linspace(0, 1, fade)
                echo[chg + fade :] = echo2[chg + fade :]

            if rng.random() < 0.34:
                ne = np.zeros(length, dtype=np.float32)
            else:
                ne = _sample_ne(length, rng, "dt_partial" if rng.random() < 0.78 else "ne_full")
                e_rms = float(np.sqrt(np.mean(echo**2) + 1e-10))
                n_rms = float(np.sqrt(np.mean(ne[ne != 0] ** 2) + 1e-10)) if np.any(ne != 0) else 1.0
                ser_db = float(rng.uniform(-16.0, 14.0))
                ne *= (e_rms / n_rms) * float(10.0 ** (ser_db / 20.0))

            noise = _make_noise(length, rng, float(rng.uniform(-66.0, -32.0)))
            mic_pre = echo + ne + noise
            if rng.random() < 0.16:
                mic_pre *= float(rng.uniform(1.1, 1.75))
            mic = np.clip(mic_pre, -1.0, 0.9999)
        else:
            # Pure near-end single-talk (-54..-10 dBFS)
            ne = _sample_ne(length, rng, "ne_full" if rng.random() < 0.80 else "dt_partial")
            ne_lvl = float(10.0 ** (rng.uniform(-54.0, -10.0) / 20.0))
            if np.any(ne != 0):
                ne *= ne_lvl / (float(np.sqrt(np.mean(ne**2))) + 1e-9)
            ref = (
                _make_noise(length, rng, float(rng.uniform(-68.0, -45.0)))
                if rng.random() < 0.5
                else np.zeros(length, dtype=np.float32)
            )
            noise = (
                _make_noise(length, rng, float(rng.uniform(-66.0, -34.0)))
                if rng.random() < 0.75
                else np.zeros(length, dtype=np.float32)
            )
            mic = np.clip(ne + noise, -1.0, 0.9999)

        mic_i16 = np.clip(np.round(mic * 32768.0), -32768, 32767).astype(np.int16)
        ref_i16 = np.clip(np.round(ref * 32768.0), -32768, 32767).astype(np.int16)
        ne_i16 = np.clip(np.round(np.clip(ne, -1.0, 0.9999) * 32768.0), -32768, 32767).astype(
            np.int16
        )
        ns_i16 = np.clip(np.round(np.clip(noise, -1.0, 0.9999) * 32768.0), -32768, 32767).astype(
            np.int16
        )

        t_bands = compute_target_bands(ne_i16)
        n_bands = compute_target_bands(ns_i16)
        ne_tot = np.sum(t_bands[:, 2:20], axis=1)
        if np.max(ne_tot) > 1e-7:
            nz = ne_tot[ne_tot > 1e-8]
            thr = max(1e-7, 0.006 * float(np.percentile(nz, 90))) if len(nz) > 0 else 1e-7
            ne_label = (ne_tot > thr).astype(np.uint8)
        else:
            ne_label = np.zeros(n_frames, dtype=np.uint8)

        fe.reset()
        for f in range(n_frames):
            a, b = f * HOP, (f + 1) * HOP
            fb = float(ne_label[f - 1]) if f > 0 else 0.0
            feats, _, eb, _, fa = fe.step_frontend(mic_i16[a:b], ref_i16[a:b], ne_prob_prev=fb)
            X[idx, f] = feats.astype(np.float16)
            Eb[idx, f] = eb
            Tb[idx, f] = t_bands[f]
            Nb[idx, f] = n_bands[f]
            Fa[idx, f] = 1 if fa else 0
            Na[idx, f] = ne_label[f]

    return X, Eb, Tb, Nb, Fa, Na


def discover_sources(directory):
    if not directory or not os.path.isdir(directory):
        return []
    out = []
    for p in sorted(glob.glob(os.path.join(directory, "**", "*.pcm"), recursive=True)):
        sz = os.path.getsize(p) // 2
        if sz > SR * 10:
            out.append(("pcm", p, sz))
    for ext in ("*.wav", "*.flac"):
        for p in sorted(glob.glob(os.path.join(directory, "**", ext), recursive=True)):
            out.append(("audio", p, 0))
    return out


def export_int8_model(model, npz_path, header_path):
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    q_dict = {}
    total_bytes = 0
    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "// Auto-generated symmetric per-channel Int8 weights for XiaozhiAecNet",
        f"#define XZAEC_IN_DIM {FEAT_DIM}",
        "#define XZAEC_HID_DIM 64",
        f"#define XZAEC_OUT_DIM {N_BANDS + 1}",
        "",
    ]
    for name, arr in sd.items():
        cname = "k_" + name.replace(".", "_")
        if arr.ndim == 2:
            scales = np.max(np.abs(arr), axis=1) / 127.0
            scales = np.where(scales < 1e-8, 1e-8, scales).astype(np.float32)
            q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
            q_dict[name + "_q"] = q
            q_dict[name + "_s"] = scales
            total_bytes += q.size + scales.size * 4
            flat_q = q.reshape(-1)
            lines.append(f"alignas(16) static const int8_t {cname}_q[{flat_q.size}] = {{")
            for i in range(0, len(flat_q), 24):
                lines.append("  " + ",".join(str(int(v)) for v in flat_q[i : i + 24]) + ",")
            lines.append("};")
            lines.append(f"static const float {cname}_s[{scales.size}] = {{")
            for i in range(0, len(scales), 8):
                lines.append("  " + ",".join(f"{float(v):.7e}f" for v in scales[i : i + 8]) + ",")
            lines.append("};")
        else:
            q_dict[name] = arr
            total_bytes += arr.size * 4
            lines.append(f"static const float {cname}[{arr.size}] = {{")
            for i in range(0, len(arr), 8):
                lines.append("  " + ",".join(f"{float(v):.7e}f" for v in arr[i : i + 8]) + ",")
            lines.append("};")
        lines.append("")

    np.savez(npz_path, **q_dict)
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Exported Int8 model ({total_bytes / 1024.0:.1f} KB) -> {header_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Train XiaozhiAecNet and export Int8 C++ header.")
    p.add_argument("--speech-dir", required=True, help="Directory of clean speech (.pcm/.wav/.flac)")
    p.add_argument("--extra-ne-dir", default="", help="Optional device-recorded near-end speech dir")
    p.add_argument("--ambient-dir", default="", help="Optional far-field ambient noise dir")
    p.add_argument("--rir-path", default="", help="Optional shoebox_rirs.npz path")
    p.add_argument("--hw-dir", default="", help="Optional dir of real *_mic.wav/*_ref.wav captures")
    p.add_argument("--save-dir", default="./ckpts/xzaec_v3", help="Output checkpoint & header dir")
    p.add_argument("--cache-path", default="", help="Optional .npz feature cache path")
    p.add_argument("--rebuild-data", action="store_true", help="Ignore existing feature cache")
    p.add_argument("--n-clips", type=int, default=16000, help="Number of 6 s training clips")
    p.add_argument("--n-blocks", type=int, default=8, help="PBFDKF partition count (8 = 128 ms)")
    p.add_argument("--n-workers", type=int, default=16, help="CPU worker processes for synthesis")
    p.add_argument("--epochs", type=int, default=85, help="Training epochs")
    p.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    p.add_argument("--lr", type=float, default=2.5e-3, help="Initial AdamW learning rate")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== XiaozhiAecNet Training ({device}) ===")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    cache_path = args.cache_path or os.path.join(args.save_dir, f"train_cache_{args.n_clips}.npz")

    if os.path.exists(cache_path) and not args.rebuild_data:
        t0 = time.time()
        d = np.load(cache_path)
        X, Eb, Tb, Nb, Fa, Na = d["X"], d["Eb"], d["Tb"], d["Nb"], d["Fa"], d["Na"]
        print(f"Loaded cached dataset: {X.shape} in {time.time() - t0:.1f}s")
    else:
        speech_sources = discover_sources(args.speech_dir)
        if not speech_sources:
            raise RuntimeError(f"No .pcm/.wav/.flac files found under --speech-dir={args.speech_dir}")
        extra_ne_sources = discover_sources(args.extra_ne_dir)
        ambient_sources = discover_sources(args.ambient_dir)
        print(
            f"Discovered sources: speech={len(speech_sources)}, "
            f"extra_ne={len(extra_ne_sources)}, ambient={len(ambient_sources)}"
        )
        cfg = {
            "speech_sources": speech_sources,
            "extra_ne_sources": extra_ne_sources,
            "ambient_sources": ambient_sources,
            "rir_path": args.rir_path,
            "hw_dir": args.hw_dir,
            "n_blocks": args.n_blocks,
        }
        t0 = time.time()
        chunk_sz = 100
        n_chunks = (args.n_clips + chunk_sz - 1) // chunk_sz
        tasks = [
            (202600 + i, min(chunk_sz, args.n_clips - i * chunk_sz), 6.0) for i in range(n_chunks)
        ]
        print(f"Synthesizing {args.n_clips} x 6s clips across {args.n_workers} workers...")
        Xs, Ebs, Tbs, Nbs, Fas, Nas = [], [], [], [], [], []
        done = 0
        with Pool(processes=args.n_workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            for res in pool.imap_unordered(_generate_chunk, tasks):
                Xs.append(res[0])
                Ebs.append(res[1])
                Tbs.append(res[2])
                Nbs.append(res[3])
                Fas.append(res[4])
                Nas.append(res[5])
                done += len(res[0])
                if done % 1600 == 0 or done >= args.n_clips:
                    print(f"  Generated {done}/{args.n_clips} clips ({time.time() - t0:.1f}s)")
        X = np.concatenate(Xs, axis=0)
        Eb = np.concatenate(Ebs, axis=0)
        Tb = np.concatenate(Tbs, axis=0)
        Nb = np.concatenate(Nbs, axis=0)
        Fa = np.concatenate(Fas, axis=0)
        Na = np.concatenate(Nas, axis=0)
        np.savez(cache_path, X=X, Eb=Eb, Tb=Tb, Nb=Nb, Fa=Fa, Na=Na)
        print(f"Saved feature cache: {X.shape} -> {cache_path}")

    n_val = max(400, len(X) // 20)
    n_tr = len(X) - n_val
    X_tr, Eb_tr, Tb_tr, Nb_tr, Fa_tr, Na_tr = (
        X[:n_tr], Eb[:n_tr], Tb[:n_tr], Nb[:n_tr], Fa[:n_tr], Na[:n_tr]
    )
    X_va = torch.from_numpy(X[n_tr:].astype(np.float32)).to(device)
    Eb_va = torch.from_numpy(Eb[n_tr:]).to(device)
    Tb_va = torch.from_numpy(Tb[n_tr:]).to(device)
    Nb_va = torch.from_numpy(Nb[n_tr:]).to(device)
    Fa_va = torch.from_numpy(Fa[n_tr:].astype(np.float32)).to(device)
    Na_va = torch.from_numpy(Na[n_tr:].astype(np.float32)).to(device)

    model = XiaozhiAecNet(FEAT_DIM, 64, N_BANDS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"XiaozhiAecNet parameters: {n_params:,d} (~{n_params / 1024.0:.1f} KB Int8)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    def compute_loss(gains, ne_logit, eb, tb, nb_pow, fa, na):
        eps = 1e-9
        fa_b = (fa > 0.5).unsqueeze(-1)
        tgt_pow = torch.where(fa_b, tb, tb + 0.36 * nb_pow)

        e_mag = torch.sqrt(eb + eps)
        t_mag = torch.sqrt(tgt_pow + eps)
        t_bound = torch.minimum(t_mag, e_mag)
        est_mag = gains * e_mag
        ideal_g = torch.sqrt(tgt_pow / (eb + eps)).clamp(0.0, 1.0)

        c = 0.30
        mag_loss = F.mse_loss(est_mag.pow(c), t_bound.pow(c))
        lin_loss = F.l1_loss(est_mag, t_bound)

        fe_st = (fa > 0.5) & (na < 0.5)
        fe_loss = (
            (est_mag[fe_st].pow(c).pow(2).mean() * 3.0) + (gains[fe_st].pow(2).mean() * 0.12)
            if fe_st.any()
            else torch.tensor(0.0, device=gains.device)
        )

        dt_m = (fa > 0.5) & (na > 0.5)
        if dt_m.any():
            diff_dt = est_mag[dt_m].pow(c) - t_bound[dt_m].pow(c)
            asym_w = torch.where(diff_dt < 0, 1.45, 1.05)
            dt_loss = (asym_w * diff_dt.pow(2)).mean() * 2.2 + 0.15 * F.mse_loss(
                gains[dt_m], ideal_g[dt_m]
            )
        else:
            dt_loss = torch.tensor(0.0, device=gains.device)

        ne_m = (fa < 0.5) & (na > 0.5)
        ne_loss = (
            F.mse_loss(gains[ne_m], ideal_g[ne_m].clamp(0.35, 1.0)) * 0.45
            if ne_m.any()
            else torch.tensor(0.0, device=gains.device)
        )

        dg_est = gains[:, 1:, :] - gains[:, :-1, :]
        dg_tgt = ideal_g[:, 1:, :] - ideal_g[:, :-1, :]
        smooth_loss = F.mse_loss(dg_est, dg_tgt) * 0.06
        bce = F.binary_cross_entropy_with_logits(ne_logit, na) * 0.12
        return mag_loss + 0.8 * lin_loss + fe_loss + dt_loss + ne_loss + smooth_loss + bce

    best_val = 1e9
    best_sd = None
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(n_tr)
        tr_loss = 0.0
        n_batches = 0
        for i in range(0, n_tr, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb = torch.from_numpy(X_tr[idx].astype(np.float32)).to(device, non_blocking=True)
            xb = xb + 0.015 * torch.randn_like(xb)
            eb = torch.from_numpy(Eb_tr[idx]).to(device, non_blocking=True)
            tb = torch.from_numpy(Tb_tr[idx]).to(device, non_blocking=True)
            nb = torch.from_numpy(Nb_tr[idx]).to(device, non_blocking=True)
            fa = torch.from_numpy(Fa_tr[idx].astype(np.float32)).to(device, non_blocking=True)
            na = torch.from_numpy(Na_tr[idx].astype(np.float32)).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            gains, ne_logit, _, _ = model(xb)
            loss = compute_loss(gains, ne_logit, eb, tb, nb, fa, na)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            n_batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            g_va, nl_va, _, _ = model(X_va)
            va_loss = float(compute_loss(g_va, nl_va, Eb_va, Tb_va, Nb_va, Fa_va, Na_va).item())
            fe_m = (Fa_va > 0.5) & (Na_va < 0.5)
            fe_g = float(g_va[fe_m].mean().item()) if fe_m.any() else 0.0
            ne_acc = float(((torch.sigmoid(nl_va) > 0.5).float() == Na_va).float().mean().item())

        if va_loss < best_val:
            best_val = va_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_sd, os.path.join(args.save_dir, "xzaec_net_best.pt"))

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Epoch {ep:2d}/{args.epochs} | tr={tr_loss/n_batches:.4f} va={va_loss:.4f} "
                f"(best={best_val:.4f}) | FE_g={fe_g:.4f} NE_acc={100*ne_acc:.1f}% | "
                f"{time.time()-t_start:.1f}s"
            )

    model.load_state_dict(best_sd)
    export_int8_model(
        model,
        os.path.join(args.save_dir, "xzaec_net_int8.npz"),
        os.path.join(args.save_dir, "xz_aec_weights.h"),
    )


if __name__ == "__main__":
    main()
