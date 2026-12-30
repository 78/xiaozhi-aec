#!/usr/bin/env python3
"""
Python reference Linear Front-End matching components/xiaozhi-aec/src/xz_aec.cc.
128 ms (8-block) Two-Path PBFDKF + 64 ms gated shadow NLMS + 128-dim Sqrt-Hann WOLA features.
"""
import numpy as np

SR = 16000
HOP = 256
NFFT = 512
KBINS = NFFT // 2 + 1  # 257

BAND_EDGES = np.array(
    [
        0, 2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 31,
        37, 44, 52, 62, 74, 88, 104, 123, 145, 170, 198, 227, 257,
    ],
    dtype=np.int32,
)
N_BANDS = len(BAND_EDGES) - 1  # 24
FEAT_DIM = 128

BAND_CENTERS = 0.5 * (BAND_EDGES[:-1] + BAND_EDGES[1:] - 1.0)
BIN_B0 = np.zeros(KBINS, dtype=np.int32)
BIN_B1 = np.zeros(KBINS, dtype=np.int32)
BIN_W1 = np.zeros(KBINS, dtype=np.float32)
for _k in range(KBINS):
    if _k <= BAND_CENTERS[0]:
        BIN_B0[_k], BIN_B1[_k], BIN_W1[_k] = 0, 0, 0.0
    elif _k >= BAND_CENTERS[-1]:
        BIN_B0[_k], BIN_B1[_k], BIN_W1[_k] = N_BANDS - 1, N_BANDS - 1, 0.0
    else:
        _j = int(np.searchsorted(BAND_CENTERS, _k)) - 1
        BIN_B0[_k], BIN_B1[_k] = _j, _j + 1
        BIN_W1[_k] = (_k - BAND_CENTERS[_j]) / (BAND_CENTERS[_j + 1] - BAND_CENTERS[_j])

_N_IDX = np.arange(NFFT, dtype=np.float32)
SQRT_HANN = np.sqrt(0.5 * (1.0 - np.cos(2.0 * np.pi * (_N_IDX + 0.5) / NFFT))).astype(np.float32)


def interp_band_gains(band_gains):
    return band_gains[BIN_B0] * (1.0 - BIN_W1) + band_gains[BIN_B1] * BIN_W1


class XiaozhiLinearFE:
    """Reference Two-Path PBFDKF + 128-dim feature extractor matching src/xz_aec.cc."""

    def __init__(self, n_blocks=8, n_shad_blocks=4):
        self.H = HOP
        self.N = NFFT
        self.K = KBINS
        self.B = n_blocks
        self.BS = min(n_shad_blocks, n_blocks)
        self.reset()

    def reset(self):
        H, K, B, BS = self.H, self.K, self.B, self.BS
        self.hpf_a = 0.990
        self.mic_x1 = 0.0
        self.mic_y1 = 0.0
        self.ref_x1 = 0.0
        self.ref_y1 = 0.0
        self.clip_hangover = 0
        self.overdrive_env = 0.0

        self.x_prev = np.zeros(H, dtype=np.float32)
        self.X_ring = np.zeros((B, K), dtype=np.complex64)
        self.X_pow_ring = np.zeros((B, K), dtype=np.float32)
        self.X_blk_pow = np.zeros(B, dtype=np.float32)
        self.ring_idx = 0

        self.W_main = np.zeros((B, K), dtype=np.complex64)
        self.P_main = np.full((B, K), 2.0, dtype=np.float32)
        self.W_shad = np.zeros((BS, K), dtype=np.complex64)

        self.S_ee_main = np.zeros(K, dtype=np.float32)
        self.err_main_sm = 1e-8
        self.err_shad_sm = 1e-8
        self.mic_pow_sm = 1e-8
        self.shad_win_cnt = 0
        self.shad_wake_hang = 0
        self.main_converged = False
        self.far_active_frames = 0
        self.frame_idx = 0

        self.e_prev = np.zeros(H, dtype=np.float32)
        self.y_prev = np.zeros(H, dtype=np.float32)
        self.out_ola = np.zeros(H, dtype=np.float32)

        self.S_yy_tail = np.zeros(K, dtype=np.float32)
        self.S_xx_tail = np.zeros(K, dtype=np.float32)
        self.y_low_env = 0.0
        self.x_low_env = 0.0
        self.noise_psd = np.full(K, 1e-8, dtype=np.float32)
        self.noise_init = 0
        self.fe_hang = 0
        self.ne_prob_fb = 0.0
        self.rng = np.random.default_rng(12345)

    def _hpf(self, x, x1, y1):
        a = self.hpf_a
        y = np.empty_like(x)
        for i in range(len(x)):
            xi = float(x[i])
            yi = a * (y1 + xi - x1)
            y[i] = yi
            x1 = xi
            y1 = yi
        return y, x1, y1

    def _constrain(self, W, idx):
        h = np.fft.irfft(W[idx], self.N).astype(np.float32)
        h[self.H:] = 0.0
        W[idx] = np.fft.rfft(h).astype(np.complex64)

    def step_frontend(self, mic_i16, ref_i16, ne_prob_prev=None):
        H, N, K, B, BS = self.H, self.N, self.K, self.B, self.BS
        if ne_prob_prev is not None:
            self.ne_prob_fb = float(ne_prob_prev)

        ref_pk = int(np.max(np.abs(ref_i16)))
        mic_clip = int(np.sum(np.abs(mic_i16) >= 32400))
        ref_clip = int(np.sum(np.abs(ref_i16) >= 31800))
        if mic_clip >= 1 or ref_clip >= 2:
            self.clip_hangover = 4
        elif self.clip_hangover > 0:
            self.clip_hangover -= 1
        is_clipped = self.clip_hangover > 0

        od_inst = float(np.clip((ref_pk / 32768.0 - 0.35) / 0.65, 0.0, 1.0))
        self.overdrive_env = max(od_inst, 0.82 * self.overdrive_env)

        d_raw = mic_i16.astype(np.float32) / 32768.0
        x_raw = ref_i16.astype(np.float32) / 32768.0
        d_cur, self.mic_x1, self.mic_y1 = self._hpf(d_raw, self.mic_x1, self.mic_y1)
        x_cur, self.ref_x1, self.ref_y1 = self._hpf(x_raw, self.ref_x1, self.ref_y1)
        d_pow = float(np.mean(d_cur * d_cur))

        x_blk = np.concatenate([self.x_prev, x_cur])
        self.x_prev = x_cur.copy()
        X_cur = np.fft.rfft(x_blk).astype(np.complex64)
        X_cur_pow = (X_cur.real * X_cur.real + X_cur.imag * X_cur.imag).astype(np.float32)

        self.ring_idx = (self.ring_idx - 1) % B
        self.X_ring[self.ring_idx] = X_cur
        self.X_pow_ring[self.ring_idx] = X_cur_pow
        self.X_blk_pow[self.ring_idx] = float(np.sum(X_cur_pow)) / (N * N)
        far_active = float(np.max(self.X_blk_pow)) > 4e-6

        e_lin = d_cur
        y_hat = np.zeros(H, dtype=np.float32)

        if far_active:
            idxs = (self.ring_idx + np.arange(B)) % B
            X_ord = self.X_ring[idxs]
            Xp_ord = self.X_pow_ring[idxs]
            X_tot_pow = np.sum(Xp_ord, axis=0)
            X_ring_pk = np.max(Xp_ord, axis=0)
            PX_sum = np.sum(self.P_main * Xp_ord, axis=0)

            Y_main_f = np.sum(self.W_main * X_ord, axis=0)
            y_main = np.fft.irfft(Y_main_f, N)[H:].astype(np.float32)
            e_main = d_cur - y_main
            em_pow = float(np.mean(e_main * e_main))

            run_shad = (
                (not self.main_converged)
                or (self.far_active_frames < 35)
                or (self.shad_wake_hang > 0)
                or (((self.frame_idx & 3) == 0) and (self.err_main_sm > 0.25 * self.mic_pow_sm))
            )
            if (not run_shad) and (em_pow > 0.45 * d_pow) and (self.ne_prob_fb < 0.30) and (not is_clipped):
                self.shad_wake_hang = 20
                run_shad = True
            elif self.shad_wake_hang > 0:
                self.shad_wake_hang -= 1

            es_pow = em_pow
            e_shad = e_main
            y_shad = y_main
            if run_shad:
                Y_shad_f = np.sum(self.W_shad * X_ord[:BS], axis=0)
                y_shad = np.fft.irfft(Y_shad_f, N)[H:].astype(np.float32)
                e_shad = d_cur - y_shad
                es_pow = float(np.mean(e_shad * e_shad))

            self.mic_pow_sm = 0.80 * self.mic_pow_sm + 0.20 * d_pow
            self.err_main_sm = 0.80 * self.err_main_sm + 0.20 * em_pow
            self.err_shad_sm = (0.80 * self.err_shad_sm + 0.20 * es_pow) if run_shad else self.err_main_sm
            self.far_active_frames += 1

            if run_shad:
                x_reg = max(float(np.mean(X_tot_pow)) * 0.015, 5e-4)
                E_shad_f = np.fft.rfft(np.concatenate([np.zeros(H, dtype=np.float32), e_shad])).astype(np.complex64)
                mu_s = 0.65 if (es_pow / (d_pow + 1e-9)) < 1.4 else 0.20
                step_s = mu_s / (X_tot_pow + x_reg)
                self.W_shad += (step_s[None, :] * np.conj(X_ord[:BS])) * E_shad_f[None, :]

            do_main = not is_clipped
            if do_main:
                E_main_f = np.fft.rfft(np.concatenate([np.zeros(H, dtype=np.float32), e_main])).astype(np.complex64)
                em_bin = (E_main_f.real * E_main_f.real + E_main_f.imag * E_main_f.imag).astype(np.float32)
                self.S_ee_main = 0.65 * self.S_ee_main + 0.35 * em_bin
                dt_scale = 0.25 if not self.main_converged else (0.45 + 16.0 * (self.ne_prob_fb ** 2))
                max_step = 0.55 if self.main_converged else 0.85
                Psi_m = dt_scale * np.maximum(self.S_ee_main, em_bin) + 5e-5
                denom = PX_sum + Psi_m
                inv_d = 1.0 / denom
                tot_step = PX_sum * inv_d
                cap_m = np.where(tot_step > max_step, (max_step / (tot_step + 1e-12)) * inv_d, inv_d)
                mu_k = self.P_main * cap_m[None, :]
                self.W_main += (mu_k * np.conj(X_ord)) * E_main_f[None, :]
                p_post = self.P_main * np.maximum(1.0 - 0.5 * mu_k * Xp_ord, 0.02)
                A2 = 0.9990 * 0.9990
                self.P_main[:] = A2 * p_post + (1.0 - A2) * (self.W_main.real**2 + self.W_main.imag**2) + 1e-5

            if self.far_active_frames < 30:
                for c in range(2):
                    pidx = (self.frame_idx * 2 + c) % B
                    if run_shad and pidx < BS:
                        self._constrain(self.W_shad, pidx)
                    if do_main:
                        self._constrain(self.W_main, pidx)
            elif (self.frame_idx & 1) == 0:
                step_idx = self.frame_idx >> 1
                if run_shad:
                    if (step_idx & 1) == 0:
                        self._constrain(self.W_shad, (step_idx >> 1) % BS)
                    elif do_main:
                        self._constrain(self.W_main, (step_idx >> 1) % B)
                elif do_main:
                    self._constrain(self.W_main, step_idx % B)

            if run_shad:
                if self.err_shad_sm < 0.86 * self.err_main_sm and self.err_shad_sm < 0.90 * self.mic_pow_sm:
                    self.shad_win_cnt += 1
                    if self.shad_win_cnt >= 2:
                        self.W_main[:BS] = self.W_shad
                        self.W_main[BS:] = 0.0
                        self.P_main[:] = np.maximum(self.P_main, 0.06)
                        self.err_main_sm = self.err_shad_sm
                        self.shad_win_cnt = 0
                        self.main_converged = True
                else:
                    self.shad_win_cnt = 0

                if self.err_shad_sm > 1.55 * self.err_main_sm and self.err_shad_sm > 1.10 * self.mic_pow_sm:
                    self.W_shad[:] = self.W_main[:BS]
                    self.err_shad_sm = self.err_main_sm

            if self.err_main_sm < 0.65 * self.mic_pow_sm:
                self.main_converged = True

            if run_shad and es_pow < 0.88 * em_pow and es_pow < d_pow:
                e_lin, y_hat = e_shad, y_shad
            elif em_pow <= 1.02 * d_pow:
                e_lin, y_hat = e_main, y_main
        else:
            self.mic_pow_sm = 0.80 * self.mic_pow_sm + 0.20 * d_pow
            self.err_main_sm = 0.80 * self.err_main_sm + 0.20 * d_pow
            self.err_shad_sm = 0.80 * self.err_shad_sm + 0.20 * d_pow
            X_ring_pk = X_cur_pow

        self.frame_idx += 1

        # Sqrt-Hann WOLA Analysis (exact linearity Dw = Ew + Yw)
        e_win = np.concatenate([self.e_prev, e_lin]) * SQRT_HANN
        self.e_prev = e_lin.copy()
        Ew = np.fft.rfft(e_win).astype(np.complex64)

        if far_active or self.fe_hang > 0:
            y_win = np.concatenate([self.y_prev, y_hat]) * SQRT_HANN
            self.y_prev = y_hat.copy()
            Yw = np.fft.rfft(y_win).astype(np.complex64)
        else:
            self.y_prev[:] = 0.0
            Yw = np.zeros(K, dtype=np.complex64)
        Dw = Ew + Yw

        Ee = (Ew.real * Ew.real + Ew.imag * Ew.imag).astype(np.float32)
        Yy = (Yw.real * Yw.real + Yw.imag * Yw.imag).astype(np.float32)
        Dd = (Dw.real * Dw.real + Dw.imag * Dw.imag).astype(np.float32)

        self.S_yy_tail = np.maximum(Yy, 0.75 * self.S_yy_tail)
        self.S_xx_tail = np.maximum(X_ring_pk * 0.25, 0.75 * self.S_xx_tail)

        if not far_active and self.noise_init < 8:
            al = 1.0 / (self.noise_init + 1)
            self.noise_psd = (1.0 - al) * self.noise_psd + al * Ee
            self.noise_init += 1
        else:
            self.noise_psd = np.where(
                Ee < self.noise_psd,
                0.93 * self.noise_psd + 0.07 * Ee,
                0.9985 * self.noise_psd + 0.0015 * np.minimum(Ee, 2.0 * self.noise_psd),
            )

        if far_active:
            self.fe_hang = 10
        elif self.fe_hang > 0:
            self.fe_hang -= 1

        feats = np.empty(FEAT_DIM, dtype=np.float32)
        Ee_band = np.empty(N_BANDS, dtype=np.float32)
        eps = 1e-11
        for b in range(N_BANDS):
            k0, k1 = BAND_EDGES[b], BAND_EDGES[b + 1]
            eb = float(np.sum(Ee[k0:k1]))
            yb = float(np.sum(self.S_yy_tail[k0:k1]))
            xb = float(np.sum(self.S_xx_tail[k0:k1]))
            db = float(np.sum(Dd[k0:k1]))
            yb_inst = float(np.sum(Yy[k0:k1]))
            dot_dy = float(np.real(np.sum(Dw[k0:k1] * np.conj(Yw[k0:k1]))))
            rho_dy = float(np.clip(dot_dy / (np.sqrt(db * yb_inst) + 1e-11), -1.0, 1.0))

            Ee_band[b] = eb
            le = np.log10(eb + eps)
            ly = np.log10(yb + eps)
            lx = np.log10(xb + eps)
            ld = np.log10(db + eps)

            feats[0 * N_BANDS + b] = np.clip((le + 5.0) * 0.25, -2.0, 2.0)
            feats[1 * N_BANDS + b] = np.clip((le - ly) * 0.25, -2.0, 2.0)
            feats[2 * N_BANDS + b] = np.clip((le - lx) * 0.25, -2.0, 2.0)
            feats[3 * N_BANDS + b] = np.clip((ld - le) * 0.35, -1.0, 2.0)
            feats[4 * N_BANDS + b] = rho_dy

        e_low = float(np.sum(Ee[8:58]))
        e_high = float(np.sum(Ee[64:257]))
        y_low = float(np.sum(Yy[8:58]))
        x_low = float(np.sum(self.S_xx_tail[8:58]))
        self.y_low_env = max(y_low, 0.76 * self.y_low_env)
        self.x_low_env = max(x_low, 0.76 * self.x_low_env)
        e_tot = float(np.sum(Ee[4:]))
        n_tot = float(np.sum(self.noise_psd[4:]))

        feats[120] = np.clip((np.log10(e_low + eps) + 5.0) * 0.25, -2.0, 2.0)
        feats[121] = np.clip((np.log10(self.y_low_env + eps) + 5.0) * 0.25, -2.0, 2.0)
        feats[122] = np.clip((np.log10(self.x_low_env + eps) + 5.0) * 0.25, -2.0, 2.0)
        feats[123] = np.clip((np.log10(e_high + eps) - np.log10(self.y_low_env + eps)) * 0.25, -2.0, 2.0)
        feats[124] = np.clip((np.log10(e_high + eps) - np.log10(self.x_low_env + eps)) * 0.25, -2.0, 2.0)
        feats[125] = self.overdrive_env
        feats[126] = 1.0 if is_clipped else 0.0
        feats[127] = np.clip((np.log10(e_tot + eps) - np.log10(n_tot + eps)) * 0.25, -1.0, 2.5)

        return feats, Ew, Ee_band, self.noise_psd.copy(), far_active

    def synth_frame(self, Ew, band_gains, noise_psd, add_cni=True):
        g_bins = np.clip(interp_band_gains(band_gains), 0.001, 1.0).astype(np.float32)
        out_spec = Ew * g_bins
        if add_cni:
            cni_amp = np.sqrt(np.maximum(0.10 * noise_psd * (1.0 - g_bins * g_bins), 0.0))
            ph = self.rng.uniform(0.0, 2.0 * np.pi, self.K).astype(np.float32)
            cni = cni_amp * (np.cos(ph) + 1j * np.sin(ph))
            cni[0] = 0.0
            cni[-1] = 0.0
            out_spec = out_spec + cni.astype(np.complex64)
        out_blk = np.fft.irfft(out_spec, self.N).astype(np.float32) * SQRT_HANN
        out_pcm = self.out_ola + out_blk[:self.H]
        self.out_ola = out_blk[self.H:].copy()
        return np.clip(np.round(out_pcm * 32768.0), -32768, 32767).astype(np.int16)
