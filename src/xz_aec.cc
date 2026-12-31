#include "xiaozhi_aec.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#include <dl_rfft.h>
#elif defined(_WIN32)
#include <malloc.h>
#endif

#include "xz_aec_weights.h"

namespace {

constexpr int kHop = 256;  // 16 ms @ 16 kHz
constexpr int kNfft = 512;
constexpr int kNc = 256;
constexpr int kBins = 257;
constexpr int kBlocks = 8;      // 128 ms active linear tail
constexpr int kShadBlocks = 4;  // 64 ms fast-converging shadow filter
constexpr int kNBands = 24;
constexpr int kFeatDim = 128;
constexpr int kHid = 64;
constexpr float kPi = 3.14159265358979323846f;

#ifdef ESP_PLATFORM
// Safe input ceilings for ESP32-S3 dl_rfft_s16_hp_run / dl_irfft_s16_hp_run:
// - dl_fft2r_sc16_dif_hp_aes3_ uses shift 14/15 -> keep forward input <= 11000 (< 16384)
// - dl_rfft_pre_proc_sc16_aes3_ expands up to (2+2*sqrt(2))x -> keep inverse input <= 6000
constexpr float kFwdScale = 11000.0f;
constexpr float kInvHeadroom = 6000.0f;
#endif

static const int kBandEdges[kNBands + 1] = {
    0,  2,  4,  6,  8,  10,  12,  15,  18,  22,  26,  31,  37,
    44, 52, 62, 74, 88, 104, 123, 145, 170, 198, 227, 257,
};

struct Cplx {
    float r;
    float i;
};

struct Tap {
    float r;
    float i;
    float p;
};

static inline float maxf(float a, float b) { return a > b ? a : b; }
static inline float minf(float a, float b) { return a < b ? a : b; }
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline int32_t fast_roundi(float x) {
#if defined(CONFIG_IDF_TARGET_ESP32S3) && CONFIG_IDF_TARGET_ESP32S3
    int32_t r;
    __asm__("round.s %0, %1, 0" : "=r"(r) : "f"(x));
    return r;
#else
    return static_cast<int32_t>(x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
#endif
}

#ifdef ESP_PLATFORM
static inline float pow2f_fast(int exp) {
    if (exp < -126)
        return 0.0f;
    if (exp > 127)
        exp = 127;
    uint32_t u = static_cast<uint32_t>(exp + 127) << 23;
    float v;
    memcpy(&v, &u, 4);
    return v;
}
#endif

static inline float fast_log10f(float x) {
    if (x <= 1e-30f)
        return -30.0f;
    uint32_t u;
    memcpy(&u, &x, 4);
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
    u = (u & 0x007FFFFFu) | 0x3F800000u;
    float m;
    memcpy(&m, &u, 4);
    float p = m - 1.0f;
    float log2_m = p * (1.4425449f + p * (-0.7181452f + p * (0.4575491f - 0.1819514f * p)));
    return (static_cast<float>(e) + log2_m) * 0.3010299957f;
}

static inline float fast_rsqrtf(float x) {
    if (x <= 1e-30f)
        return 1e15f;
    float xhalf = 0.5f * x;
    uint32_t i;
    memcpy(&i, &x, 4);
    i = 0x5f375a86u - (i >> 1);
    float y;
    memcpy(&y, &i, 4);
    y = y * (1.5f - xhalf * y * y);
    return y;
}

static inline float fast_sqrtf(float x) { return x <= 1e-30f ? 0.0f : (x * fast_rsqrtf(x)); }

static inline float lut_sigmoid(const float* __restrict__ lut, float x) {
    if (!(x > -8.0f))
        return (x == x) ? 0.00033535f : 0.5f;
    if (x >= 8.0f)
        return 0.99966465f;
    float pos = (x + 8.0f) * 16.0f;
    int idx = static_cast<int>(pos);
    if (idx >= 256)
        return lut[256];
    float frac = pos - static_cast<float>(idx);
    return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
}

static inline float lut_tanh(const float* __restrict__ lut, float x) {
    return 2.0f * lut_sigmoid(lut, 2.0f * x) - 1.0f;
}

static void quantize_f32_to_s8(const float* __restrict__ x, int n, int8_t* __restrict__ xq,
                               float& scale_out) {
    float mx = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > mx)
            mx = a;
    }
    scale_out = mx * (1.0f / 127.0f);
    float inv = 127.0f / mx;
    for (int i = 0; i < n; ++i) {
        int32_t iv = fast_roundi(x[i] * inv);
        if (iv > 127)
            iv = 127;
        else if (iv < -127)
            iv = -127;
        xq[i] = static_cast<int8_t>(iv);
    }
}

// Fused 1-cycle ESP32-S3 PIE SIMD int8xint8 matvec for in_dim == 64 (zero x reloads!)
static void matvec_s8_in64(const int8_t* __restrict__ W_q, const float* __restrict__ W_s,
                           const float* __restrict__ bias, const int8_t* __restrict__ xq, float sx,
                           int out_dim, float* __restrict__ out) {
#if defined(CONFIG_IDF_TARGET_ESP32S3) && CONFIG_IDF_TARGET_ESP32S3
    const int8_t* px = xq;
    const int8_t* pw = W_q;
    __asm__ volatile(
        "ee.vld.128.ip q0, %[px], 16\n\t"
        "ee.vld.128.ip q1, %[px], 16\n\t"
        "ee.vld.128.ip q2, %[px], 16\n\t"
        "ee.vld.128.ip q3, %[px], 16\n\t"
        "ee.vld.128.ip q4, %[pw], 16\n\t"
        : [px] "+r"(px), [pw] "+r"(pw)
        :
        : "memory");
    for (int r = 0; r < out_dim; ++r) {
        int32_t acc;
        __asm__ volatile(
            "ee.zero.accx\n\t"
            "ee.vmulas.s8.accx.ld.ip q4, %[pw], 16, q4, q0\n\t"
            "ee.vmulas.s8.accx.ld.ip q4, %[pw], 16, q4, q1\n\t"
            "ee.vmulas.s8.accx.ld.ip q4, %[pw], 16, q4, q2\n\t"
            "ee.vmulas.s8.accx.ld.ip q4, %[pw], 16, q4, q3\n\t"
            "rur.accx_0 %[acc]\n\t"
            : [acc] "=r"(acc), [pw] "+r"(pw)
            :
            : "memory");
        out[r] = static_cast<float>(acc) * (sx * W_s[r]) + bias[r];
    }
#else
    for (int r = 0; r < out_dim; ++r) {
        const int8_t* wr = W_q + r * 64;
        int32_t acc = 0;
        for (int i = 0; i < 64; ++i)
            acc += static_cast<int32_t>(wr[i]) * static_cast<int32_t>(xq[i]);
        out[r] = static_cast<float>(acc) * (sx * W_s[r]) + bias[r];
    }
#endif
}

// Fused 1-cycle ESP32-S3 PIE SIMD int8xint8 matvec for in_dim == 128
static void matvec_s8_in128(const int8_t* __restrict__ W_q, const float* __restrict__ W_s,
                            const float* __restrict__ bias, const int8_t* __restrict__ xq, float sx,
                            int out_dim, float* __restrict__ out) {
#if defined(CONFIG_IDF_TARGET_ESP32S3) && CONFIG_IDF_TARGET_ESP32S3
    const int8_t* px = xq;
    const int8_t* pw = W_q;
    const int8_t* px6 = xq + 96;
    const int8_t* px7 = xq + 112;
    __asm__ volatile(
        "ee.vld.128.ip q0, %[px], 16\n\t"
        "ee.vld.128.ip q1, %[px], 16\n\t"
        "ee.vld.128.ip q2, %[px], 16\n\t"
        "ee.vld.128.ip q3, %[px], 16\n\t"
        "ee.vld.128.ip q4, %[px], 16\n\t"
        "ee.vld.128.ip q5, %[px], 16\n\t"
        "ee.vld.128.ip q7, %[pw], 16\n\t"
        : [px] "+r"(px), [pw] "+r"(pw)
        :
        : "memory");
    for (int r = 0; r < out_dim; ++r) {
        int32_t acc;
        __asm__ volatile(
            "ee.zero.accx\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q0\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q1\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q2\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q3\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q4\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q5\n\t"
            "ee.vld.128.ip q6, %[px6], 0\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q6\n\t"
            "ee.vld.128.ip q6, %[px7], 0\n\t"
            "ee.vmulas.s8.accx.ld.ip q7, %[pw], 16, q7, q6\n\t"
            "rur.accx_0 %[acc]\n\t"
            : [acc] "=r"(acc), [pw] "+r"(pw), [px6] "+r"(px6), [px7] "+r"(px7)
            :
            : "memory");
        out[r] = static_cast<float>(acc) * (sx * W_s[r]) + bias[r];
    }
#else
    for (int r = 0; r < out_dim; ++r) {
        const int8_t* wr = W_q + r * 128;
        int32_t acc = 0;
        for (int i = 0; i < 128; ++i)
            acc += static_cast<int32_t>(wr[i]) * static_cast<int32_t>(xq[i]);
        out[r] = static_cast<float>(acc) * (sx * W_s[r]) + bias[r];
    }
#endif
}

static void* alloc_mem(size_t bytes, bool prefer_internal) {
#ifdef ESP_PLATFORM
    uint32_t caps = prefer_internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : MALLOC_CAP_SPIRAM;
    void* p = heap_caps_aligned_calloc(16, 1, bytes, caps);
    if (!p)
        p = heap_caps_aligned_calloc(16, 1, bytes, MALLOC_CAP_8BIT);
    return p;
#else
    (void)prefer_internal;
    size_t aligned_bytes = (bytes + 15u) & ~size_t{15u};
    void* p = nullptr;
#if defined(_WIN32)
    p = _aligned_malloc(aligned_bytes, 16);
#else
    if (posix_memalign(&p, 16, aligned_bytes) != 0)
        return nullptr;
#endif
    if (p)
        memset(p, 0, aligned_bytes);
    return p;
#endif
}

static void free_mem(void* p) {
    if (!p)
        return;
#ifdef ESP_PLATFORM
    heap_caps_free(p);
#elif defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#ifndef ESP_PLATFORM
// Portable 512-point real FFT/IRFFT via 256-point radix-2 complex FFT (zero external deps).
struct HostRfft512 {
    Cplx tw_fft[kNc / 2];  // exp(-j * 2*pi*k / 256)
    Cplx tw_rfft[kNc];     // exp(-j * 2*pi*k / 512)
    uint8_t bitrev[kNc];
};

static void host_rfft512_init(HostRfft512* h) {
    for (int k = 0; k < kNc / 2; ++k) {
        double ang = -2.0 * static_cast<double>(kPi) * static_cast<double>(k) / kNc;
        h->tw_fft[k] = {static_cast<float>(cos(ang)), static_cast<float>(sin(ang))};
    }
    for (int k = 0; k < kNc; ++k) {
        double ang = -2.0 * static_cast<double>(kPi) * static_cast<double>(k) / kNfft;
        h->tw_rfft[k] = {static_cast<float>(cos(ang)), static_cast<float>(sin(ang))};
    }
    for (int i = 0; i < kNc; ++i) {
        uint8_t r = 0;
        for (int b = 0; b < 8; ++b)
            r = static_cast<uint8_t>((r << 1) | ((i >> b) & 1));
        h->bitrev[i] = r;
    }
}

static void host_fft256(const HostRfft512* h, Cplx* a, bool inverse) {
    for (int i = 0; i < kNc; ++i) {
        int j = h->bitrev[i];
        if (i < j) {
            Cplx t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (int len = 2; len <= kNc; len <<= 1) {
        int half = len >> 1;
        int step = kNc / len;
        for (int i = 0; i < kNc; i += len) {
            for (int j = 0; j < half; ++j) {
                Cplx w = h->tw_fft[j * step];
                if (inverse)
                    w.i = -w.i;
                Cplx u = a[i + j];
                Cplx v = a[i + j + half];
                float tr = w.r * v.r - w.i * v.i;
                float ti = w.r * v.i + w.i * v.r;
                a[i + j] = {u.r + tr, u.i + ti};
                a[i + j + half] = {u.r - tr, u.i - ti};
            }
        }
    }
    if (inverse) {
        constexpr float kInvN = 1.0f / static_cast<float>(kNc);
        for (int i = 0; i < kNc; ++i) {
            a[i].r *= kInvN;
            a[i].i *= kInvN;
        }
    }
}

static void host_rfft512(const HostRfft512* h, const float* in512, Cplx* out257) {
    Cplx z[kNc];
    for (int n = 0; n < kNc; ++n) {
        z[n] = {in512[2 * n], in512[2 * n + 1]};
    }
    host_fft256(h, z, false);
    out257[0] = {z[0].r + z[0].i, 0.0f};
    out257[kNc] = {z[0].r - z[0].i, 0.0f};
    for (int k = 1; k < kNc; ++k) {
        Cplx zk = z[k];
        Cplx zc = z[kNc - k];
        float er = 0.5f * (zk.r + zc.r);
        float ei = 0.5f * (zk.i - zc.i);
        float or_ = 0.5f * (zk.i + zc.i);
        float oi = -0.5f * (zk.r - zc.r);
        Cplx w = h->tw_rfft[k];
        out257[k] = {er + (w.r * or_ - w.i * oi), ei + (w.r * oi + w.i * or_)};
    }
}

static void host_irfft512(const HostRfft512* h, const Cplx* in257, float* out512) {
    Cplx z[kNc];
    z[0] = {0.5f * (in257[0].r + in257[kNc].r), 0.5f * (in257[0].r - in257[kNc].r)};
    for (int k = 1; k < kNc; ++k) {
        Cplx xk = in257[k];
        Cplx xc = in257[kNc - k];
        float er = 0.5f * (xk.r + xc.r);
        float ei = 0.5f * (xk.i - xc.i);
        float dr = 0.5f * (xk.r - xc.r);
        float di = 0.5f * (xk.i + xc.i);
        Cplx w = h->tw_rfft[k];  // conjugate gives exp(+j*2*pi*k/512)
        float or_ = dr * w.r + di * w.i;
        float oi = di * w.r - dr * w.i;
        // z[k] = E[k] + j * O[k]
        z[k] = {er - oi, ei + or_};
    }
    host_fft256(h, z, true);
    for (int n = 0; n < kNc; ++n) {
        out512[2 * n] = z[n].r;
        out512[2 * n + 1] = z[n].i;
    }
}
#endif

struct RamWeightsQ {
    alignas(16) int8_t fc_in_q[sizeof(k_fc_in_weight_q)];
    alignas(16) int8_t gru1_ih_q[sizeof(k_gru1_weight_ih_l0_q)];
    alignas(16) int8_t gru1_hh_q[sizeof(k_gru1_weight_hh_l0_q)];
    alignas(16) int8_t gru2_ih_q[sizeof(k_gru2_weight_ih_l0_q)];
    alignas(16) int8_t gru2_hh_q[sizeof(k_gru2_weight_hh_l0_q)];
    alignas(16) int8_t fc_out_q[sizeof(k_fc_out_weight_q)];
    alignas(16) int8_t _prefetch_guard[16];
};

struct RamWeightsSB {
    float fc_in_s[sizeof(k_fc_in_weight_s) / sizeof(float)];
    float fc_in_b[sizeof(k_fc_in_bias) / sizeof(float)];
    float gru1_ih_s[sizeof(k_gru1_weight_ih_l0_s) / sizeof(float)];
    float gru1_ih_b[sizeof(k_gru1_bias_ih_l0) / sizeof(float)];
    float gru1_hh_s[sizeof(k_gru1_weight_hh_l0_s) / sizeof(float)];
    float gru1_hh_b[sizeof(k_gru1_bias_hh_l0) / sizeof(float)];
    float gru2_ih_s[sizeof(k_gru2_weight_ih_l0_s) / sizeof(float)];
    float gru2_ih_b[sizeof(k_gru2_bias_ih_l0) / sizeof(float)];
    float gru2_hh_s[sizeof(k_gru2_weight_hh_l0_s) / sizeof(float)];
    float gru2_hh_b[sizeof(k_gru2_bias_hh_l0) / sizeof(float)];
    float fc_out_s[sizeof(k_fc_out_weight_s) / sizeof(float)];
    float fc_out_b[sizeof(k_fc_out_bias) / sizeof(float)];
};

}  // namespace

struct xz_aec_s {
    xz_aec_mem_mode_t mem_mode;
    bool enable_cni;
    float gain_floor_fe;

#ifdef ESP_PLATFORM
    dl_fft_s16_t* rfft_s16;
#else
    HostRfft512 host_rfft;
#endif
    RamWeightsQ* ram_wq;
    RamWeightsSB*
        ram_sb;  // Placed in PSRAM for LEAN_SRAM (~38 KB SRAM), SRAM for BALANCED/ALL_SRAM

    // Compact static LUTs (~3.1 KB)
    float sqrt_hann_half[kHop];
    float sigmoid_lut[257];
    float cni_cos[64];
    float cni_sin[64];
    uint8_t bin_b0[kBins];
    uint8_t bin_b1[kBins];
    float bin_w1[kBins];

    // Adaptive filter buffers:
    // X_ring_s16 (8.0 KB) lives in SRAM; WP_main (24.1 KB) fits inside 32 KB L1 DCache!
    int16_t X_ring_s16[kBlocks][kNfft];
    float X_scale[kBlocks];
    float X_blk_pow[kBlocks];
    Tap* WP_main;
    Cplx* W_shad;

    // Runtime state (cleared by xz_aec_reset)
    float mic_x1, mic_y1, ref_x1, ref_y1;
    int clip_hangover;
    float overdrive_env;

    float x_prev[kHop];
    int ring_idx;

    float S_ee_main[kBins];
    float err_main_sm, err_shad_sm, mic_pow_sm;
    int shad_win_cnt;
    int shad_wake_hang;
    bool main_converged;
    int far_active_frames;
    int idle_frames;
    bool was_idle_bypass;
    int frame_idx;

    float e_prev[kHop];
    float y_prev[kHop];
    float out_ola[kHop];

    float S_yy_tail[kBins];
    float S_xx_tail[kBins];
    float noise_psd[kBins];
    int noise_init;
    float y_low_env, x_low_env;

    float h1[kHid];
    float h2[kHid];
    float ne_prob;
    float prev_gains[kNBands];
    int fe_hang;
    uint32_t rng_state;
    xz_aec_state_t last_state;

    // Reusable internal-SRAM scratch (keeps caller stack frames < 300 bytes!)
    alignas(16) int16_t fft_s16[kNfft];
    float d_cur[kHop];
    float y_main[kHop];
    float e_main[kHop];
    float y_shad[kHop];
    float e_shad[kHop];
    Cplx cbuf0[kBins];
    Cplx cbuf1[kBins];
    float fbuf1[kBins];
    union {
        struct {
            Cplx e_shad_f[kBins];
            float x_tot_pow[kBins];
            float px_sum[kBins];
        } lin;
        struct {
            float feats[kFeatDim];
            float nn_gi[3 * kHid];
            float nn_gh[3 * kHid];
            float nn_z[kHid];
            float nn_tmp[kHid];
            float band_gains[kNBands];
            float logits[kNBands + 1];
            alignas(16) int8_t qbuf_in[kFeatDim];
            alignas(16) int8_t qbuf_h[kHid];
        } nn;
    } scratch;
};

#ifdef ESP_PLATFORM
static void rfft512_halves_to_s16(xz_aec_t* __restrict__ st, const float* __restrict__ h0,
                                  const float* __restrict__ h1, int16_t* __restrict__ out_q,
                                  float& out_scale) {
    float mx = 0.0f;
    for (int i = 0; i < kHop; ++i) {
        float a = fabsf(h0[i]);
        float b = fabsf(h1[i]);
        if (a > mx)
            mx = a;
        if (b > mx)
            mx = b;
    }
    if (mx <= 1e-20f) {
        memset(out_q, 0, kNfft * sizeof(int16_t));
        out_scale = 0.0f;
        return;
    }
    int16_t* __restrict__ q = st->fft_s16;
    float inv = kFwdScale / mx;
    for (int i = 0; i < kHop; ++i) {
        q[i] = static_cast<int16_t>(fast_roundi(h0[i] * inv));
        q[kHop + i] = static_cast<int16_t>(fast_roundi(h1[i] * inv));
    }
    int out_exp = 0;
    dl_rfft_s16_hp_run(st->rfft_s16, q, 0, &out_exp);
    memcpy(out_q, q, kNfft * sizeof(int16_t));
    out_scale = (mx * (1.0f / kFwdScale)) * pow2f_fast(out_exp);
}

static void rfft512_wola(xz_aec_t* __restrict__ st, const float* __restrict__ prev,
                         const float* __restrict__ cur, Cplx* __restrict__ out_bins) {
    const float* __restrict__ win = st->sqrt_hann_half;
    float mx = 0.0f;
    if (cur) {
        for (int i = 0; i < kHop; ++i) {
            float a = fabsf(prev[i] * win[i]);
            float b = fabsf(cur[i] * win[kHop - 1 - i]);
            if (a > mx)
                mx = a;
            if (b > mx)
                mx = b;
        }
    } else {
        for (int i = 0; i < kHop; ++i) {
            float a = fabsf(prev[i] * win[i]);
            if (a > mx)
                mx = a;
        }
    }
    if (mx <= 1e-20f) {
        memset(out_bins, 0, kBins * sizeof(Cplx));
        return;
    }
    int16_t* __restrict__ q = st->fft_s16;
    float inv = kFwdScale / mx;
    if (cur) {
        for (int i = 0; i < kHop; ++i) {
            q[i] = static_cast<int16_t>(fast_roundi(prev[i] * win[i] * inv));
            q[kHop + i] = static_cast<int16_t>(fast_roundi(cur[i] * win[kHop - 1 - i] * inv));
        }
    } else {
        for (int i = 0; i < kHop; ++i) {
            q[i] = static_cast<int16_t>(fast_roundi(prev[i] * win[i] * inv));
        }
        memset(q + kHop, 0, kHop * sizeof(int16_t));
    }
    int out_exp = 0;
    dl_rfft_s16_hp_run(st->rfft_s16, q, 0, &out_exp);
    float scale = (mx * (1.0f / kFwdScale)) * pow2f_fast(out_exp);
    out_bins[0].r = static_cast<float>(q[0]) * scale;
    out_bins[0].i = 0.0f;
    out_bins[kNc].r = static_cast<float>(q[1]) * scale;
    out_bins[kNc].i = 0.0f;
    for (int k = 1; k < kNc; ++k) {
        out_bins[k].r = static_cast<float>(q[2 * k]) * scale;
        out_bins[k].i = static_cast<float>(q[2 * k + 1]) * scale;
    }
}

static void rfft512_zero_pad(xz_aec_t* __restrict__ st, const float* __restrict__ cur256,
                             Cplx* __restrict__ out_bins) {
    float mx = 0.0f;
    for (int i = 0; i < kHop; ++i) {
        float a = fabsf(cur256[i]);
        if (a > mx)
            mx = a;
    }
    if (mx <= 1e-20f) {
        memset(out_bins, 0, kBins * sizeof(Cplx));
        return;
    }
    int16_t* __restrict__ q = st->fft_s16;
    memset(q, 0, kHop * sizeof(int16_t));
    float inv = kFwdScale / mx;
    for (int i = 0; i < kHop; ++i) {
        q[kHop + i] = static_cast<int16_t>(fast_roundi(cur256[i] * inv));
    }
    int out_exp = 0;
    dl_rfft_s16_hp_run(st->rfft_s16, q, 0, &out_exp);
    float scale = (mx * (1.0f / kFwdScale)) * pow2f_fast(out_exp);
    out_bins[0].r = static_cast<float>(q[0]) * scale;
    out_bins[0].i = 0.0f;
    out_bins[kNc].r = static_cast<float>(q[1]) * scale;
    out_bins[kNc].i = 0.0f;
    for (int k = 1; k < kNc; ++k) {
        out_bins[k].r = static_cast<float>(q[2 * k]) * scale;
        out_bins[k].i = static_cast<float>(q[2 * k + 1]) * scale;
    }
}

static float irfft512_to_s16(xz_aec_t* __restrict__ st, const Cplx* __restrict__ in_bins) {
    float mx = maxf(fabsf(in_bins[0].r), fabsf(in_bins[kNc].r));
    for (int k = 1; k < kNc; ++k) {
        float ar = fabsf(in_bins[k].r);
        float ai = fabsf(in_bins[k].i);
        if (ar > mx)
            mx = ar;
        if (ai > mx)
            mx = ai;
    }
    int16_t* __restrict__ q = st->fft_s16;
    if (mx <= 1e-20f) {
        memset(q, 0, kNfft * sizeof(int16_t));
        return 0.0f;
    }
    float inv = kInvHeadroom / mx;
    q[0] = static_cast<int16_t>(fast_roundi(in_bins[0].r * inv));
    q[1] = static_cast<int16_t>(fast_roundi(in_bins[kNc].r * inv));
    for (int k = 1; k < kNc; ++k) {
        q[2 * k] = static_cast<int16_t>(fast_roundi(in_bins[k].r * inv));
        q[2 * k + 1] = static_cast<int16_t>(fast_roundi(in_bins[k].i * inv));
    }
    int out_exp = 0;
    dl_irfft_s16_hp_run(st->rfft_s16, q, 0, &out_exp);
    return (mx * (1.0f / kInvHeadroom)) * pow2f_fast(out_exp);
}

static void irfft512_second_half(xz_aec_t* __restrict__ st, const Cplx* __restrict__ in_bins,
                                 float* __restrict__ out256) {
    float scale = irfft512_to_s16(st, in_bins);
    if (scale == 0.0f) {
        memset(out256, 0, kHop * sizeof(float));
        return;
    }
    const int16_t* __restrict__ q = st->fft_s16 + kHop;
    for (int i = 0; i < kHop; ++i) {
        out256[i] = static_cast<float>(q[i]) * scale;
    }
}

static void constrain_s16_core(xz_aec_t* __restrict__ st, float mx, float& out_scale) {
    int16_t* __restrict__ q = st->fft_s16;
    int exp1 = 0, exp2 = 0;
    dl_irfft_s16_hp_run(st->rfft_s16, q, 0, &exp1);
    memset(q + kHop, 0, kHop * sizeof(int16_t));
    int32_t max_q = 0;
    for (int i = 0; i < kHop; ++i) {
        int32_t a = q[i] < 0 ? -static_cast<int32_t>(q[i]) : static_cast<int32_t>(q[i]);
        if (a > max_q)
            max_q = a;
    }
    int lshift = 0;
    if (max_q > 11000) {
        for (int i = 0; i < kHop; ++i)
            q[i] = static_cast<int16_t>(q[i] >> 1);
        lshift = -1;
    } else if (max_q > 0) {
        while ((max_q << (lshift + 1)) <= 11000 && lshift < 14)
            ++lshift;
        if (lshift > 0) {
            for (int i = 0; i < kHop; ++i)
                q[i] = static_cast<int16_t>(static_cast<uint32_t>(static_cast<int32_t>(q[i]))
                                            << lshift);
        }
    }
    dl_rfft_s16_hp_run(st->rfft_s16, q, exp1 - lshift, &exp2);
    out_scale = (mx * (1.0f / kInvHeadroom)) * pow2f_fast(exp2);
}

static void constrain_cplx(xz_aec_t* __restrict__ st, Cplx* __restrict__ W_part) {
    float mx = maxf(fabsf(W_part[0].r), fabsf(W_part[kNc].r));
    for (int k = 1; k < kNc; ++k) {
        float ar = fabsf(W_part[k].r);
        float ai = fabsf(W_part[k].i);
        if (ar > mx)
            mx = ar;
        if (ai > mx)
            mx = ai;
    }
    if (mx <= 1e-20f)
        return;
    int16_t* __restrict__ q = st->fft_s16;
    float inv = kInvHeadroom / mx;
    q[0] = static_cast<int16_t>(fast_roundi(W_part[0].r * inv));
    q[1] = static_cast<int16_t>(fast_roundi(W_part[kNc].r * inv));
    for (int k = 1; k < kNc; ++k) {
        q[2 * k] = static_cast<int16_t>(fast_roundi(W_part[k].r * inv));
        q[2 * k + 1] = static_cast<int16_t>(fast_roundi(W_part[k].i * inv));
    }
    float scale = 0.0f;
    constrain_s16_core(st, mx, scale);
    W_part[0].r = static_cast<float>(q[0]) * scale;
    W_part[0].i = 0.0f;
    W_part[kNc].r = static_cast<float>(q[1]) * scale;
    W_part[kNc].i = 0.0f;
    for (int k = 1; k < kNc; ++k) {
        W_part[k].r = static_cast<float>(q[2 * k]) * scale;
        W_part[k].i = static_cast<float>(q[2 * k + 1]) * scale;
    }
}

static void constrain_tap(xz_aec_t* __restrict__ st, Tap* __restrict__ WP_part) {
    float mx = maxf(fabsf(WP_part[0].r), fabsf(WP_part[kNc].r));
    for (int k = 1; k < kNc; ++k) {
        float ar = fabsf(WP_part[k].r);
        float ai = fabsf(WP_part[k].i);
        if (ar > mx)
            mx = ar;
        if (ai > mx)
            mx = ai;
    }
    if (mx <= 1e-20f)
        return;
    int16_t* __restrict__ q = st->fft_s16;
    float inv = kInvHeadroom / mx;
    q[0] = static_cast<int16_t>(fast_roundi(WP_part[0].r * inv));
    q[1] = static_cast<int16_t>(fast_roundi(WP_part[kNc].r * inv));
    for (int k = 1; k < kNc; ++k) {
        q[2 * k] = static_cast<int16_t>(fast_roundi(WP_part[k].r * inv));
        q[2 * k + 1] = static_cast<int16_t>(fast_roundi(WP_part[k].i * inv));
    }
    float scale = 0.0f;
    constrain_s16_core(st, mx, scale);
    WP_part[0].r = static_cast<float>(q[0]) * scale;
    WP_part[0].i = 0.0f;
    WP_part[kNc].r = static_cast<float>(q[1]) * scale;
    WP_part[kNc].i = 0.0f;
    for (int k = 1; k < kNc; ++k) {
        WP_part[k].r = static_cast<float>(q[2 * k]) * scale;
        WP_part[k].i = static_cast<float>(q[2 * k + 1]) * scale;
    }
}
#else
static void rfft512_halves_to_s16(xz_aec_t* __restrict__ st, const float* __restrict__ h0,
                                  const float* __restrict__ h1, int16_t* __restrict__ out_q,
                                  float& out_scale) {
    float in512[kNfft];
    memcpy(in512, h0, kHop * sizeof(float));
    memcpy(in512 + kHop, h1, kHop * sizeof(float));
    Cplx bins[kBins];
    host_rfft512(&st->host_rfft, in512, bins);
    float mx = maxf(fabsf(bins[0].r), fabsf(bins[kNc].r));
    for (int k = 1; k < kNc; ++k) {
        float ar = fabsf(bins[k].r);
        float ai = fabsf(bins[k].i);
        if (ar > mx)
            mx = ar;
        if (ai > mx)
            mx = ai;
    }
    if (mx <= 1e-20f) {
        memset(out_q, 0, kNfft * sizeof(int16_t));
        out_scale = 0.0f;
        return;
    }
    float inv = 32000.0f / mx;
    out_q[0] = static_cast<int16_t>(fast_roundi(bins[0].r * inv));
    out_q[1] = static_cast<int16_t>(fast_roundi(bins[kNc].r * inv));
    for (int k = 1; k < kNc; ++k) {
        out_q[2 * k] = static_cast<int16_t>(fast_roundi(bins[k].r * inv));
        out_q[2 * k + 1] = static_cast<int16_t>(fast_roundi(bins[k].i * inv));
    }
    out_scale = mx * (1.0f / 32000.0f);
}

static void rfft512_wola(xz_aec_t* __restrict__ st, const float* __restrict__ prev,
                         const float* __restrict__ cur, Cplx* __restrict__ out_bins) {
    const float* __restrict__ win = st->sqrt_hann_half;
    float in512[kNfft];
    if (cur) {
        for (int i = 0; i < kHop; ++i) {
            in512[i] = prev[i] * win[i];
            in512[kHop + i] = cur[i] * win[kHop - 1 - i];
        }
    } else {
        for (int i = 0; i < kHop; ++i)
            in512[i] = prev[i] * win[i];
        memset(in512 + kHop, 0, kHop * sizeof(float));
    }
    host_rfft512(&st->host_rfft, in512, out_bins);
}

static void rfft512_zero_pad(xz_aec_t* __restrict__ st, const float* __restrict__ cur256,
                             Cplx* __restrict__ out_bins) {
    float in512[kNfft];
    memset(in512, 0, kHop * sizeof(float));
    memcpy(in512 + kHop, cur256, kHop * sizeof(float));
    host_rfft512(&st->host_rfft, in512, out_bins);
}

static float irfft512_to_s16(xz_aec_t* __restrict__ st, const Cplx* __restrict__ in_bins) {
    float out512[kNfft];
    host_irfft512(&st->host_rfft, in_bins, out512);
    float mx = 0.0f;
    for (int i = 0; i < kNfft; ++i) {
        float a = fabsf(out512[i]);
        if (a > mx)
            mx = a;
    }
    int16_t* __restrict__ q = st->fft_s16;
    if (mx <= 1e-20f) {
        memset(q, 0, kNfft * sizeof(int16_t));
        return 0.0f;
    }
    float inv = 32000.0f / mx;
    for (int i = 0; i < kNfft; ++i)
        q[i] = static_cast<int16_t>(fast_roundi(out512[i] * inv));
    return mx * (1.0f / 32000.0f);
}

static void irfft512_second_half(xz_aec_t* __restrict__ st, const Cplx* __restrict__ in_bins,
                                 float* __restrict__ out256) {
    float out512[kNfft];
    host_irfft512(&st->host_rfft, in_bins, out512);
    memcpy(out256, out512 + kHop, kHop * sizeof(float));
}

static void constrain_cplx(xz_aec_t* __restrict__ st, Cplx* __restrict__ W_part) {
    float h[kNfft];
    host_irfft512(&st->host_rfft, W_part, h);
    memset(h + kHop, 0, kHop * sizeof(float));
    host_rfft512(&st->host_rfft, h, W_part);
}

static void constrain_tap(xz_aec_t* __restrict__ st, Tap* __restrict__ WP_part) {
    Cplx tmp[kBins];
    for (int k = 0; k < kBins; ++k)
        tmp[k] = {WP_part[k].r, WP_part[k].i};
    float h[kNfft];
    host_irfft512(&st->host_rfft, tmp, h);
    memset(h + kHop, 0, kHop * sizeof(float));
    host_rfft512(&st->host_rfft, h, tmp);
    for (int k = 0; k < kBins; ++k) {
        WP_part[k].r = tmp[k].r;
        WP_part[k].i = tmp[k].i;
    }
}
#endif

static void gru_step_s8(xz_aec_t* __restrict__ st, const float* __restrict__ x,
                        float* __restrict__ h, const int8_t* W_ih_q, const float* W_ih_s,
                        const float* b_ih, const int8_t* W_hh_q, const float* W_hh_s,
                        const float* b_hh) {
    float sx = 1.0f, sh = 1.0f;
    auto& nn = st->scratch.nn;
    quantize_f32_to_s8(x, kHid, nn.qbuf_in, sx);
    quantize_f32_to_s8(h, kHid, nn.qbuf_h, sh);

    matvec_s8_in64(W_ih_q, W_ih_s, b_ih, nn.qbuf_in, sx, 3 * kHid, nn.nn_gi);
    matvec_s8_in64(W_hh_q, W_hh_s, b_hh, nn.qbuf_h, sh, 3 * kHid, nn.nn_gh);

    const float* __restrict__ lut = st->sigmoid_lut;
    for (int i = 0; i < kHid; ++i) {
        float r = lut_sigmoid(lut, nn.nn_gi[i] + nn.nn_gh[i]);
        float z = lut_sigmoid(lut, nn.nn_gi[kHid + i] + nn.nn_gh[kHid + i]);
        float n = lut_tanh(lut, nn.nn_gi[2 * kHid + i] + r * nn.nn_gh[2 * kHid + i]);
        h[i] = (1.0f - z) * n + z * h[i];
    }
}

extern "C" {

void xz_aec_reset(xz_aec_t* st) {
    if (!st)
        return;

    memset(st->X_ring_s16, 0, sizeof(st->X_ring_s16));
    memset(st->X_scale, 0, sizeof(st->X_scale));
    memset(st->X_blk_pow, 0, sizeof(st->X_blk_pow));
    memset(st->WP_main, 0, static_cast<size_t>(kBlocks) * kBins * sizeof(Tap));
    for (int i = 0; i < kBlocks * kBins; ++i)
        st->WP_main[i].p = 2.0f;
    memset(st->W_shad, 0, static_cast<size_t>(kShadBlocks) * kBins * sizeof(Cplx));

    st->mic_x1 = st->mic_y1 = st->ref_x1 = st->ref_y1 = 0.0f;
    st->clip_hangover = 0;
    st->overdrive_env = 0.0f;

    memset(st->x_prev, 0, sizeof(st->x_prev));
    st->ring_idx = 0;

    memset(st->S_ee_main, 0, sizeof(st->S_ee_main));
    st->err_main_sm = 1e-8f;
    st->err_shad_sm = 1e-8f;
    st->mic_pow_sm = 1e-8f;
    st->shad_win_cnt = 0;
    st->shad_wake_hang = 0;
    st->main_converged = false;
    st->far_active_frames = 0;
    st->idle_frames = 0;
    st->was_idle_bypass = false;
    st->frame_idx = 0;

    memset(st->e_prev, 0, sizeof(st->e_prev));
    memset(st->y_prev, 0, sizeof(st->y_prev));
    memset(st->out_ola, 0, sizeof(st->out_ola));

    memset(st->S_yy_tail, 0, sizeof(st->S_yy_tail));
    memset(st->S_xx_tail, 0, sizeof(st->S_xx_tail));
    for (int k = 0; k < kBins; ++k)
        st->noise_psd[k] = 1e-8f;
    st->noise_init = 0;
    st->y_low_env = 0.0f;
    st->x_low_env = 0.0f;

    memset(st->h1, 0, sizeof(st->h1));
    memset(st->h2, 0, sizeof(st->h2));
    st->ne_prob = 0.0f;
    for (int b = 0; b < kNBands; ++b)
        st->prev_gains[b] = 1.0f;
    st->fe_hang = 0;
    st->rng_state = 12345u;
    st->last_state = XZ_AEC_STATE_SILENCE;
}

xz_aec_t* xz_aec_create(const xz_aec_config_t* cfg) {
    using mem_mode_ut = std::underlying_type_t<xz_aec_mem_mode_t>;
    mem_mode_ut mem_mode_raw = static_cast<mem_mode_ut>(XZ_AEC_MEM_LEAN_SRAM);
    if (cfg) {
        memcpy(&mem_mode_raw, &cfg->mem_mode, sizeof(mem_mode_raw));
    }
    if (mem_mode_raw != static_cast<mem_mode_ut>(XZ_AEC_MEM_LEAN_SRAM) &&
        mem_mode_raw != static_cast<mem_mode_ut>(XZ_AEC_MEM_ALL_SRAM) &&
        mem_mode_raw != static_cast<mem_mode_ut>(XZ_AEC_MEM_BALANCED))
        return nullptr;
    xz_aec_config_t local_cfg = cfg ? *cfg : xz_aec_default_config();
    if (local_cfg.sample_rate != 0 && local_cfg.sample_rate != 16000)
        return nullptr;

    auto* st = static_cast<xz_aec_t*>(alloc_mem(sizeof(xz_aec_t), true));
    if (!st)
        return nullptr;

    st->mem_mode = local_cfg.mem_mode;
    st->enable_cni = local_cfg.enable_cni;
    st->gain_floor_fe =
        (local_cfg.gain_floor_fe > 0.0f) ? minf(local_cfg.gain_floor_fe, 1.0f) : 0.0015f;

#ifdef ESP_PLATFORM
    st->rfft_s16 = dl_rfft_s16_init(kNfft, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!st->rfft_s16) {
        xz_aec_destroy(st);
        return nullptr;
    }
#else
    host_rfft512_init(&st->host_rfft);
#endif

    const size_t wp_bytes = static_cast<size_t>(kBlocks) * kBins * sizeof(Tap);
    const size_t shad_bytes = static_cast<size_t>(kShadBlocks) * kBins * sizeof(Cplx);
    const bool w_in_sram = (st->mem_mode == XZ_AEC_MEM_ALL_SRAM);
    const bool wp_in_sram =
        (st->mem_mode == XZ_AEC_MEM_ALL_SRAM || st->mem_mode == XZ_AEC_MEM_BALANCED);

    st->WP_main = static_cast<Tap*>(alloc_mem(wp_bytes, wp_in_sram));
    st->W_shad = static_cast<Cplx*>(alloc_mem(shad_bytes, w_in_sram));
    if (!st->WP_main || !st->W_shad) {
        xz_aec_destroy(st);
        return nullptr;
    }

    st->ram_wq = static_cast<RamWeightsQ*>(alloc_mem(sizeof(RamWeightsQ), w_in_sram));
    if (st->ram_wq) {
        memcpy(st->ram_wq->fc_in_q, k_fc_in_weight_q, sizeof(k_fc_in_weight_q));
        memcpy(st->ram_wq->gru1_ih_q, k_gru1_weight_ih_l0_q, sizeof(k_gru1_weight_ih_l0_q));
        memcpy(st->ram_wq->gru1_hh_q, k_gru1_weight_hh_l0_q, sizeof(k_gru1_weight_hh_l0_q));
        memcpy(st->ram_wq->gru2_ih_q, k_gru2_weight_ih_l0_q, sizeof(k_gru2_weight_ih_l0_q));
        memcpy(st->ram_wq->gru2_hh_q, k_gru2_weight_hh_l0_q, sizeof(k_gru2_weight_hh_l0_q));
        memcpy(st->ram_wq->fc_out_q, k_fc_out_weight_q, sizeof(k_fc_out_weight_q));
        memset(st->ram_wq->_prefetch_guard, 0, sizeof(st->ram_wq->_prefetch_guard));
    }

    st->ram_sb = static_cast<RamWeightsSB*>(alloc_mem(sizeof(RamWeightsSB), wp_in_sram));
    if (st->ram_sb) {
        memcpy(st->ram_sb->fc_in_s, k_fc_in_weight_s, sizeof(k_fc_in_weight_s));
        memcpy(st->ram_sb->fc_in_b, k_fc_in_bias, sizeof(k_fc_in_bias));
        memcpy(st->ram_sb->gru1_ih_s, k_gru1_weight_ih_l0_s, sizeof(k_gru1_weight_ih_l0_s));
        memcpy(st->ram_sb->gru1_ih_b, k_gru1_bias_ih_l0, sizeof(k_gru1_bias_ih_l0));
        memcpy(st->ram_sb->gru1_hh_s, k_gru1_weight_hh_l0_s, sizeof(k_gru1_weight_hh_l0_s));
        memcpy(st->ram_sb->gru1_hh_b, k_gru1_bias_hh_l0, sizeof(k_gru1_bias_hh_l0));
        memcpy(st->ram_sb->gru2_ih_s, k_gru2_weight_ih_l0_s, sizeof(k_gru2_weight_ih_l0_s));
        memcpy(st->ram_sb->gru2_ih_b, k_gru2_bias_ih_l0, sizeof(k_gru2_bias_ih_l0));
        memcpy(st->ram_sb->gru2_hh_s, k_gru2_weight_hh_l0_s, sizeof(k_gru2_weight_hh_l0_s));
        memcpy(st->ram_sb->gru2_hh_b, k_gru2_bias_hh_l0, sizeof(k_gru2_bias_hh_l0));
        memcpy(st->ram_sb->fc_out_s, k_fc_out_weight_s, sizeof(k_fc_out_weight_s));
        memcpy(st->ram_sb->fc_out_b, k_fc_out_bias, sizeof(k_fc_out_bias));
    }

    for (int i = 0; i <= 256; ++i) {
        float x = -8.0f + static_cast<float>(i) * (16.0f / 256.0f);
        st->sigmoid_lut[i] = 1.0f / (1.0f + expf(-x));
    }
    for (int i = 0; i < 64; ++i) {
        float ang = 2.0f * kPi * static_cast<float>(i) / 64.0f;
        st->cni_cos[i] = cosf(ang);
        st->cni_sin[i] = sinf(ang);
    }
    for (int n = 0; n < kHop; ++n) {
        st->sqrt_hann_half[n] = sqrtf(
            0.5f *
            (1.0f - cosf(2.0f * kPi * (static_cast<float>(n) + 0.5f) / static_cast<float>(kNfft))));
    }

    float centers[kNBands];
    for (int b = 0; b < kNBands; ++b) {
        centers[b] = 0.5f * static_cast<float>(kBandEdges[b] + kBandEdges[b + 1] - 1);
    }
    for (int k = 0; k < kBins; ++k) {
        float fk = static_cast<float>(k);
        if (fk <= centers[0]) {
            st->bin_b0[k] = 0;
            st->bin_b1[k] = 0;
            st->bin_w1[k] = 0.0f;
        } else if (fk >= centers[kNBands - 1]) {
            st->bin_b0[k] = kNBands - 1;
            st->bin_b1[k] = kNBands - 1;
            st->bin_w1[k] = 0.0f;
        } else {
            int j = 0;
            while (j + 1 < kNBands && centers[j + 1] < fk)
                ++j;
            st->bin_b0[k] = static_cast<uint8_t>(j);
            st->bin_b1[k] = static_cast<uint8_t>(j + 1);
            st->bin_w1[k] = (fk - centers[j]) / (centers[j + 1] - centers[j]);
        }
    }

    xz_aec_reset(st);
    return st;
}

int xz_aec_get_chunksize(const xz_aec_t* st) {
    (void)st;
    return kHop;
}

int xz_aec_process(xz_aec_t* __restrict__ st, const int16_t* mic, const int16_t* ref,
                   int16_t* out) {
    if (!st || !mic || !ref || !out)
        return 0;

    // 1. Hardware clip & speaker overdrive detection + gentle DC HPF (~25 Hz)
    int ref_pk = 0, mic_clip = 0, ref_clip = 0;
    float* __restrict__ d_cur = st->d_cur;
    float* __restrict__ x_cur = st->y_shad;
    constexpr float kHpfA = 0.990f;
    constexpr float kInv32768 = 1.0f / 32768.0f;
    float mx1 = st->mic_x1, my1 = st->mic_y1;
    float rx1 = st->ref_x1, ry1 = st->ref_y1;
    float d_pow = 0.0f;

    for (int i = 0; i < kHop; ++i) {
        int mv = mic[i], rv = ref[i];
        int am = mv < 0 ? -mv : mv;
        int ar = rv < 0 ? -rv : rv;
        if (ar > ref_pk)
            ref_pk = ar;
        if (am >= 32400)
            ++mic_clip;
        if (ar >= 31800)
            ++ref_clip;

        float dm = static_cast<float>(mv) * kInv32768;
        float dy = kHpfA * (my1 + dm - mx1);
        mx1 = dm;
        my1 = dy;
        d_cur[i] = dy;
        d_pow += dy * dy;

        float xr = static_cast<float>(rv) * kInv32768;
        float xy = kHpfA * (ry1 + xr - rx1);
        rx1 = xr;
        ry1 = xy;
        x_cur[i] = xy;
    }
    d_pow *= (1.0f / kHop);
    st->mic_x1 = mx1;
    st->mic_y1 = my1;
    st->ref_x1 = rx1;
    st->ref_y1 = ry1;

    if (mic_clip >= 1 || ref_clip >= 2)
        st->clip_hangover = 4;
    else if (st->clip_hangover > 0)
        --st->clip_hangover;
    const bool is_clipped = st->clip_hangover > 0;

    float od_inst = clampf((static_cast<float>(ref_pk) * kInv32768 - 0.35f) / 0.65f, 0.0f, 1.0f);
    st->overdrive_env = maxf(od_inst, 0.82f * st->overdrive_env);

    // 2. Overlap-save far-end FFT stored compactly as int16 block-float in SRAM
    st->ring_idx = (st->ring_idx + kBlocks - 1) % kBlocks;
    int16_t* __restrict__ X_cur_q = st->X_ring_s16[st->ring_idx];
    if (ref_pk < 8 && st->fe_hang == 0 && st->idle_frames >= 16) {
        memset(X_cur_q, 0, kNfft * sizeof(int16_t));
        st->X_scale[st->ring_idx] = 0.0f;
        st->X_blk_pow[st->ring_idx] = 0.0f;
        memcpy(st->x_prev, x_cur, kHop * sizeof(float));
    } else {
        float sc = 0.0f;
        rfft512_halves_to_s16(st, st->x_prev, x_cur, X_cur_q, sc);
        memcpy(st->x_prev, x_cur, kHop * sizeof(float));
        st->X_scale[st->ring_idx] = sc;
        int64_t acc_sq = 0;
        for (int i = 0; i < kNfft; ++i) {
            int32_t v = X_cur_q[i];
            acc_sq += static_cast<int64_t>(v * v);
        }
        st->X_blk_pow[st->ring_idx] =
            static_cast<float>(acc_sq) * (sc * sc) * (1.0f / static_cast<float>(kNfft * kNfft));
    }

    float x_blk_max_pow = 0.0f;
    for (int b = 0; b < kBlocks; ++b) {
        if (st->X_blk_pow[b] > x_blk_max_pow)
            x_blk_max_pow = st->X_blk_pow[b];
    }
    const bool far_active = x_blk_max_pow > 4e-6f;

    if (far_active) {
        st->fe_hang = 10;
        st->idle_frames = 0;
    } else {
        if (st->fe_hang > 0)
            --st->fe_hang;
        if (st->fe_hang == 0 && st->idle_frames < 1000)
            ++st->idle_frames;
    }
    const bool fe_present = st->fe_hang > 0;

    // Deep-idle bypass: after >= 0.8s (50 frames) of true far-end silence (~1% CPU, lossless 16
    // kHz)
    if (!far_active && !fe_present && st->idle_frames >= 50) {
        st->mic_pow_sm = 0.80f * st->mic_pow_sm + 0.20f * d_pow;
        st->err_main_sm = 0.80f * st->err_main_sm + 0.20f * d_pow;
        st->err_shad_sm = 0.80f * st->err_shad_sm + 0.20f * d_pow;
        for (int k = 0; k < kBins; ++k) {
            st->S_yy_tail[k] *= 0.75f;
            st->S_xx_tail[k] *= 0.75f;
        }
        st->y_low_env *= 0.76f;
        st->x_low_env *= 0.76f;
        memset(st->y_prev, 0, kHop * sizeof(float));
        for (int i = 0; i < kHid; ++i) {
            st->h1[i] *= 0.85f;
            st->h2[i] *= 0.85f;
        }
        st->ne_prob *= 0.5f;
        st->was_idle_bypass = true;

        const float* __restrict__ win = st->sqrt_hann_half;
        if ((st->frame_idx & 7) == 0) {
            rfft512_wola(st, st->e_prev, d_cur, st->cbuf0);
            for (int k = 0; k < kBins; ++k) {
                float ee = st->cbuf0[k].r * st->cbuf0[k].r + st->cbuf0[k].i * st->cbuf0[k].i;
                if (st->noise_init < 8) {
                    float al = 1.0f / static_cast<float>(st->noise_init + 1);
                    st->noise_psd[k] = (1.0f - al) * st->noise_psd[k] + al * ee;
                } else if (ee < st->noise_psd[k]) {
                    st->noise_psd[k] = 0.90f * st->noise_psd[k] + 0.10f * ee;
                } else {
                    st->noise_psd[k] =
                        0.992f * st->noise_psd[k] + 0.008f * minf(ee, 2.0f * st->noise_psd[k]);
                }
            }
            if (st->noise_init < 8)
                st->noise_init++;
        }

        float* __restrict__ ola = st->out_ola;
        float* __restrict__ ep = st->e_prev;
        for (int i = 0; i < kHop; ++i) {
            float w0 = win[i];
            float w1 = win[kHop - 1 - i];
            float s = ola[i] + ep[i] * (w0 * w0);
            ola[i] = d_cur[i] * (w1 * w1);
            ep[i] = d_cur[i];
            int32_t v = fast_roundi(s * 32768.0f);
            if (v > 32767)
                v = 32767;
            else if (v < -32768)
                v = -32768;
            out[i] = static_cast<int16_t>(v);
        }
        st->frame_idx++;
        st->last_state = d_pow > 1e-5f ? XZ_AEC_STATE_NEAR_SPEECH : XZ_AEC_STATE_SILENCE;
        return kHop;
    }

    float* __restrict__ X_tot_pow = st->scratch.lin.x_tot_pow;
    float* __restrict__ X_ring_pk = st->fbuf1;
    const float* e_lin = d_cur;
    const float* y_hat = nullptr;

    if (far_active) {
        Cplx* __restrict__ Y_main_f = st->cbuf0;
        float* __restrict__ PX_sum = st->scratch.lin.px_sum;
        memset(Y_main_f, 0, kBins * sizeof(Cplx));
        memset(X_tot_pow, 0, kBins * sizeof(float));
        memset(X_ring_pk, 0, kBins * sizeof(float));
        memset(PX_sum, 0, kBins * sizeof(float));

        bool run_shad = (!st->main_converged) || (st->far_active_frames < 35) ||
                        (st->shad_wake_hang > 0) ||
                        (((st->frame_idx & 3) == 0) && (st->err_main_sm > 0.25f * st->mic_pow_sm));

        Cplx* __restrict__ Y_shad_f = st->cbuf1;
        if (run_shad) {
            memset(Y_shad_f, 0, kBins * sizeof(Cplx));
        }

        // Pass 1: X_ring_s16 from SRAM + WP_main (24.1 KB fits inside 32 KB L1 DCache)
        for (int b = 0; b < kBlocks; ++b) {
            int ridx = (st->ring_idx + b) % kBlocks;
            float sc = st->X_scale[ridx];
            if (sc == 0.0f)
                continue;
            const int16_t* __restrict__ Xq = st->X_ring_s16[ridx];
            const Tap* __restrict__ Wpb = st->WP_main + b * kBins;
            const bool do_sh = run_shad && (b < kShadBlocks);
            const Cplx* __restrict__ Wsb = do_sh ? (st->W_shad + b * kBins) : nullptr;

            {
                float x0 = static_cast<float>(Xq[0]) * sc;
                float xp0 = x0 * x0;
                X_tot_pow[0] += xp0;
                if (xp0 > X_ring_pk[0])
                    X_ring_pk[0] = xp0;
                PX_sum[0] += Wpb[0].p * xp0;
                Y_main_f[0].r += Wpb[0].r * x0;
                if (do_sh)
                    Y_shad_f[0].r += Wsb[0].r * x0;

                float xn = static_cast<float>(Xq[1]) * sc;
                float xpn = xn * xn;
                X_tot_pow[kNc] += xpn;
                if (xpn > X_ring_pk[kNc])
                    X_ring_pk[kNc] = xpn;
                PX_sum[kNc] += Wpb[kNc].p * xpn;
                Y_main_f[kNc].r += Wpb[kNc].r * xn;
                if (do_sh)
                    Y_shad_f[kNc].r += Wsb[kNc].r * xn;
            }
            if (do_sh) {
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    float xp = xr * xr + xi * xi;
                    X_tot_pow[k] += xp;
                    if (xp > X_ring_pk[k])
                        X_ring_pk[k] = xp;
                    float wr = Wpb[k].r, wi = Wpb[k].i, pb = Wpb[k].p;
                    PX_sum[k] += pb * xp;
                    Y_main_f[k].r += wr * xr - wi * xi;
                    Y_main_f[k].i += wr * xi + wi * xr;
                    float sr = Wsb[k].r, si = Wsb[k].i;
                    Y_shad_f[k].r += sr * xr - si * xi;
                    Y_shad_f[k].i += sr * xi + si * xr;
                }
            } else {
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    float xp = xr * xr + xi * xi;
                    X_tot_pow[k] += xp;
                    if (xp > X_ring_pk[k])
                        X_ring_pk[k] = xp;
                    float wr = Wpb[k].r, wi = Wpb[k].i, pb = Wpb[k].p;
                    PX_sum[k] += pb * xp;
                    Y_main_f[k].r += wr * xr - wi * xi;
                    Y_main_f[k].i += wr * xi + wi * xr;
                }
            }
        }

        irfft512_second_half(st, Y_main_f, st->y_main);
        float* __restrict__ e_main = st->e_main;
        float em_pow = 0.0f;
        for (int i = 0; i < kHop; ++i) {
            float em = d_cur[i] - st->y_main[i];
            e_main[i] = em;
            em_pow += em * em;
        }
        em_pow *= (1.0f / kHop);

        if (!run_shad && em_pow > 0.45f * d_pow && st->ne_prob < 0.30f && !is_clipped) {
            st->shad_wake_hang = 20;
            run_shad = true;
            memset(Y_shad_f, 0, kBins * sizeof(Cplx));
            for (int b = 0; b < kShadBlocks; ++b) {
                int ridx = (st->ring_idx + b) % kBlocks;
                float sc = st->X_scale[ridx];
                if (sc == 0.0f)
                    continue;
                const int16_t* __restrict__ Xq = st->X_ring_s16[ridx];
                const Cplx* __restrict__ Wsb = st->W_shad + b * kBins;
                Y_shad_f[0].r += Wsb[0].r * (static_cast<float>(Xq[0]) * sc);
                Y_shad_f[kNc].r += Wsb[kNc].r * (static_cast<float>(Xq[1]) * sc);
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    Y_shad_f[k].r += Wsb[k].r * xr - Wsb[k].i * xi;
                    Y_shad_f[k].i += Wsb[k].r * xi + Wsb[k].i * xr;
                }
            }
        } else if (st->shad_wake_hang > 0) {
            st->shad_wake_hang--;
        }

        float* __restrict__ e_shad = st->e_shad;
        float es_pow = em_pow;
        if (run_shad) {
            irfft512_second_half(st, Y_shad_f, st->y_shad);
            es_pow = 0.0f;
            for (int i = 0; i < kHop; ++i) {
                float es = d_cur[i] - st->y_shad[i];
                e_shad[i] = es;
                es_pow += es * es;
            }
            es_pow *= (1.0f / kHop);
        }

        st->mic_pow_sm = 0.80f * st->mic_pow_sm + 0.20f * d_pow;
        st->err_main_sm = 0.80f * st->err_main_sm + 0.20f * em_pow;
        st->err_shad_sm = run_shad ? (0.80f * st->err_shad_sm + 0.20f * es_pow) : st->err_main_sm;
        st->far_active_frames++;

        Cplx* __restrict__ E_shad_f = st->scratch.lin.e_shad_f;
        if (run_shad) {
            float x_mean = 0.0f;
            for (int k = 0; k < kBins; ++k)
                x_mean += X_tot_pow[k];
            float x_reg = maxf((x_mean * (1.0f / static_cast<float>(kBins))) * 0.015f, 5e-4f);
            rfft512_zero_pad(st, e_shad, E_shad_f);
            float mu_s = (es_pow / (d_pow + 1e-9f)) < 1.4f ? 0.65f : 0.20f;
            for (int k = 0; k < kBins; ++k) {
                float s = mu_s / (X_tot_pow[k] + x_reg);
                E_shad_f[k].r *= s;
                E_shad_f[k].i *= s;
            }
        }

        Cplx* __restrict__ E_main_f = st->cbuf1;
        float* __restrict__ half_cap = st->scratch.lin.px_sum;
        const bool do_main = !is_clipped;
        if (do_main) {
            rfft512_zero_pad(st, e_main, E_main_f);
            float dt_scale =
                st->main_converged ? (0.45f + 16.0f * st->ne_prob * st->ne_prob) : 0.25f;
            const float max_step = st->main_converged ? 0.55f : 0.85f;
            for (int k = 0; k < kBins; ++k) {
                float er = E_main_f[k].r, ei = E_main_f[k].i;
                float emb = er * er + ei * ei;
                st->S_ee_main[k] = 0.65f * st->S_ee_main[k] + 0.35f * emb;
                float psi = dt_scale * maxf(st->S_ee_main[k], emb) + 5e-5f;
                float px = PX_sum[k];
                float inv_d = 1.0f / (px + psi);
                float tot_step = px * inv_d;
                float cm = tot_step > max_step ? (max_step / (tot_step + 1e-12f)) * inv_d : inv_d;
                E_main_f[k].r = er * cm;
                E_main_f[k].i = ei * cm;
                half_cap[k] = 0.5f * cm;
            }
        }

        // Pass 2: Pre-scaled E_main_f/E_shad_f + L1-resident WP_main
        constexpr float kA2 = 0.9990f * 0.9990f;
        constexpr float kOneMinusA2 = 1.0f - kA2;
        for (int b = 0; b < kBlocks; ++b) {
            int ridx = (st->ring_idx + b) % kBlocks;
            float sc = st->X_scale[ridx];
            if (sc == 0.0f)
                continue;
            const int16_t* __restrict__ Xq = st->X_ring_s16[ridx];
            const bool upd_shad = run_shad && (b < kShadBlocks);
            if (do_main && upd_shad) {
                Tap* __restrict__ Wpb = st->WP_main + b * kBins;
                Cplx* __restrict__ Wsb = st->W_shad + b * kBins;
                for (int ki = 0; ki < 2; ++ki) {
                    int k = ki == 0 ? 0 : kNc;
                    float xr = static_cast<float>(Xq[ki]) * sc;
                    Wsb[k].r += xr * E_shad_f[k].r;
                    float pb = Wpb[k].p;
                    float wr = Wpb[k].r + pb * xr * E_main_f[k].r;
                    Wpb[k].r = wr;
                    float post = 1.0f - pb * half_cap[k] * xr * xr;
                    Wpb[k].p =
                        kA2 * pb * (post > 0.02f ? post : 0.02f) + kOneMinusA2 * wr * wr + 1e-5f;
                }
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    float esr = E_shad_f[k].r, esi = E_shad_f[k].i;
                    Wsb[k].r += xr * esr + xi * esi;
                    Wsb[k].i += xr * esi - xi * esr;

                    float pb = Wpb[k].p;
                    float emr = E_main_f[k].r, emi = E_main_f[k].i;
                    float wr = Wpb[k].r + pb * (xr * emr + xi * emi);
                    float wi = Wpb[k].i + pb * (xr * emi - xi * emr);
                    Wpb[k].r = wr;
                    Wpb[k].i = wi;
                    float xp = xr * xr + xi * xi;
                    float post = 1.0f - pb * half_cap[k] * xp;
                    float p_post = pb * (post > 0.02f ? post : 0.02f);
                    Wpb[k].p = kA2 * p_post + kOneMinusA2 * (wr * wr + wi * wi) + 1e-5f;
                }
            } else if (do_main) {
                Tap* __restrict__ Wpb = st->WP_main + b * kBins;
                for (int ki = 0; ki < 2; ++ki) {
                    int k = ki == 0 ? 0 : kNc;
                    float xr = static_cast<float>(Xq[ki]) * sc;
                    float pb = Wpb[k].p;
                    float wr = Wpb[k].r + pb * xr * E_main_f[k].r;
                    Wpb[k].r = wr;
                    float post = 1.0f - pb * half_cap[k] * xr * xr;
                    Wpb[k].p =
                        kA2 * pb * (post > 0.02f ? post : 0.02f) + kOneMinusA2 * wr * wr + 1e-5f;
                }
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    float pb = Wpb[k].p;
                    float emr = E_main_f[k].r, emi = E_main_f[k].i;
                    float wr = Wpb[k].r + pb * (xr * emr + xi * emi);
                    float wi = Wpb[k].i + pb * (xr * emi - xi * emr);
                    Wpb[k].r = wr;
                    Wpb[k].i = wi;
                    float xp = xr * xr + xi * xi;
                    float post = 1.0f - pb * half_cap[k] * xp;
                    float p_post = pb * (post > 0.02f ? post : 0.02f);
                    Wpb[k].p = kA2 * p_post + kOneMinusA2 * (wr * wr + wi * wi) + 1e-5f;
                }
            } else if (upd_shad) {
                Cplx* __restrict__ Wsb = st->W_shad + b * kBins;
                Wsb[0].r += (static_cast<float>(Xq[0]) * sc) * E_shad_f[0].r;
                Wsb[kNc].r += (static_cast<float>(Xq[1]) * sc) * E_shad_f[kNc].r;
                for (int k = 1; k < kNc; ++k) {
                    float xr = static_cast<float>(Xq[2 * k]) * sc;
                    float xi = static_cast<float>(Xq[2 * k + 1]) * sc;
                    float esr = E_shad_f[k].r, esi = E_shad_f[k].i;
                    Wsb[k].r += xr * esr + xi * esi;
                    Wsb[k].i += xr * esi - xi * esr;
                }
            }
        }

        if (st->far_active_frames < 30) {
            for (int c = 0; c < 2; ++c) {
                int pidx = (st->frame_idx * 2 + c) % kBlocks;
                if (run_shad && pidx < kShadBlocks)
                    constrain_cplx(st, st->W_shad + pidx * kBins);
                if (do_main)
                    constrain_tap(st, st->WP_main + pidx * kBins);
            }
        } else if ((st->frame_idx & 1) == 0) {
            int step_idx = st->frame_idx >> 1;
            if (run_shad) {
                if ((step_idx & 1) == 0) {
                    int pidx = (step_idx >> 1) % kShadBlocks;
                    constrain_cplx(st, st->W_shad + pidx * kBins);
                } else if (do_main) {
                    int pidx = (step_idx >> 1) % kBlocks;
                    constrain_tap(st, st->WP_main + pidx * kBins);
                }
            } else if (do_main) {
                int pidx = step_idx % kBlocks;
                constrain_tap(st, st->WP_main + pidx * kBins);
            }
        }

        if (run_shad) {
            if (st->err_shad_sm < 0.86f * st->err_main_sm &&
                st->err_shad_sm < 0.90f * st->mic_pow_sm) {
                if (++st->shad_win_cnt >= 2) {
                    for (int b = 0; b < kShadBlocks; ++b) {
                        const Cplx* src = st->W_shad + b * kBins;
                        Tap* dst = st->WP_main + b * kBins;
                        for (int k = 0; k < kBins; ++k) {
                            dst[k].r = src[k].r;
                            dst[k].i = src[k].i;
                            if (dst[k].p < 0.06f)
                                dst[k].p = 0.06f;
                        }
                    }
                    for (int b = kShadBlocks; b < kBlocks; ++b) {
                        Tap* dst = st->WP_main + b * kBins;
                        for (int k = 0; k < kBins; ++k) {
                            dst[k].r = 0.0f;
                            dst[k].i = 0.0f;
                            if (dst[k].p < 0.06f)
                                dst[k].p = 0.06f;
                        }
                    }
                    st->err_main_sm = st->err_shad_sm;
                    st->shad_win_cnt = 0;
                    st->main_converged = true;
                }
            } else {
                st->shad_win_cnt = 0;
            }
            if (st->err_shad_sm > 1.55f * st->err_main_sm &&
                st->err_shad_sm > 1.10f * st->mic_pow_sm) {
                for (int b = 0; b < kShadBlocks; ++b) {
                    const Tap* src = st->WP_main + b * kBins;
                    Cplx* dst = st->W_shad + b * kBins;
                    for (int k = 0; k < kBins; ++k) {
                        dst[k].r = src[k].r;
                        dst[k].i = src[k].i;
                    }
                }
                st->err_shad_sm = st->err_main_sm;
            }
        }

        if (st->err_main_sm < 0.65f * st->mic_pow_sm)
            st->main_converged = true;

        if (run_shad && es_pow < 0.88f * em_pow && es_pow < d_pow) {
            e_lin = e_shad;
            y_hat = st->y_shad;
        } else if (em_pow <= 1.02f * d_pow) {
            e_lin = e_main;
            y_hat = st->y_main;
        }
    } else {
        st->mic_pow_sm = 0.80f * st->mic_pow_sm + 0.20f * d_pow;
        st->err_main_sm = 0.80f * st->err_main_sm + 0.20f * d_pow;
        st->err_shad_sm = 0.80f * st->err_shad_sm + 0.20f * d_pow;
        float sc = st->X_scale[st->ring_idx];
        float sc2 = sc * sc;
        X_ring_pk[0] = static_cast<float>(X_cur_q[0]) * static_cast<float>(X_cur_q[0]) * sc2;
        X_ring_pk[kNc] = static_cast<float>(X_cur_q[1]) * static_cast<float>(X_cur_q[1]) * sc2;
        for (int k = 1; k < kNc; ++k) {
            float xr = static_cast<float>(X_cur_q[2 * k]);
            float xi = static_cast<float>(X_cur_q[2 * k + 1]);
            X_ring_pk[k] = (xr * xr + xi * xi) * sc2;
        }
    }
    st->frame_idx++;

    // 3. Sqrt-Hann WOLA Analysis (only 2 FFTs! Dw = Ew + Yw!)
    Cplx* __restrict__ Ew = st->cbuf0;
    Cplx* __restrict__ Yw = st->cbuf1;

    rfft512_wola(st, st->e_prev, e_lin, Ew);
    memcpy(st->e_prev, e_lin, kHop * sizeof(float));

    if (fe_present) {
        rfft512_wola(st, st->y_prev, y_hat, Yw);
        if (y_hat)
            memcpy(st->y_prev, y_hat, kHop * sizeof(float));
        else
            memset(st->y_prev, 0, kHop * sizeof(float));
    } else {
        memset(st->y_prev, 0, kHop * sizeof(float));
        memset(Yw, 0, kBins * sizeof(Cplx));
    }

    // 4. Fused tail trackers + noise PSD + 128-dim features (branchless band accumulators)
    auto& nn = st->scratch.nn;
    float* __restrict__ feats = nn.feats;
    constexpr float kEps = 1e-11f;
    float e_low = 0.0f, e_high = 0.0f, y_low = 0.0f, x_low = 0.0f, e_tot = 0.0f, n_tot = 0.0f;
    const bool init_noise = (!far_active && st->noise_init < 8);
    const float noise_al = init_noise ? (1.0f / static_cast<float>(st->noise_init + 1)) : 0.0f;

    for (int b = 0; b < kNBands; ++b) {
        int k0 = kBandEdges[b], k1 = kBandEdges[b + 1];
        float eb = 0.0f, yb = 0.0f, xb = 0.0f, db = 0.0f, ybi = 0.0f, dot_dy = 0.0f, nb = 0.0f;
        for (int k = k0; k < k1; ++k) {
            float er = Ew[k].r, ei = Ew[k].i;
            float yr = Yw[k].r, yi = Yw[k].i;
            float dr = er + yr, di = ei + yi;
            float ee = er * er + ei * ei;
            float yy = yr * yr + yi * yi;
            float dd = dr * dr + di * di;

            float syy = maxf(yy, 0.75f * st->S_yy_tail[k]);
            float sxx = maxf(X_ring_pk[k] * 0.25f, 0.75f * st->S_xx_tail[k]);
            st->S_yy_tail[k] = syy;
            st->S_xx_tail[k] = sxx;

            float np = st->noise_psd[k];
            if (init_noise) {
                np = (1.0f - noise_al) * np + noise_al * ee;
            } else if (ee < np) {
                np = 0.93f * np + 0.07f * ee;
            } else {
                np = 0.9985f * np + 0.0015f * minf(ee, 2.0f * np);
            }
            st->noise_psd[k] = np;

            eb += ee;
            yb += syy;
            xb += sxx;
            db += dd;
            ybi += yy;
            dot_dy += dr * yr + di * yi;
            nb += np;
        }
        if (b >= 2) {
            e_tot += eb;
            n_tot += nb;
        }
        if (b >= 4 && b <= 13) {
            e_low += eb;
            y_low += ybi;
            x_low += xb;
        } else if (b == 14) {
            for (int k = 52; k < 58; ++k) {
                e_low += Ew[k].r * Ew[k].r + Ew[k].i * Ew[k].i;
                y_low += Yw[k].r * Yw[k].r + Yw[k].i * Yw[k].i;
                x_low += st->S_xx_tail[k];
            }
        } else if (b == 15) {
            for (int k = 64; k < 74; ++k)
                e_high += Ew[k].r * Ew[k].r + Ew[k].i * Ew[k].i;
        } else if (b >= 16) {
            e_high += eb;
        }

        float rho_dy = clampf(dot_dy * fast_rsqrtf(db * ybi + 1e-22f), -1.0f, 1.0f);
        float le = fast_log10f(eb + kEps);
        float ly = fast_log10f(yb + kEps);
        float lx = fast_log10f(xb + kEps);
        float ld = fast_log10f(db + kEps);

        feats[0 * kNBands + b] = clampf((le + 5.0f) * 0.25f, -2.0f, 2.0f);
        feats[1 * kNBands + b] = clampf((le - ly) * 0.25f, -2.0f, 2.0f);
        feats[2 * kNBands + b] = clampf((le - lx) * 0.25f, -2.0f, 2.0f);
        feats[3 * kNBands + b] = clampf((ld - le) * 0.35f, -1.0f, 2.0f);
        feats[4 * kNBands + b] = rho_dy;
    }
    if (init_noise)
        st->noise_init++;

    st->y_low_env = maxf(y_low, 0.76f * st->y_low_env);
    st->x_low_env = maxf(x_low, 0.76f * st->x_low_env);

    float le_low = fast_log10f(e_low + kEps);
    float ly_low = fast_log10f(st->y_low_env + kEps);
    float lx_low = fast_log10f(st->x_low_env + kEps);
    float le_hi = fast_log10f(e_high + kEps);
    feats[120] = clampf((le_low + 5.0f) * 0.25f, -2.0f, 2.0f);
    feats[121] = clampf((ly_low + 5.0f) * 0.25f, -2.0f, 2.0f);
    feats[122] = clampf((lx_low + 5.0f) * 0.25f, -2.0f, 2.0f);
    feats[123] = clampf((le_hi - ly_low) * 0.25f, -2.0f, 2.0f);
    feats[124] = clampf((le_hi - lx_low) * 0.25f, -2.0f, 2.0f);
    feats[125] = st->overdrive_env;
    feats[126] = is_clipped ? 1.0f : 0.0f;
    feats[127] =
        clampf((fast_log10f(e_tot + kEps) - fast_log10f(n_tot + kEps)) * 0.25f, -1.0f, 2.5f);

    // 5. Fused 1-Cycle PIE-SIMD XiaozhiAecNet Forward Pass
    const RamWeightsQ* rw = st->ram_wq;
    const RamWeightsSB* sb = st->ram_sb;
    const int8_t* fc_in_q = rw ? rw->fc_in_q : k_fc_in_weight_q;
    const float* fc_in_s = sb ? sb->fc_in_s : k_fc_in_weight_s;
    const float* fc_in_b = sb ? sb->fc_in_b : k_fc_in_bias;
    const int8_t* g1_ih_q = rw ? rw->gru1_ih_q : k_gru1_weight_ih_l0_q;
    const float* g1_ih_s = sb ? sb->gru1_ih_s : k_gru1_weight_ih_l0_s;
    const float* g1_ih_b = sb ? sb->gru1_ih_b : k_gru1_bias_ih_l0;
    const int8_t* g1_hh_q = rw ? rw->gru1_hh_q : k_gru1_weight_hh_l0_q;
    const float* g1_hh_s = sb ? sb->gru1_hh_s : k_gru1_weight_hh_l0_s;
    const float* g1_hh_b = sb ? sb->gru1_hh_b : k_gru1_bias_hh_l0;
    const int8_t* g2_ih_q = rw ? rw->gru2_ih_q : k_gru2_weight_ih_l0_q;
    const float* g2_ih_s = sb ? sb->gru2_ih_s : k_gru2_weight_ih_l0_s;
    const float* g2_ih_b = sb ? sb->gru2_ih_b : k_gru2_bias_ih_l0;
    const int8_t* g2_hh_q = rw ? rw->gru2_hh_q : k_gru2_weight_hh_l0_q;
    const float* g2_hh_s = sb ? sb->gru2_hh_s : k_gru2_weight_hh_l0_s;
    const float* g2_hh_b = sb ? sb->gru2_hh_b : k_gru2_bias_hh_l0;
    const int8_t* fc_out_q = rw ? rw->fc_out_q : k_fc_out_weight_q;
    const float* fc_out_s = sb ? sb->fc_out_s : k_fc_out_weight_s;
    const float* fc_out_b = sb ? sb->fc_out_b : k_fc_out_bias;

    const float* __restrict__ lut = st->sigmoid_lut;
    float sf = 1.0f;
    quantize_f32_to_s8(feats, kFeatDim, nn.qbuf_in, sf);
    matvec_s8_in128(fc_in_q, fc_in_s, fc_in_b, nn.qbuf_in, sf, kHid, nn.nn_z);
    for (int i = 0; i < kHid; ++i)
        nn.nn_z[i] *= lut_sigmoid(lut, nn.nn_z[i]);

    gru_step_s8(st, nn.nn_z, st->h1, g1_ih_q, g1_ih_s, g1_ih_b, g1_hh_q, g1_hh_s, g1_hh_b);

    for (int i = 0; i < kHid; ++i)
        nn.nn_tmp[i] = st->h1[i] + nn.nn_z[i];
    gru_step_s8(st, nn.nn_tmp, st->h2, g2_ih_q, g2_ih_s, g2_ih_b, g2_hh_q, g2_hh_s, g2_hh_b);

    for (int i = 0; i < kHid; ++i)
        nn.nn_tmp[i] = st->h2[i] + st->h1[i];
    float so = 1.0f;
    quantize_f32_to_s8(nn.nn_tmp, kHid, nn.qbuf_in, so);
    matvec_s8_in64(fc_out_q, fc_out_s, fc_out_b, nn.qbuf_in, so, kNBands + 1, nn.logits);

    for (int b = 0; b < kNBands; ++b)
        nn.band_gains[b] = lut_sigmoid(lut, nn.logits[b]);
    float p_ne = lut_sigmoid(lut, nn.logits[kNBands]);

    const bool woke_from_idle = st->was_idle_bypass;
    st->was_idle_bypass = false;
    st->ne_prob = 0.5f * st->ne_prob + 0.5f * p_ne;
    for (int b = 0; b < kNBands; ++b) {
        float g = nn.band_gains[b];
        float pg = woke_from_idle ? g : st->prev_gains[b];
        g = (g > pg) ? (0.20f * pg + 0.80f * g) : (0.40f * pg + 0.60f * g);
        st->prev_gains[b] = g;
        if (fe_present) {
            g = maxf(g, st->gain_floor_fe);
        } else {
            g = 0.85f + 0.15f * g;
        }
        nn.band_gains[b] = g;
    }

    st->last_state = static_cast<xz_aec_state_t>(
        fe_present ? (st->ne_prob > 0.45f ? XZ_AEC_STATE_DOUBLE_TALK : XZ_AEC_STATE_FAR_ECHO)
                   : (st->ne_prob > 0.45f ? XZ_AEC_STATE_NEAR_SPEECH : XZ_AEC_STATE_SILENCE));

    // 6. Smooth band-to-bin interpolation + fast CNI + Fused s16-to-OLA synthesis
    const bool add_cni = st->enable_cni && fe_present;
    uint32_t rng = st->rng_state;
    for (int k = 0; k < kBins; ++k) {
        float w1 = st->bin_w1[k];
        float g = nn.band_gains[st->bin_b0[k]] * (1.0f - w1) + nn.band_gains[st->bin_b1[k]] * w1;
        g = clampf(g, 0.001f, 1.0f);
        float rr = Ew[k].r * g;
        float ii = Ew[k].i * g;
        if (add_cni && k > 0 && k < kBins - 1 && g < 0.95f) {
            float cni_amp = fast_sqrtf(maxf(0.10f * st->noise_psd[k] * (1.0f - g * g), 0.0f));
            rng = rng * 1664525u + 1013904223u;
            uint32_t idx = (rng >> 26) & 63u;
            rr += cni_amp * st->cni_cos[idx];
            ii += cni_amp * st->cni_sin[idx];
        }
        Ew[k].r = rr;
        Ew[k].i = ii;
    }
    st->rng_state = rng;

    float syn_scale = irfft512_to_s16(st, Ew);
    const int16_t* __restrict__ qs = st->fft_s16;
    const float* __restrict__ win = st->sqrt_hann_half;
    float* __restrict__ ola = st->out_ola;
    for (int i = 0; i < kHop; ++i) {
        float s = ola[i] + (static_cast<float>(qs[i]) * syn_scale) * win[i];
        ola[i] = (static_cast<float>(qs[kHop + i]) * syn_scale) * win[kHop - 1 - i];
        int32_t v = fast_roundi(s * 32768.0f);
        if (v > 32767)
            v = 32767;
        else if (v < -32768)
            v = -32768;
        out[i] = static_cast<int16_t>(v);
    }

    return kHop;
}

xz_aec_state_t xz_aec_get_last_state(const xz_aec_t* st) {
    return st ? st->last_state : XZ_AEC_STATE_SILENCE;
}

void xz_aec_destroy(xz_aec_t* st) {
    if (!st)
        return;
#ifdef ESP_PLATFORM
    if (st->rfft_s16)
        dl_rfft_s16_deinit(st->rfft_s16);
#endif
    free_mem(st->ram_wq);
    free_mem(st->ram_sb);
    free_mem(st->WP_main);
    free_mem(st->W_shad);
    free_mem(st);
}

}  // extern "C"
