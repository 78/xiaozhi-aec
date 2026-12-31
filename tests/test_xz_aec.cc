#include "xiaozhi_aec.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

extern "C" int test_c99_api(void);

namespace {

constexpr int kSr = 16000;
constexpr int kHop = 256;
constexpr float kPi = 3.14159265358979323846f;

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

uint32_t next_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float next_uniform(uint32_t& s) {
    return static_cast<float>(next_u32(s) >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

int16_t float_to_i16(float x) {
    if (x > 0.999969f)
        return 32767;
    if (x < -1.0f)
        return -32768;
    return static_cast<int16_t>(std::lrintf(x * 32768.0f));
}

// Speech-like modulated multi-harmonic test signal (rich 200 Hz - 7.2 kHz content)
std::vector<float> make_speech_like(int n_samples, uint32_t seed, float f0_base, float amp) {
    std::vector<float> x(n_samples, 0.0f);
    float ph = 0.0f;
    float lp = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        float t = static_cast<float>(i) / kSr;
        // Syllable-rate amplitude envelope (~3.5 Hz)
        float env = 0.55f + 0.45f * std::sin(2.0f * kPi * 3.5f * t + 0.3f);
        env *= (0.75f + 0.25f * std::sin(2.0f * kPi * 1.1f * t));
        float f0 = f0_base * (1.0f + 0.14f * std::sin(2.0f * kPi * 2.3f * t));
        ph += 2.0f * kPi * f0 / kSr;
        float voice = 0.50f * std::sin(ph) + 0.30f * std::sin(2.0f * ph + 0.4f) +
                      0.18f * std::sin(3.0f * ph + 1.1f) + 0.12f * std::sin(5.0f * ph) +
                      0.07f * std::sin(9.0f * ph) + 0.05f * std::sin(23.0f * ph);
        // Add fricative high-frequency texture
        float n = next_uniform(seed);
        lp = 0.7f * lp + 0.3f * n;
        float hp = n - lp;
        x[i] = amp * env * (0.80f * voice + 0.22f * hp);
    }
    return x;
}

double signal_power(const int16_t* x, int start, int end) {
    double acc = 0.0;
    for (int i = start; i < end; ++i) {
        double v = static_cast<double>(x[i]) / 32768.0;
        acc += v * v;
    }
    return acc / std::max(1, end - start);
}

void test_config_and_modes() {
    xz_aec_config_t bad = xz_aec_default_config();
    bad.sample_rate = 8000;
    CHECK(xz_aec_create(&bad) == nullptr, "8 kHz config should be rejected");

    bad.sample_rate = 48000;
    CHECK(xz_aec_create(&bad) == nullptr, "48 kHz config should be rejected");

    xz_aec_config_t bad_mode = xz_aec_default_config();
    using mem_mode_ut = std::underlying_type_t<xz_aec_mem_mode_t>;
    mem_mode_ut invalid_mode_val = static_cast<mem_mode_ut>(99);
    std::memcpy(&bad_mode.mem_mode, &invalid_mode_val, sizeof(invalid_mode_val));
    CHECK(xz_aec_create(&bad_mode) == nullptr, "invalid mem_mode should be rejected");

    for (float gf :
         {2.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        xz_aec_config_t gf_cfg = xz_aec_default_config();
        gf_cfg.gain_floor_fe = gf;
        xz_aec_t* st_gf = xz_aec_create(&gf_cfg);
        CHECK(st_gf != nullptr, "gain_floor_fe=%f should create safely", gf);
        if (st_gf) {
            std::vector<int16_t> sig(kHop, 1000), rail(kHop), out(kHop, 0);
            for (int i = 0; i < kHop; ++i)
                rail[i] = (i & 1) ? INT16_MAX : INT16_MIN;
            CHECK(xz_aec_process(st_gf, sig.data(), sig.data(), out.data()) == kHop,
                  "gain_floor_fe=%f process failed", gf);
            CHECK(xz_aec_process(st_gf, rail.data(), rail.data(), out.data()) == kHop,
                  "gain_floor_fe=%f rail-to-rail process failed", gf);
            xz_aec_destroy(st_gf);
        }
    }

    xz_aec_config_t zero_sr = xz_aec_default_config();
    zero_sr.sample_rate = 0;
    xz_aec_t* st0 = xz_aec_create(&zero_sr);
    CHECK(st0 != nullptr, "sample_rate=0 should default to 16000");
    if (st0) {
        CHECK(xz_aec_get_chunksize(st0) == kHop, "chunksize mismatch");
        CHECK(xz_aec_process(st0, nullptr, nullptr, nullptr) == 0, "NULL buffers must return 0");
        xz_aec_destroy(st0);
    }

    const xz_aec_mem_mode_t modes[] = {
        XZ_AEC_MEM_LEAN_SRAM,
        XZ_AEC_MEM_ALL_SRAM,
        XZ_AEC_MEM_BALANCED,
    };
    std::vector<int16_t> zeros(kHop, 0), out(kHop, 0);
    for (auto m : modes) {
        xz_aec_config_t cfg = xz_aec_default_config();
        cfg.mem_mode = m;
        xz_aec_t* st = xz_aec_create(&cfg);
        CHECK(st != nullptr, "mem_mode=%d create failed", static_cast<int>(m));
        if (st) {
            CHECK(xz_aec_process(st, zeros.data(), zeros.data(), out.data()) == kHop,
                  "mem_mode=%d process failed", static_cast<int>(m));
            xz_aec_destroy(st);
        }
    }
    std::printf("PASS: config validation & all 3 memory modes\n");
}

void test_idle_passthrough_and_fullband() {
    xz_aec_t* st = xz_aec_create(nullptr);
    CHECK(st != nullptr, "default create failed");
    if (!st)
        return;

    // 2.5 s pure near-end signal with strong 5.5 kHz & 7.0 kHz components (4-8 kHz band)
    const int n_frames = 160;
    const int n_samp = n_frames * kHop;
    std::vector<int16_t> mic(n_samp), ref(n_samp, 0), out(n_samp, 0);
    for (int i = 0; i < n_samp; ++i) {
        float t = static_cast<float>(i) / kSr;
        float s =
            0.20f * std::sin(2.0f * kPi * 440.0f * t) + 0.15f * std::sin(2.0f * kPi * 1800.0f * t) +
            0.12f * std::sin(2.0f * kPi * 5500.0f * t) + 0.10f * std::sin(2.0f * kPi * 7000.0f * t);
        mic[i] = float_to_i16(s);
    }

    for (int f = 0; f < n_frames; ++f) {
        int n =
            xz_aec_process(st, mic.data() + f * kHop, ref.data() + f * kHop, out.data() + f * kHop);
        CHECK(n == kHop, "frame %d returned %d", f, n);
    }
    CHECK(xz_aec_get_last_state(st) == XZ_AEC_STATE_NEAR_SPEECH,
          "expected NEAR_SPEECH state in pure near-end");

    // Measure correlation after 1.2s (deep-idle bypass active) accounting for 1-hop WOLA latency
    const int s0 = 80 * kHop;
    const int s1 = (n_frames - 2) * kHop;
    double dot = 0.0, p_in = 0.0, p_out = 0.0;
    double hi_in = 0.0, hi_out = 0.0;
    for (int i = s0; i < s1; ++i) {
        double a = static_cast<double>(mic[i]);
        double b = static_cast<double>(out[i + kHop]);
        dot += a * b;
        p_in += a * a;
        p_out += b * b;
        // First-difference emphasizes 4-8 kHz energy cleanly without FFT dependency
        if (i > s0) {
            double da = static_cast<double>(mic[i]) - static_cast<double>(mic[i - 1]);
            double db = static_cast<double>(out[i + kHop]) - static_cast<double>(out[i + kHop - 1]);
            hi_in += da * da;
            hi_out += db * db;
        }
    }
    double corr = dot / std::sqrt(p_in * p_out + 1e-12);
    double hi_db = 10.0 * std::log10((hi_out + 1e-12) / (hi_in + 1e-12));
    std::printf("PASS: idle full-band passthrough (corr=%.6f, high-band=%.2f dB)\n", corr, hi_db);
    CHECK(corr > 0.998, "idle correlation too low: %.6f", corr);
    CHECK(std::fabs(hi_db) < 0.35, "4-8 kHz attenuation out of spec: %.2f dB", hi_db);
    xz_aec_destroy(st);
}

void test_echo_cancellation_and_double_talk() {
    xz_aec_t* st = xz_aec_create(nullptr);
    CHECK(st != nullptr, "create failed");
    if (!st)
        return;

    // 5.0 seconds total:
    //   0.0 - 3.0 s: Far-end only (with 45 ms acoustic delay + multi-tap RIR + speaker overdrive)
    //   3.0 - 4.2 s: Double-talk (uncorrelated near-end speech added on top of echo)
    //   4.2 - 5.0 s: Far-end only again
    const int n_frames = 312;
    const int n_samp = n_frames * kHop;
    auto far_f = make_speech_like(n_samp, 42u, 155.0f, 0.38f);
    auto ne_f = make_speech_like(n_samp, 999u, 240.0f, 0.24f);

    // Sparse realistic room impulse response (45 ms delay + decaying reflections)
    const int delay = 720;  // 45 ms
    std::vector<float> echo_f(n_samp, 0.0f);
    for (int i = delay; i < n_samp; ++i) {
        // Soft speaker nonlinearity (tanh overdrive + 2nd harmonic)
        float x0 = far_f[i - delay];
        float x_nl = std::tanh(2.2f * x0) / std::tanh(2.2f) + 0.08f * x0 * x0;
        float e = 0.62f * x_nl;
        if (i >= delay + 48)
            e += 0.24f * far_f[i - delay - 48];
        if (i >= delay + 140)
            e -= 0.14f * far_f[i - delay - 140];
        if (i >= delay + 310)
            e += 0.08f * far_f[i - delay - 310];
        echo_f[i] = e;
    }

    const int dt_start = 188 * kHop;  // ~3.0 s
    const int dt_end = 262 * kHop;    // ~4.2 s
    std::vector<int16_t> ref(n_samp), mic(n_samp), out(n_samp, 0);
    for (int i = 0; i < n_samp; ++i) {
        ref[i] = float_to_i16(far_f[i]);
        float m = echo_f[i];
        if (i >= dt_start && i < dt_end)
            m += ne_f[i];
        mic[i] = float_to_i16(m);
    }

    int fe_state_cnt = 0;
    int dt_state_cnt = 0;
    for (int f = 0; f < n_frames; ++f) {
        xz_aec_process(st, mic.data() + f * kHop, ref.data() + f * kHop, out.data() + f * kHop);
        xz_aec_state_t s = xz_aec_get_last_state(st);
        if (f >= 60 && f < 185 && s == XZ_AEC_STATE_FAR_ECHO)
            ++fe_state_cnt;
        if (f >= 195 && f < 258 && s == XZ_AEC_STATE_DOUBLE_TALK)
            ++dt_state_cnt;
    }

    double mic_fe_p = signal_power(mic.data(), 60 * kHop, 185 * kHop);
    double out_fe_p = signal_power(out.data(), 60 * kHop, 185 * kHop);
    double erle_db = 10.0 * std::log10((mic_fe_p + 1e-12) / (out_fe_p + 1e-12));

    double out_dt_p = signal_power(out.data(), 195 * kHop, 258 * kHop);
    double dt_contrast_db = 10.0 * std::log10((out_dt_p + 1e-12) / (out_fe_p + 1e-12));

    std::printf(
        "PASS: nonlinear echo cancellation & DT (ERLE=%.1f dB, DT-FE=+%.1f dB, "
        "FE_frames=%d, DT_frames=%d)\n",
        erle_db, dt_contrast_db, fe_state_cnt, dt_state_cnt);
    CHECK(erle_db > 25.0, "nonlinear FE ERLE too low: %.1f dB", erle_db);
    CHECK(dt_contrast_db > 15.0, "DT speech contrast too low: %.1f dB", dt_contrast_db);
    CHECK(fe_state_cnt > 100, "expected FAR_ECHO state detection (got %d)", fe_state_cnt);
    CHECK(dt_state_cnt > 20, "expected DOUBLE_TALK state detection (got %d)", dt_state_cnt);
    xz_aec_destroy(st);
}

void test_in_place_reset_and_clipping() {
    xz_aec_t* st1 = xz_aec_create(nullptr);
    xz_aec_t* st2 = xz_aec_create(nullptr);
    CHECK(st1 != nullptr && st2 != nullptr, "create failed");
    if (!st1 || !st2)
        return;

    const int n_frames = 40;
    const int n_samp = n_frames * kHop;
    auto far_f = make_speech_like(n_samp, 7u, 180.0f, 0.95f);
    std::vector<int16_t> ref(n_samp), mic(n_samp);
    for (int i = 0; i < n_samp; ++i) {
        ref[i] = float_to_i16(far_f[i]);
        // Deliberate full-scale hard clipping on mic
        float m = 1.6f * far_f[i];
        mic[i] = float_to_i16(m);
    }

    // Out-of-place vs in-place aliasing must match bit-for-bit
    std::vector<int16_t> out1(n_samp), out2(mic);
    for (int f = 0; f < n_frames; ++f) {
        xz_aec_process(st1, mic.data() + f * kHop, ref.data() + f * kHop, out1.data() + f * kHop);
        xz_aec_process(st2, out2.data() + f * kHop, ref.data() + f * kHop, out2.data() + f * kHop);
    }
    CHECK(std::memcmp(out1.data(), out2.data(), n_samp * sizeof(int16_t)) == 0,
          "in-place aliasing output differs from out-of-place");

    // Reset determinism must match bit-for-bit
    xz_aec_reset(st1);
    std::vector<int16_t> out_again(n_samp);
    for (int f = 0; f < n_frames; ++f) {
        xz_aec_process(st1, mic.data() + f * kHop, ref.data() + f * kHop,
                       out_again.data() + f * kHop);
    }
    CHECK(std::memcmp(out1.data(), out_again.data(), n_samp * sizeof(int16_t)) == 0,
          "xz_aec_reset is not bit-exact deterministic");

    // Extreme alternating rail-to-rail stress must remain bounded & recover cleanly
    std::vector<int16_t> rails(kHop), zeros(kHop, 0), tmp(kHop);
    for (int i = 0; i < kHop; ++i)
        rails[i] = (i & 1) ? 32767 : -32768;
    for (int f = 0; f < 10; ++f)
        xz_aec_process(st1, rails.data(), rails.data(), tmp.data());
    for (int f = 0; f < 80; ++f)
        xz_aec_process(st1, zeros.data(), zeros.data(), tmp.data());
    double tail_p = signal_power(tmp.data(), 0, kHop);
    CHECK(std::isfinite(tail_p) && tail_p < 1e-4, "engine failed to recover after rail stress");

    std::printf("PASS: in-place aliasing, bit-exact reset & clipping/rail stability\n");
    xz_aec_destroy(st1);
    xz_aec_destroy(st2);
}

}  // namespace

int main() {
    if (test_c99_api() != 0)
        ++g_failures;
    else
        std::printf("PASS: pure C99 API compatibility\n");

    test_config_and_modes();
    test_idle_passthrough_and_fullband();
    test_echo_cancellation_and_double_talk();
    test_in_place_reset_and_clipping();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL XIAOZHI-AEC HOST TESTS PASSED!\n");
    return 0;
}
