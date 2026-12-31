#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque xiaozhi-aec instance handle. */
typedef struct xz_aec_s xz_aec_t;

/**
 * Memory placement policy for ESP32 devices with external PSRAM.
 * Ignored on host/non-ESP platforms (standard heap allocation is used).
 */
typedef enum {
    XZ_AEC_MEM_LEAN_SRAM = 0,  // ~38 KB internal SRAM + ~96 KB PSRAM (~17% avg / ~19% peak CPU)
    XZ_AEC_MEM_ALL_SRAM = 1,   // ~134 KB internal SRAM, 0 PSRAM (~13% peak CPU)
    XZ_AEC_MEM_BALANCED = 2,   // ~68 KB internal SRAM + ~66 KB PSRAM (~17% peak CPU)
} xz_aec_mem_mode_t;

/** 4-state double-talk / echo classifier state reported after each frame. */
typedef enum {
    XZ_AEC_STATE_SILENCE = 0,
    XZ_AEC_STATE_NEAR_SPEECH = 1,
    XZ_AEC_STATE_FAR_ECHO = 2,
    XZ_AEC_STATE_DOUBLE_TALK = 3,
} xz_aec_state_t;

/** Configuration passed to xz_aec_create(). */
typedef struct {
    int sample_rate;  // Must be 16000 (0 defaults to 16000)
    xz_aec_mem_mode_t mem_mode;
    float gain_floor_fe;  // Minimum residual gain during far-end echo (<= 0 or NaN uses default 0.0015f; clamped to 1.0f)
    bool enable_cni;      // Inject lightweight comfort noise during heavy echo suppression
} xz_aec_config_t;

static inline xz_aec_config_t xz_aec_default_config(void) {
    xz_aec_config_t cfg = {
        .sample_rate = 16000,
        .mem_mode = XZ_AEC_MEM_LEAN_SRAM,
        .gain_floor_fe = 0.0015f,
        .enable_cni = true,
    };
    return cfg;
}

/** Create a new 16 kHz AEC instance. Returns NULL on invalid config or OOM. */
xz_aec_t* xz_aec_create(const xz_aec_config_t* cfg);

/** Return the fixed frame size in samples (256 samples = 16 ms @ 16 kHz). */
int xz_aec_get_chunksize(const xz_aec_t* st);

/**
 * Process one 256-sample (16 ms) mono 16 kHz int16 frame.
 * @param st   Instance handle.
 * @param mic  Microphone capture frame (256 samples).
 * @param ref  Playback reference frame aligned with mic (256 samples).
 * @param out  Echo-cancelled output frame (256 samples; may alias mic).
 * @return Number of output samples written (256), or 0 on invalid arguments.
 */
int xz_aec_process(xz_aec_t* st, const int16_t* mic, const int16_t* ref, int16_t* out);

/** Reset adaptive filter weights and recurrent neural state without reallocating memory. */
void xz_aec_reset(xz_aec_t* st);

/** Return the acoustic state estimated on the most recently processed frame. */
xz_aec_state_t xz_aec_get_last_state(const xz_aec_t* st);

/** Destroy an AEC instance and free all associated SRAM/PSRAM buffers. */
void xz_aec_destroy(xz_aec_t* st);

#ifdef __cplusplus
}
#endif
