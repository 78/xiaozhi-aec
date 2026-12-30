#include "xiaozhi_aec.h"

#include <stdio.h>
#include <string.h>

int test_c99_api(void) {
    xz_aec_config_t cfg = xz_aec_default_config();
    if (cfg.sample_rate != 16000 || !cfg.enable_cni) {
        fprintf(stderr, "C99 default config mismatch\n");
        return 1;
    }
    xz_aec_t* st = xz_aec_create(&cfg);
    if (!st) {
        fprintf(stderr, "C99 xz_aec_create failed\n");
        return 1;
    }
    if (xz_aec_get_chunksize(st) != 256) {
        fprintf(stderr, "C99 chunksize != 256\n");
        xz_aec_destroy(st);
        return 1;
    }
    int16_t mic[256];
    int16_t ref[256];
    int16_t out[256];
    memset(mic, 0, sizeof(mic));
    memset(ref, 0, sizeof(ref));
    if (xz_aec_process(st, mic, ref, out) != 256) {
        fprintf(stderr, "C99 xz_aec_process failed\n");
        xz_aec_destroy(st);
        return 1;
    }
    if (xz_aec_get_last_state(st) != XZ_AEC_STATE_SILENCE) {
        fprintf(stderr, "C99 expected SILENCE state\n");
        xz_aec_destroy(st);
        return 1;
    }
    xz_aec_reset(st);
    xz_aec_destroy(st);
    return 0;
}
