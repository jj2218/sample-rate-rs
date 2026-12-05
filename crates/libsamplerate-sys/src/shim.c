/* Our own shim: the pre-port harness's test input (its lsr_oracle.c), in C so the
 * port's tests and the oracle get the same floats (glibc's sinf) on every target. */
#include <math.h>

void lsr_input(float *in, long n) {
    unsigned s = 1;
    for (long i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        in[i] = 0.9f * sinf((int)i * 0.0131f) + ((s >> 8) / 16777216.0f - 0.5f) * 0.2f;
    }
}

/* The coefficient tables as the C compiled them, for the port's table test: 0 fastest, 1 medium,
 * 2 best (as SRC_SINC_*, reversed); NULL for others. */
typedef float coeff_t;
#include "fastest_coeffs.h"
#include "mid_qual_coeffs.h"
#include "high_qual_coeffs.h"
#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))

const float *lsr_coeffs(int which, int *increment, int *len) {
    switch (which) {
    case 0: *increment = fastest_coeffs.increment; *len = LEN(fastest_coeffs.coeffs); return fastest_coeffs.coeffs;
    case 1: *increment = slow_mid_qual_coeffs.increment; *len = LEN(slow_mid_qual_coeffs.coeffs); return slow_mid_qual_coeffs.coeffs;
    case 2: *increment = slow_high_qual_coeffs.increment; *len = LEN(slow_high_qual_coeffs.coeffs); return slow_high_qual_coeffs.coeffs;
    default: return 0;
    }
}
