#ifndef ASMF_MATH_H
#define ASMF_MATH_H

#include <cmath>
#include "asmf_config.h"

static inline data_t asmf_abs(data_t x) {
    return (x < 0.0f) ? -x : x;
}

static inline data_t asmf_clamp01(data_t x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

static inline data_t asmf_sqrt(data_t x) {
    return (x > 0.0f) ? std::sqrt(x) : 0.0f;
}

static inline data_t asmf_exp(data_t x) {
    return std::exp(x);
}

#endif // ASMF_MATH_H