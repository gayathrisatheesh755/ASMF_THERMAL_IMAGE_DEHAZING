#ifndef ASMF_GUIDED_FILTER_H
#define ASMF_GUIDED_FILTER_H

#include "asmf_config.h"

void fast_guided_filter(const data_t *lr_guide,
                        const data_t *lr_weights,
                        const data_t *hr_guide,
                        data_t *hr_weights,
                        int channels,
                        int lr_height,
                        int lr_width,
                        int hr_height,
                        int hr_width,
                        int radius,
                        data_t epsilon);

#endif // ASMF_GUIDED_FILTER_H