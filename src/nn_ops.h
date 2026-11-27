#ifndef ASMF_NN_OPS_H
#define ASMF_NN_OPS_H

#include "asmf_config.h"

enum ConvPaddingMode {
    CONV_ZERO_PADDING = 0,
    CONV_REPLICATE_PADDING = 1
};

enum NormActivation {
    NORM_NONE = 0,
    NORM_RELU = 1,
    NORM_LEAKY_RELU = 2,
    NORM_SIGMOID = 3
};

void conv2d_3x3(const data_t *input,
                data_t *output,
                const float *weights,
                const float *bias,
                int in_channels,
                int out_channels,
                int height,
                int width,
                int dilation,
                ConvPaddingMode padding_mode);

void conv2d_1x1(const data_t *input,
                data_t *output,
                const float *weights,
                const float *bias,
                int in_channels,
                int out_channels,
                int height,
                int width);

void adaptive_norm_activation(data_t *features,
                              int channels,
                              int height,
                              int width,
                              data_t w0,
                              data_t w1,
                              const float *gamma,
                              const float *beta,
                              NormActivation activation);

void resize_bilinear_align_false(const data_t *input,
                                 data_t *output,
                                 int channels,
                                 int src_height,
                                 int src_width,
                                 int dst_height,
                                 int dst_width);

#endif // ASMF_NN_OPS_H