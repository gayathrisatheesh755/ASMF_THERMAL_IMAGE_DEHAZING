#include "nn_ops.h"
#include "asmf_math.h"

void conv2d_3x3(const data_t *input,   // data_t specified elsewhere format
                data_t *output,        
                const float *weights,  // const means it is only read only 
                const float *bias,
                int in_channels,
                int out_channels,
                int height,
                int width,
                int dilation,
                ConvPaddingMode padding_mode) {
    const int plane = height * width;
    for (int oc = 0; oc < out_channels; ++oc) {  // output channel 
        for (int y = 0; y < height; ++y) {       // y : vertical 
            for (int x = 0; x < width; ++x) {    // x : horizontal
                data_t sum = (bias != 0) ? (data_t)bias[oc] : 0.0f; // ternary operator: means like if-else condition; also in data_t format - if true start sum at bias[oc]
                for (int ic = 0; ic < in_channels; ++ic) {          // ic : input channel
                    for (int ky = 0; ky < 3; ++ky) {                // kernel channel 
                        for (int kx = 0; kx < 3; ++kx) {
                            int iy = y + (ky - 1) * dilation;       
                            int ix = x + (kx - 1) * dilation;
                            if (padding_mode == CONV_REPLICATE_PADDING) {  // padding to see zeroes 
                                if (iy < 0) iy = 0;
                                if (iy >= height) iy = height - 1;
                                if (ix < 0) ix = 0;
                                if (ix >= width) ix = width - 1;
                            } else if (iy < 0 || iy >= height ||
                                       ix < 0 || ix >= width) {
                                continue;
                            }
                            const int input_index = ic * plane + iy * width + ix;
                            const int weight_index =
                                ((oc * in_channels + ic) * 9) + ky * 3 + kx;
                            sum += input[input_index] * (data_t)weights[weight_index];   // multiply and add 
                        }
                    }
                }
                output[oc * plane + y * width + x] = sum;
            }
        }
    }
}

void conv2d_1x1(const data_t *input,
                data_t *output,
                const float *weights,
                const float *bias,
                int in_channels,
                int out_channels,
                int height,
                int width) {
    const int plane = height * width;
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int p = 0; p < plane; ++p) {
            data_t sum = (bias != 0) ? (data_t)bias[oc] : 0.0f;
            for (int ic = 0; ic < in_channels; ++ic) {
                sum += input[ic * plane + p] *
                       (data_t)weights[oc * in_channels + ic];
            }
            output[oc * plane + p] = sum;
        }
    }
}

void adaptive_norm_activation(data_t *features,
                              int channels,
                              int height,
                              int width,
                              data_t w0,
                              data_t w1,
                              const float *gamma,
                              const float *beta,
                              NormActivation activation) {
    const int plane = height * width;
    const data_t count = (data_t)plane;

    for (int c = 0; c < channels; ++c) {
        data_t sum = 0.0f;
        for (int p = 0; p < plane; ++p) {
            sum += features[c * plane + p];
        }
        const data_t mean = sum / count;

        data_t variance_sum = 0.0f;
        for (int p = 0; p < plane; ++p) {
            const data_t centered = features[c * plane + p] - mean;
            variance_sum += centered * centered;
        }
        data_t variance = variance_sum / count;
        if (variance < 0.0f) variance = 0.0f;
        const data_t inv_std = 1.0f / asmf_sqrt(variance + INSTANCE_NORM_EPS);

        for (int p = 0; p < plane; ++p) {
            const int index = c * plane + p;
            const data_t x = features[index];
            const data_t normalized =
                ((x - mean) * inv_std) * (data_t)gamma[c] + (data_t)beta[c];
            data_t y = w0 * x + w1 * normalized;

            if (activation == NORM_RELU && y < 0.0f) {
                y = 0.0f;
            } else if (activation == NORM_LEAKY_RELU && y < 0.0f) {
                y *= 0.2f;
            } else if (activation == NORM_SIGMOID) {
                y = 1.0f / (1.0f + asmf_exp(-y));
            }
            features[index] = y;
        }
    }
}

void resize_bilinear_align_false(const data_t *input,
                                 data_t *output,
                                 int channels,
                                 int src_height,
                                 int src_width,
                                 int dst_height,
                                 int dst_width) {
    const int src_plane = src_height * src_width;
    const int dst_plane = dst_height * dst_width;
    for (int c = 0; c < channels; ++c) {
        for (int y = 0; y < dst_height; ++y) {
            data_t fy = ((data_t)y + 0.5f) *
                        (data_t)src_height / (data_t)dst_height - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > (data_t)(src_height - 1))
                fy = (data_t)(src_height - 1);
            const int y0 = (int)fy;
            int y1 = y0 + 1;
            if (y1 >= src_height) y1 = src_height - 1;
            const data_t wy = fy - (data_t)y0;

            for (int x = 0; x < dst_width; ++x) {
                data_t fx = ((data_t)x + 0.5f) *
                            (data_t)src_width / (data_t)dst_width - 0.5f;
                if (fx < 0.0f) fx = 0.0f;
                if (fx > (data_t)(src_width - 1))
                    fx = (data_t)(src_width - 1);
                const int x0 = (int)fx;
                int x1 = x0 + 1;
                if (x1 >= src_width) x1 = src_width - 1;
                const data_t wx = fx - (data_t)x0;

                const int base = c * src_plane;
                const data_t v00 = input[base + y0 * src_width + x0];
                const data_t v01 = input[base + y0 * src_width + x1];
                const data_t v10 = input[base + y1 * src_width + x0];
                const data_t v11 = input[base + y1 * src_width + x1];
                const data_t top = v00 + wx * (v01 - v00);
                const data_t bottom = v10 + wx * (v11 - v10);
                output[c * dst_plane + y * dst_width + x] =
                    top + wy * (bottom - top);
            }
        }
    }
}
