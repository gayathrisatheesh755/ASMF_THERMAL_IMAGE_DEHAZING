#include "mdf_net.h"
#include "guided_filter.h"
#include "nn_ops.h"
#include "asmf_math.h"
#include "asmf_config.h"
static void sigmoid_trans(const data_t *input,
                          data_t *output,
                          int channels,
                          int height,
                          int width) {
    const int plane = height * width;
    const int total = channels * plane;
    data_t sum = 0.0f;
    for (int i = 0; i < total; ++i) sum += input[i];
    const data_t a = sum / (data_t)total;

    data_t c = 0.25f * a;
    if (c < 0.001f) c = 0.001f;
    data_t b = 0.5f + 0.5f * a;
    if (b > 1.0f) b = 1.0f;
    const data_t d = c - c * 0.5f;
    const data_t e = b + (1.0f - b) * 0.5f;
    const data_t k1 = d / c;
    const data_t k2 = (a - d) / (a - c);
    const data_t k3 = (e - a) / (b - a);
    const data_t k4 = (1.0f - e) / (1.0f - b);
    const data_t b1 = 0.0f;
    const data_t b2 = (a * d - a * c) / (a - c);
    const data_t b3 = (b * a - e * a) / (b - a);
    const data_t b4 = (e - b) / (1.0f - b);

    for (int i = 0; i < total; ++i) {
        const data_t x = input[i];
        const data_t y1 = k1 * x + b1;
        const data_t y2 = k2 * x + b2;
        const data_t y3 = k3 * x + b3;
        const data_t y4 = k4 * x + b4;
        const data_t j1 = (x <= c) ? 1.0f : 0.0f;
        const data_t j2 = (x <= a && x > c) ? 1.0f : 0.0f;
        const data_t j3 = (x <= b && x > a) ? 1.0f : 0.0f;
        const data_t j4 = (x > b) ? 1.0f : 0.0f;
        output[i] = y1 * j1 + y2 * j2 + y3 * j3 + y4 * j4;
    }
}

static void weight_net_one_channel(const data_t *input,
                                   data_t *weight_output) {
    static data_t feature_a[MDF_FEATURES * LOW_PIXELS];
    static data_t feature_b[MDF_FEATURES * LOW_PIXELS];

    const data_t norm_w0 = (data_t)mdf_weights::block_block_norm_w_0[0];   //check
    const data_t norm_w1 = (data_t)mdf_weights::block_block_norm_w_1[0];   //check
    const float *gamma =
        mdf_weights::block_block_norm_in_norm_weight; //check
    const float *beta =
        mdf_weights::block_block_norm_in_norm_bias;   //check

    // W_Net.net.0: one grayscale channel -> 64 features.
    conv2d_3x3(input,
               feature_a,
               mdf_weights::block_block_net_0_weight, //check
               0,
               1,
               MDF_FEATURES,
               LOW_H,
               LOW_W,
               1,
               CONV_ZERO_PADDING);
    adaptive_norm_activation(feature_a, MDF_FEATURES, LOW_H, LOW_W,
                             norm_w0, norm_w1, gamma, beta,
                             NORM_LEAKY_RELU);

    data_t *current = feature_a;
    data_t *next = feature_b;
    for (int layer = 1; layer < MDF_LAYERS; ++layer) {
        const int dilation = 1 << layer;
        const float *weights = 0;
        if (layer == 1) weights = mdf_weights::block_block_net_3_weight;       //check
        else if (layer == 2) weights = mdf_weights::block_block_net_6_weight;  //check
        else if (layer == 3) weights = mdf_weights::block_block_net_9_weight;  //check
        else if (layer == 4) weights = mdf_weights::block_block_net_12_weight; //check
        else weights = mdf_weights::block_block_net_15_weight;                 //check

        conv2d_3x3(current, next, weights, 0,
                   MDF_FEATURES, MDF_FEATURES,
                   LOW_H, LOW_W, dilation, CONV_ZERO_PADDING);
        adaptive_norm_activation(next, MDF_FEATURES, LOW_H, LOW_W,
                                 norm_w0, norm_w1, gamma, beta,
                                 NORM_LEAKY_RELU);
        data_t *swap = current;
        current = next;
        next = swap;
    }

    // Final feature convolution, normalization/activation, and 1x1 weight head.
    conv2d_3x3(current,
               next,
               mdf_weights::block_block_net_18_weight,
               0,
               MDF_FEATURES,
               MDF_FEATURES,
               LOW_H,
               LOW_W,
               1,
               CONV_ZERO_PADDING);
    adaptive_norm_activation(next, MDF_FEATURES, LOW_H, LOW_W,
                             norm_w0, norm_w1, gamma, beta,
                             NORM_LEAKY_RELU);
    conv2d_1x1(next,
               weight_output,
               mdf_weights::block_block_net_21_weight,
               mdf_weights::block_block_net_21_bias,
               MDF_FEATURES,
               1,
               LOW_H,
               LOW_W);
}

void mdf_net(const data_t *candidate_images, data_t *output) {
#pragma HLS INLINE off

    static data_t low_raw[MDF_IMAGE_CHANNELS * LOW_PIXELS];
    static data_t low_sigmoid[MDF_IMAGE_CHANNELS * LOW_PIXELS];
    static data_t high_sigmoid[MDF_IMAGE_CHANNELS * IMG_PIXELS];
    static data_t low_mixed[MDF_MIXED_CHANNELS * LOW_PIXELS];
    static data_t high_mixed[MDF_MIXED_CHANNELS * IMG_PIXELS];
    static data_t weights_low[MDF_MIXED_CHANNELS * LOW_PIXELS];
    static data_t weights_high[MDF_MIXED_CHANNELS * IMG_PIXELS];

    // ------------------------------------------------------------
    // 1. Resize input images
    // ------------------------------------------------------------
    resize_bilinear_align_false(candidate_images,
                                low_raw,
                                MDF_IMAGE_CHANNELS,
                                IMG_H,
                                IMG_W,
                                LOW_H,
                                LOW_W);

    // ------------------------------------------------------------
    // 2. Sigmoid transformations
    // ------------------------------------------------------------
    sigmoid_trans(low_raw, low_sigmoid,
                  MDF_IMAGE_CHANNELS, LOW_H, LOW_W);

    sigmoid_trans(candidate_images, high_sigmoid,
                  MDF_IMAGE_CHANNELS, IMG_H, IMG_W);

    // ------------------------------------------------------------
    // 3. Channel mixing
    // ------------------------------------------------------------
    for (int c = 0; c < MDF_IMAGE_CHANNELS; ++c) {
#pragma HLS LOOP_TRIPCOUNT min=7 max=7 avg=7

        for (int p = 0; p < LOW_PIXELS; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=LOW_PIXELS avg=LOW_PIXELS

            low_mixed[c * LOW_PIXELS + p] =
                low_sigmoid[c * LOW_PIXELS + p];

            low_mixed[(c + MDF_IMAGE_CHANNELS) * LOW_PIXELS + p] =
                low_raw[c * LOW_PIXELS + p];
        }

        for (int p = 0; p < IMG_PIXELS; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=IMG_PIXELS avg=IMG_PIXELS

            high_mixed[c * IMG_PIXELS + p] =
                high_sigmoid[c * IMG_PIXELS + p];

            high_mixed[(c + MDF_IMAGE_CHANNELS) * IMG_PIXELS + p] =
                candidate_images[c * IMG_PIXELS + p];
        }
    }

    // ------------------------------------------------------------
    // 4. Weight network: repeated for every mixed channel
    // ------------------------------------------------------------
    for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
#pragma HLS LOOP_TRIPCOUNT min=14 max=14 avg=14

        weight_net_one_channel(low_mixed + c * LOW_PIXELS,
                               weights_low + c * LOW_PIXELS);
    }

    // ------------------------------------------------------------
    // 5. Fast guided filtering
    // ------------------------------------------------------------
    fast_guided_filter(low_mixed,
                       weights_low,
                       high_mixed,
                       weights_high,
                       MDF_MIXED_CHANNELS,
                       LOW_H,
                       LOW_W,
                       IMG_H,
                       IMG_W,
                       MDF_GUIDED_RADIUS,
                       MDF_GUIDED_EPS);

    // ------------------------------------------------------------
    // 6. Weight normalization and final image fusion
    // ------------------------------------------------------------
    for (int p = 0; p < IMG_PIXELS; ++p) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=IMG_PIXELS avg=IMG_PIXELS

        data_t denominator = 0.0f;

        for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
#pragma HLS LOOP_TRIPCOUNT min=14 max=14 avg=14

            const int index = c * IMG_PIXELS + p;

            const data_t value =
                asmf_abs(weights_high[index]) + MDF_WEIGHT_EPS;

            weights_high[index] = value;
            denominator += value;
        }

        data_t fused = 0.0f;

        for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
#pragma HLS LOOP_TRIPCOUNT min=14 max=14 avg=14

            const int index = c * IMG_PIXELS + p;

            const data_t normalized_weight =
                weights_high[index] / denominator;

            fused += normalized_weight * high_mixed[index];
        }

        output[p] = asmf_clamp01(fused);
    }
}