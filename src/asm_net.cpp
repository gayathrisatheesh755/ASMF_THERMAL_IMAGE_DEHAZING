#include "asm_net.h"
#include "nn_ops.h"

void asm_net(const data_t *input,
             data_t *J,
             data_t *transmission) {
#pragma HLS INLINE off

    const int plane = IMG_PIXELS;
    static data_t feature_a[ASMS_CHANNELS * IMG_PIXELS];
    static data_t feature_b[ASMS_CHANNELS * IMG_PIXELS];
    static data_t transmission_raw[ASMS_OUTPUT_CHANNELS * IMG_PIXELS];

    // MSD_Block.in_conv: 1 -> 64, replicate padding, AdaptiveNorm, ReLU.
    conv2d_3x3(input,
               feature_a,
               asms_weights::backbone_in_conv_0_weight,
               asms_weights::backbone_in_conv_0_bias,
               1,
               ASMS_CHANNELS,
               IMG_H,
               IMG_W,
               1,
               CONV_REPLICATE_PADDING);
    adaptive_norm_activation(feature_a,
                             ASMS_CHANNELS,
                             IMG_H,
                             IMG_W,
                             asms_weights::backbone_in_conv_1_w_0[0],
                             asms_weights::backbone_in_conv_1_w_1[0],
                             asms_weights::backbone_in_conv_1_in_norm_weight,
                             asms_weights::backbone_in_conv_1_in_norm_bias,
                             NORM_RELU);

    // MSD_Block stores the same self.conv module eight times in a ModuleList.
    data_t *current = feature_a;
    data_t *next = feature_b;
    for (int block = 0; block < ASMS_BLOCKS; ++block) {
        conv2d_3x3(current,
                   next,
                   asms_weights::backbone_blocks_0_0_weight,
                   asms_weights::backbone_blocks_0_0_bias,
                   ASMS_CHANNELS,
                   ASMS_CHANNELS,
                   IMG_H,
                   IMG_W,
                   1,
                   CONV_REPLICATE_PADDING);
        adaptive_norm_activation(next,
                                 ASMS_CHANNELS,
                                 IMG_H,
                                 IMG_W,
                                 asms_weights::backbone_blocks_0_1_w_0[0],
                                 asms_weights::backbone_blocks_0_1_w_1[0],
                                 asms_weights::backbone_blocks_0_1_in_norm_weight,
                                 asms_weights::backbone_blocks_0_1_in_norm_bias,
                                 NORM_RELU);
        for (int i = 0; i < ASMS_CHANNELS * plane; ++i) {
            next[i] += current[i];
        }
        data_t *swap = current;
        current = next;
        next = swap;
    }

    // MSD_Block.outc: 64 -> inference_iteration, replicate padding, AdaptiveNorm, sigmoid.
    conv2d_3x3(current,
               transmission_raw,
               asms_weights::backbone_outc_0_weight,
               asms_weights::backbone_outc_0_bias,
               ASMS_CHANNELS,
               ASMS_OUTPUT_CHANNELS,
               IMG_H,
               IMG_W,
               1,
               CONV_REPLICATE_PADDING);
    adaptive_norm_activation(transmission_raw,
                             ASMS_OUTPUT_CHANNELS,
                             IMG_H,
                             IMG_W,
                             asms_weights::backbone_outc_1_w_0[0],
                             asms_weights::backbone_outc_1_w_1[0],
                             asms_weights::backbone_outc_1_in_norm_weight,
                             asms_weights::backbone_outc_1_in_norm_bias,
                             NORM_SIGMOID);

    // Lowbound_Block with lower clamp to prevent near-zero division spikes.
    for (int c = 0; c < ASMS_OUTPUT_CHANNELS; ++c) {
        for (int p = 0; p < plane; ++p) {
            const data_t x = input[p];
            data_t t = 1.0f - x + x * transmission_raw[c * plane + p];
            //if (t < ASMS_MIN_TRANSMISSION)
            //    t = ASMS_MIN_TRANSMISSION;
            if (t > 1.0f) t = 1.0f;
            transmission[c * plane + p] = t;
            const data_t L = 1.0f - t;
            J[c * plane + p] =
                (x - L) / (t + ASMS_TRANSMISSION_EPS);
        }
    }
}