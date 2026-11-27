#include "asmf_top.h"
#include "asm_net.h"
#include "mdf_net.h"

void asmf_top(const data_t input[IMG_PIXELS],
              data_t output[IMG_PIXELS]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem0 depth=IMG_PIXELS
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem1 depth=IMG_PIXELS
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    static data_t candidates[MDF_IMAGE_CHANNELS * IMG_PIXELS];
    static data_t transmission[ASMS_OUTPUT_CHANNELS * IMG_PIXELS];

    data_t *J = candidates;
    asm_net(input, J, transmission);

    // The original Python pipeline concatenates all J candidates with x.
    for (int p = 0; p < IMG_PIXELS; ++p) {
        candidates[ASMS_ITERATIONS * IMG_PIXELS + p] = input[p];
    }

    mdf_net(candidates, output);
}
