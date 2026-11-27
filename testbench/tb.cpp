#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <cmath>
#include <vector>
#include <string>
#include <cstdint>

#if defined(_WIN32)
#include <direct.h>
#define MKDIR(dir) _mkdir(dir)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define MKDIR(dir) mkdir(dir, 0777)
#endif

// HLS and Core Project Headers
#include "asmf_config.h"
#include "asmf_math.h"
#include "asmf_top.h"
#include "asm_net.h"
#include "mdf_net.h"
#include "guided_filter.h"
#include "nn_ops.h"
#include "00171.h"

// Single Matrix Header in the same source folder
#include "00171.h"

using Clock = std::chrono::high_resolution_clock;
using DurationMs = std::chrono::duration<double, std::milli>;

// -----------------------------------------------------------------
// BMP Packing Structures & Utility Functions for Visual Outputs
// -----------------------------------------------------------------
#pragma pack(push, 1)
struct BMPHeader {
    uint16_t bfType{0x4D42};
    uint32_t bfSize{0};
    uint16_t bfReserved1{0};
    uint16_t bfReserved2{0};
    uint32_t bfOffBits{54};
};

struct BMPInfoHeader {
    uint32_t biSize{40};
    int32_t  biWidth{0};
    int32_t  biHeight{0};
    uint16_t biPlanes{1};
    uint16_t biBitCount{24};
    uint32_t biCompression{0};
    uint32_t biSizeImage{0};
    int32_t  biXPelsPerMeter{2835};
    int32_t  biYPelsPerMeter{2835};
    uint32_t biClrUsed{0};
    uint32_t biClrImportant{0};
};
#pragma pack(pop)

static void print_layer_log(const char* stage, const char* name, double ms) {
    std::cout << "  [" << std::left << std::setw(10) << stage << "] "
              << std::left << std::setw(42) << name
              << " | Time: " << std::right << std::setw(8) << std::fixed << std::setprecision(3)
              << ms << " ms" << std::endl;
}

static void print_stats(const char* label, const data_t* data, size_t count) {
    if (count == 0) return;
    data_t min_v = data[0], max_v = data[0];
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        data_t v = data[i];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum += v;
    }
    std::cout << "      -> STATS [" << std::left << std::setw(24) << label << "]"
              << " Min: " << std::right << std::setw(7) << std::setprecision(4) << min_v
              << " | Max: " << std::right << std::setw(7) << std::setprecision(4) << max_v
              << " | Mean: " << std::right << std::setw(7) << std::setprecision(4) << (sum / count)
              << std::endl;
}

static bool save_bmp_grayscale(const std::string& path, const data_t* buf, int h, int w) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) return false;

    int pad = (4 - (w * 3) % 4) % 4;
    uint32_t img_size = (w * 3 + pad) * h;

    BMPHeader header;
    BMPInfoHeader ih;
    header.bfSize = sizeof(header) + sizeof(ih) + img_size;
    header.bfOffBits = sizeof(header) + sizeof(ih);
    ih.biWidth = w;
    ih.biHeight = h;
    ih.biBitCount = 24;
    ih.biSizeImage = img_size;

    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(&ih), sizeof(ih));

    uint8_t zero = 0;
    for (int r = h - 1; r >= 0; --r) {
        for (int c = 0; c < w; ++c) {
            data_t v = buf[r * w + c];
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            uint8_t p = static_cast<uint8_t>(v * 255.0f);
            uint8_t rgb[3] = {p, p, p};
            file.write(reinterpret_cast<const char*>(rgb), 3);
        }
        for (int p = 0; p < pad; ++p) file.write(reinterpret_cast<const char*>(&zero), 1);
    }
    file.close();
    return true;
}

static double compute_psnr(const data_t* orig, const data_t* proc, size_t size) {
    double mse = 0.0;
    for (size_t i = 0; i < size; ++i) {
        double diff = static_cast<double>(orig[i]) - static_cast<double>(proc[i]);
        mse += diff * diff;
    }
    mse /= static_cast<double>(size);
    if (mse < 1e-10) return 99.99;
    return 10.0 * std::log10(1.0 / mse);
}

// -----------------------------------------------------------------
// Local MDF Profiling Helpers (mirrors static helpers in mdf_net.cpp)
// -----------------------------------------------------------------
static void tb_sigmoid_trans(const data_t *input,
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

static void tb_weight_net_one_channel(const data_t *input,
                                      data_t *weight_output) {
    static data_t feature_a[MDF_FEATURES * LOW_PIXELS];
    static data_t feature_b[MDF_FEATURES * LOW_PIXELS];

    const data_t norm_w0 = (data_t)mdf_weights::block_block_norm_w_0[0];
    const data_t norm_w1 = (data_t)mdf_weights::block_block_norm_w_1[0];
    const float *gamma = mdf_weights::block_block_norm_in_norm_weight;
    const float *beta = mdf_weights::block_block_norm_in_norm_bias;

    conv2d_3x3(input, feature_a, mdf_weights::block_block_net_0_weight, 0,
               1, MDF_FEATURES, LOW_H, LOW_W, 1, CONV_ZERO_PADDING);
    adaptive_norm_activation(feature_a, MDF_FEATURES, LOW_H, LOW_W,
                             norm_w0, norm_w1, gamma, beta, NORM_LEAKY_RELU);

    data_t *current = feature_a;
    data_t *next = feature_b;
    for (int layer = 1; layer < MDF_LAYERS; ++layer) {
        const int dilation = 1 << layer;
        const float *weights = 0;
        if (layer == 1) weights = mdf_weights::block_block_net_3_weight;
        else if (layer == 2) weights = mdf_weights::block_block_net_6_weight;
        else if (layer == 3) weights = mdf_weights::block_block_net_9_weight;
        else if (layer == 4) weights = mdf_weights::block_block_net_12_weight;
        else weights = mdf_weights::block_block_net_15_weight;

        conv2d_3x3(current, next, weights, 0,
                   MDF_FEATURES, MDF_FEATURES, LOW_H, LOW_W, dilation, CONV_ZERO_PADDING);
        adaptive_norm_activation(next, MDF_FEATURES, LOW_H, LOW_W,
                                 norm_w0, norm_w1, gamma, beta, NORM_LEAKY_RELU);
        data_t *swap = current;
        current = next;
        next = swap;
    }

    conv2d_3x3(current, next, mdf_weights::block_block_net_18_weight, 0,
               MDF_FEATURES, MDF_FEATURES, LOW_H, LOW_W, 1, CONV_ZERO_PADDING);
    adaptive_norm_activation(next, MDF_FEATURES, LOW_H, LOW_W,
                             norm_w0, norm_w1, gamma, beta, NORM_LEAKY_RELU);
    conv2d_1x1(next, weight_output,
               mdf_weights::block_block_net_21_weight,
               mdf_weights::block_block_net_21_bias,
               MDF_FEATURES, 1, LOW_H, LOW_W);
}


//===========================================================================
// -----------------------------------------------------------------
// Sub-module Profiling Routines
// -----------------------------------------------------------------
void profile_asm_net(const data_t* input, data_t* J, data_t* transmission) {
    const int plane = IMG_PIXELS;
    static data_t feature_a[ASMS_CHANNELS * IMG_PIXELS];
    static data_t feature_b[ASMS_CHANNELS * IMG_PIXELS];
    static data_t transmission_raw[ASMS_OUTPUT_CHANNELS * IMG_PIXELS];

    std::cout << "\n  --- [ASMS-NET DETAILED LAYER EXECUTION] ---" << std::endl;

    auto t0 = Clock::now();
    conv2d_3x3(input, feature_a, asms_weights::backbone_in_conv_0_weight,
               asms_weights::backbone_in_conv_0_bias, 1, ASMS_CHANNELS, IMG_H, IMG_W, 1, CONV_REPLICATE_PADDING);
    adaptive_norm_activation(feature_a, ASMS_CHANNELS, IMG_H, IMG_W,
                             asms_weights::backbone_in_conv_1_w_0[0], asms_weights::backbone_in_conv_1_w_1[0],
                             asms_weights::backbone_in_conv_1_in_norm_weight, asms_weights::backbone_in_conv_1_in_norm_bias, NORM_RELU);
    auto t1 = Clock::now();
    print_layer_log("ASMS", "backbone.in_conv (1->64, Conv3x3+Norm+ReLU)", DurationMs(t1 - t0).count());
    print_stats("feature_a (InConv)", feature_a, ASMS_CHANNELS * plane);

    data_t *current = feature_a;
    data_t *next = feature_b;
    for (int block = 0; block < ASMS_BLOCKS; ++block) {
        auto tb0 = Clock::now();
        conv2d_3x3(current, next, asms_weights::backbone_blocks_0_0_weight, asms_weights::backbone_blocks_0_0_bias,
                   ASMS_CHANNELS, ASMS_CHANNELS, IMG_H, IMG_W, 1, CONV_REPLICATE_PADDING);
        adaptive_norm_activation(next, ASMS_CHANNELS, IMG_H, IMG_W,
                                 asms_weights::backbone_blocks_0_1_w_0[0], asms_weights::backbone_blocks_0_1_w_1[0],
                                 asms_weights::backbone_blocks_0_1_in_norm_weight, asms_weights::backbone_blocks_0_1_in_norm_bias, NORM_RELU);
        for (int i = 0; i < ASMS_CHANNELS * plane; ++i) next[i] += current[i];

        data_t *swap = current; current = next; next = swap;
        auto tb1 = Clock::now();

        std::string blk_name = "backbone.blocks[" + std::to_string(block) + "] (Residual 64->64)";
        print_layer_log("ASMS", blk_name.c_str(), DurationMs(tb1 - tb0).count());
    }
    print_stats("current (Residual Output)", current, ASMS_CHANNELS * plane);

    auto t2 = Clock::now();
    conv2d_3x3(current, transmission_raw, asms_weights::backbone_outc_0_weight, asms_weights::backbone_outc_0_bias,
               ASMS_CHANNELS, ASMS_OUTPUT_CHANNELS, IMG_H, IMG_W, 1, CONV_REPLICATE_PADDING);
    adaptive_norm_activation(transmission_raw, ASMS_OUTPUT_CHANNELS, IMG_H, IMG_W,
                             asms_weights::backbone_outc_1_w_0[0], asms_weights::backbone_outc_1_w_1[0],
                             asms_weights::backbone_outc_1_in_norm_weight, asms_weights::backbone_outc_1_in_norm_bias, NORM_SIGMOID);
    auto t3 = Clock::now();
    print_layer_log("ASMS", "backbone.outc (64->6, Conv3x3+Sigmoid)", DurationMs(t3 - t2).count());

    auto t4 = Clock::now();
    for (int c = 0; c < ASMS_OUTPUT_CHANNELS; ++c) {
        for (int p = 0; p < plane; ++p) {
            const data_t x = input[p];
            data_t t = 1.0f - x + x * transmission_raw[c * plane + p];
            if (t < ASMS_MIN_TRANSMISSION) t = ASMS_MIN_TRANSMISSION;
            if (t > 1.0f) t = 1.0f;
            transmission[c * plane + p] = t;
            const data_t L = 1.0f - t;
            J[c * plane + p] = (x - L) / (t + ASMS_TRANSMISSION_EPS);
        }
    }
    auto t5 = Clock::now();
    print_layer_log("ASMS", "Lowbound_Block Physics Recon (6 Candidates)", DurationMs(t5 - t4).count());
    print_stats("Clamped Transmission Map", transmission, ASMS_OUTPUT_CHANNELS * plane);
    print_stats("Reconstructed J Candidates", J, ASMS_OUTPUT_CHANNELS * plane);
}

void profile_mdf_net(const data_t* candidates, data_t* output) {
    std::cout << "\n  --- [MDF-NET DETAILED LAYER EXECUTION] ---" << std::endl;

    static data_t low_raw[MDF_IMAGE_CHANNELS * LOW_PIXELS];
    static data_t low_sigmoid[MDF_IMAGE_CHANNELS * LOW_PIXELS];
    static data_t high_sigmoid[MDF_IMAGE_CHANNELS * IMG_PIXELS];
    static data_t low_mixed[MDF_MIXED_CHANNELS * LOW_PIXELS];
    static data_t high_mixed[MDF_MIXED_CHANNELS * IMG_PIXELS];
    static data_t weights_low[MDF_MIXED_CHANNELS * LOW_PIXELS];
    static data_t weights_high[MDF_MIXED_CHANNELS * IMG_PIXELS];

    auto t0 = Clock::now();
    resize_bilinear_align_false(candidates, low_raw, MDF_IMAGE_CHANNELS,
                                IMG_H, IMG_W, LOW_H, LOW_W);
    tb_sigmoid_trans(low_raw, low_sigmoid, MDF_IMAGE_CHANNELS, LOW_H, LOW_W);
    tb_sigmoid_trans(candidates, high_sigmoid, MDF_IMAGE_CHANNELS, IMG_H, IMG_W);

    for (int c = 0; c < MDF_IMAGE_CHANNELS; ++c) {
        for (int p = 0; p < LOW_PIXELS; ++p) {
            low_mixed[c * LOW_PIXELS + p] = low_sigmoid[c * LOW_PIXELS + p];
            low_mixed[(c + MDF_IMAGE_CHANNELS) * LOW_PIXELS + p] = low_raw[c * LOW_PIXELS + p];
        }
        for (int p = 0; p < IMG_PIXELS; ++p) {
            high_mixed[c * IMG_PIXELS + p] = high_sigmoid[c * IMG_PIXELS + p];
            high_mixed[(c + MDF_IMAGE_CHANNELS) * IMG_PIXELS + p] = candidates[c * IMG_PIXELS + p];
        }
    }
    auto t1 = Clock::now();
    print_layer_log("MDF", "Downsample + SigmoidTrans + Mix (14 Ch)", DurationMs(t1 - t0).count());

    for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
        auto tw0 = Clock::now();
        tb_weight_net_one_channel(low_mixed + c * LOW_PIXELS,
                                  weights_low + c * LOW_PIXELS);
        auto tw1 = Clock::now();

        std::string w_name = "W_Net (8-Layer CAN) [Mixed Ch " + std::to_string(c) + "]";
        print_layer_log("MDF", w_name.c_str(), DurationMs(tw1 - tw0).count());
    }
    print_stats("LR Weight Features (14 Ch)", weights_low, MDF_MIXED_CHANNELS * LOW_PIXELS);

    auto tg0 = Clock::now();
    fast_guided_filter(low_mixed, weights_low, high_mixed, weights_high,
                       MDF_MIXED_CHANNELS, LOW_H, LOW_W, IMG_H, IMG_W,
                       MDF_GUIDED_RADIUS, MDF_GUIDED_EPS);
    auto tg1 = Clock::now();
    print_layer_log("MDF", "Fast Guided Filter (Upsample & Edge Refine)", DurationMs(tg1 - tg0).count());
    print_stats("HR Guided Weights (14 Ch)", weights_high, MDF_MIXED_CHANNELS * IMG_PIXELS);

    auto tf0 = Clock::now();
    for (int p = 0; p < IMG_PIXELS; ++p) {
        data_t denominator = 0.0f;
        for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
            const int index = c * IMG_PIXELS + p;
            const data_t value = asmf_abs(weights_high[index]) + MDF_WEIGHT_EPS;
            weights_high[index] = value;
            denominator += value;
        }

        data_t fused = 0.0f;
        for (int c = 0; c < MDF_MIXED_CHANNELS; ++c) {
            const int index = c * IMG_PIXELS + p;
            const data_t normalized_weight = weights_high[index] / denominator;
            fused += normalized_weight * high_mixed[index];
        }
        output[p] = asmf_clamp01(fused);
    }
    auto tf1 = Clock::now();
    print_layer_log("MDF", "Weighted Fusion Head & Final Clamp", DurationMs(tf1 - tf0).count());
    print_stats("Fused Dehazed Output", output, IMG_PIXELS);
}

//===========================================================================
// Min-max normalisation: scale image values to [0, 1]
static void normalize_minmax(data_t* img, int n) {

    data_t mn = img[0];
    data_t mx = img[0];

    // Find minimum and maximum
    for (int i = 1; i < n; ++i) {
        if (img[i] < mn) mn = img[i];
        if (img[i] > mx) mx = img[i];
    }

    data_t range = mx - mn;

    // Avoid division by zero
    if (range > (data_t)1e-8) {
        for (int i = 0; i < n; ++i) {
            img[i] = (img[i] - mn) / range;
        }
    }
}

// -----------------------------------------------------------------
// Single-Image (00171) Testbench Entry Point
// -----------------------------------------------------------------
int main(int argc, char** argv) {
    // Point directly to your project images directory so Vitis HLS csim/build
    // writes outputs into ASMF_Oct_29/images/
    const std::string base_dir = "C:/Users/GAYATHRI/Desktop/PROJECT/ASMF_Oct_29/images";
    const std::string out_dehazed_dir = base_dir + "/dehazed_outputs";
    const std::string out_input_dir   = base_dir + "/input_imgs";

    MKDIR(base_dir.c_str());
    MKDIR(out_dehazed_dir.c_str());
    MKDIR(out_input_dir.c_str());

    std::string img_label = "00171";

    std::cout << "=================================================================" << std::endl;
    std::cout << "          ASMF-NET SINGLE-IMAGE (00171.h) C-SIM TESTBENCH          " << std::endl;
    std::cout << "=================================================================" << std::endl;
    std::cout << " Configuration:" << std::endl;
    std::cout << "  - Target HLS Dimensions : " << IMG_H << " x " << IMG_W << " (" << IMG_PIXELS << " pixels)" << std::endl;
    std::cout << "  - Output Image Base Path: " << base_dir << std::endl;
    std::cout << "=================================================================" << std::endl;

    std::vector<data_t> input_img(IMG_PIXELS);
    std::vector<data_t> output_prof(IMG_PIXELS);
    std::vector<data_t> output_top(IMG_PIXELS);
    std::vector<data_t> candidates(MDF_IMAGE_CHANNELS * IMG_PIXELS);
    std::vector<data_t> transmission(ASMS_OUTPUT_CHANNELS * IMG_PIXELS);

    std::cout << "\n Processing Target Image: " << img_label << std::endl;
std::cout << "-----------------------------------------------------------------" << std::endl;

// ---------------------------------------------------------
// STEP 0: Load and normalise original hazy input
// ---------------------------------------------------------

std::copy(
    input_matrix_00171,
    input_matrix_00171 + IMG_PIXELS,
    input_img.begin()
);

// Print statistics before normalisation
print_stats("Original Loaded Input", input_img.data(), IMG_PIXELS);

// Apply Python-equivalent min-max normalisation
normalize_minmax(input_img.data(), IMG_PIXELS);

// Print statistics after normalisation
print_stats("Min-Max Normalised Input", input_img.data(), IMG_PIXELS);

// Save the normalised input supplied to ASMF
std::string hazy_path = out_input_dir + "/" + img_label + "_hazy.bmp";

if (save_bmp_grayscale(hazy_path, input_img.data(), IMG_H, IMG_W)) {
    std::cout << "  [SUCCESS] Normalised Hazy Input saved to: "
              << hazy_path << std::endl;
}


    std::cout << "\n[STEP 1] Executing Granular Layer-by-Layer Sub-module Profiling..." << std::endl;
    std::cout << "-----------------------------------------------------------------" << std::endl;

    auto start_asm = Clock::now();
    profile_asm_net(input_img.data(), candidates.data(), transmission.data());
    auto end_asm = Clock::now();

    for (int p = 0; p < IMG_PIXELS; ++p) {
        candidates[ASMS_ITERATIONS * IMG_PIXELS + p] = input_img[p];
    }

    auto start_mdf = Clock::now();
    profile_mdf_net(candidates.data(), output_prof.data());
    auto end_mdf = Clock::now();

    std::cout << "\n-----------------------------------------------------------------" << std::endl;
    print_layer_log("TOTAL", "ASMS_Net Module", DurationMs(end_asm - start_asm).count());
    print_layer_log("TOTAL", "MDF_Net Module", DurationMs(end_mdf - start_mdf).count());

    std::cout << "\n[STEP 2] Running Top-Level Module (asmf_top)..." << std::endl;
    auto start_top = Clock::now();
    asmf_top(input_img.data(), output_top.data());
    auto end_top = Clock::now();
    print_layer_log("TOP", "asmf_top Total Execution", DurationMs(end_top - start_top).count());
    print_stats("Final Dehazed Output", output_top.data(), IMG_PIXELS);

    // Cross-check profiled pipeline vs asmf_top output
    double max_diff = 0.0;
    for (int i = 0; i < IMG_PIXELS; ++i) {
        double d = std::abs((double)output_prof[i] - (double)output_top[i]);
        if (d > max_diff) max_diff = d;
    }
    std::cout << "  [VERIFY] Max Diff (Profiled vs asmf_top): " << std::scientific << max_diff << std::fixed << std::endl;

    std::string dehazed_path = out_dehazed_dir + "/" + img_label + "_dehazed.bmp";
    if (save_bmp_grayscale(dehazed_path, output_top.data(), IMG_H, IMG_W)) {
        std::cout << "  [SUCCESS] Dehazed output visual saved to: " << dehazed_path << std::endl;
    } else {
        std::cerr << "  [FAIL] Unable to write output file to: " << dehazed_path << std::endl;
    }

    double psnr = compute_psnr(input_img.data(), output_top.data(), IMG_PIXELS);
    std::cout << "\n  [METRICS] PSNR (Hazy vs Dehazed): " << std::fixed << std::setprecision(2) << psnr << " dB" << std::endl;

    std::cout << "\n=================================================================" << std::endl;
    std::cout << "         SINGLE-IMAGE (00171.h) C-SIMULATION COMPLETED!            " << std::endl;
    std::cout << "=================================================================" << std::endl;

    return 0;
}