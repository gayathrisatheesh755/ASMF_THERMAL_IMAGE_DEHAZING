#ifndef ASMF_CONFIG_H
#define ASMF_CONFIG_H

// Small functional baseline for C simulation. Override these at compile time
// for other static image sizes, for example -DIMG_H=64 -DIMG_W=64.
#ifndef IMG_H
#define IMG_H 256
#endif
#ifndef IMG_W
#define IMG_W 256
#endif

// The supplied test.py defaults --Scale to 6.
#ifndef ASMS_ITERATIONS
#define ASMS_ITERATIONS 6
#endif

#define ASMS_CHANNELS 64
#define ASMS_BLOCKS 8
#define ASMS_OUTPUT_CHANNELS ASMS_ITERATIONS
#define MDF_IMAGE_CHANNELS (ASMS_ITERATIONS + 1)
#define MDF_MIXED_CHANNELS (2 * MDF_IMAGE_CHANNELS)
#define MDF_FEATURES 64
#define MDF_LAYERS 6
#define MDF_GUIDED_RADIUS 3

#define IMG_PIXELS (IMG_H * IMG_W)
#define LOW_H (IMG_H / 2)
#define LOW_W (IMG_W / 2)
#define LOW_PIXELS (LOW_H * LOW_W)

#define INSTANCE_NORM_EPS 1.0e-5f
#define ASMS_MIN_TRANSMISSION 0.1f
#define ASMS_TRANSMISSION_EPS 1.0e-6f
#define MDF_GUIDED_EPS 1.0e-4f
#define MDF_WEIGHT_EPS 1.0e-8f

typedef float data_t;

static_assert(IMG_H >= 16 && IMG_W >= 16,
              "FastGuidedFilter radius 3 requires half-resolution dimensions > 7.");
static_assert((IMG_H % 2) == 0 && (IMG_W % 2) == 0,
              "IMG_H and IMG_W must be even for the source half-resolution path.");
static_assert(ASMS_ITERATIONS > 0,
              "ASMS_ITERATIONS must be positive.");
static_assert(ASMS_ITERATIONS == 6,
              "The supplied ASMS checkpoint has six output channels.");

#endif // ASMF_CONFIG_H