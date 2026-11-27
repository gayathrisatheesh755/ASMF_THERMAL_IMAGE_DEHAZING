#include "guided_filter.h"
#include "nn_ops.h"

static void box_statistics(const data_t *x,
                           const data_t *y,
                           int height,
                           int width,
                           int radius,
                           data_t *mean_x,
                           data_t *mean_y,
                           data_t *cov_xy,
                           data_t *var_x) {
    for (int row = 0; row < height; ++row) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=256
        int y0 = row - radius;
        int y1 = row + radius;
        if (y0 < 0) y0 = 0;
        if (y1 >= height) y1 = height - 1;

        for (int col = 0; col < width; ++col) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=320
            int x0 = col - radius;
            int x1 = col + radius;
            if (x0 < 0) x0 = 0;
            if (x1 >= width) x1 = width - 1;

            data_t sum_x = 0.0f;
            data_t sum_y = 0.0f;
            data_t sum_xy = 0.0f;
            data_t sum_x2 = 0.0f;
            for (int yy = y0; yy <= y1; ++yy) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=7
                for (int xx = x0; xx <= x1; ++xx) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=7
                    const int p = yy * width + xx;
                    const data_t xv = x[p];
                    const data_t yv = y[p];
                    sum_x += xv;
                    sum_y += yv;
                    sum_xy += xv * yv;
                    sum_x2 += xv * xv;
                }
            }

            const data_t n =
                (data_t)((y1 - y0 + 1) * (x1 - x0 + 1));
            const data_t mx = sum_x / n;
            const data_t my = sum_y / n;
            mean_x[row * width + col] = mx;
            mean_y[row * width + col] = my;
            cov_xy[row * width + col] = sum_xy / n - mx * my;
            var_x[row * width + col] = sum_x2 / n - mx * mx;
        }
    }
}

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
                        data_t epsilon) {
    const int lr_plane = lr_height * lr_width;
    const int hr_plane = hr_height * hr_width;

    static data_t mean_x[LOW_PIXELS];
    static data_t mean_y[LOW_PIXELS];
    static data_t cov_xy[LOW_PIXELS];
    static data_t var_x[LOW_PIXELS];
    static data_t coeff_a[LOW_PIXELS];
    static data_t coeff_b[LOW_PIXELS];
    static data_t up_a[IMG_PIXELS];
    static data_t up_b[IMG_PIXELS];

    for (int c = 0; c < channels; ++c) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=7
        const data_t *x = lr_guide + c * lr_plane;
        const data_t *y = lr_weights + c * lr_plane;
        box_statistics(x, y, lr_height, lr_width, radius,
                       mean_x, mean_y, cov_xy, var_x);

        for (int p = 0; p < lr_plane; ++p) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=81290
            const data_t a = cov_xy[p] / (var_x[p] + epsilon);
            coeff_a[p] = a;
            coeff_b[p] = mean_y[p] - a * mean_x[p];
        }

        resize_bilinear_align_false(coeff_a, up_a, 1,
                                    lr_height, lr_width,
                                    hr_height, hr_width);
        resize_bilinear_align_false(coeff_b, up_b, 1,
                                    lr_height, lr_width,
                                    hr_height, hr_width);

        const data_t *hr_x = hr_guide + c * hr_plane;
        data_t *hr_y = hr_weights + c * hr_plane;
        for (int p = 0; p < hr_plane; ++p) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=327680
            hr_y[p] = up_a[p] * hr_x[p] + up_b[p];
        }
    }
}
