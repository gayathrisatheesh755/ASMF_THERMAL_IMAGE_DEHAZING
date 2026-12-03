static inline act_t requantize_q31(
    acc_t acc,
    mult_t scale_integer,
    int32_t out_zp)
{
    const int64_t product = (int64_t)acc * scale_integer;

    // Extract integer part and fractional rounding bit.
    const int64_t result = product >> 31;
    const uint64_t round_bit =
        ((uint64_t)product >> 30) & 1ULL;

    // Round to nearest.
    const int64_t rounded =
        result + (int64_t)round_bit;

    // Add zero point.
    const int64_t level = rounded + out_zp;

    // Saturate to UINT8.
    if (level < ACT_QMIN)
        return (act_t)ACT_QMIN;

    if (level > ACT_QMAX)
        return (act_t)ACT_QMAX;

    return (act_t)level;
}
