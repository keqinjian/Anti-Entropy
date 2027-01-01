#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include <string.h>

_Static_assert(QK_K == 256, "unexpected K superblock width");
_Static_assert(sizeof(block_q2_K) == 84, "unexpected Q2_K layout");
_Static_assert(sizeof(block_q3_K) == 110, "unexpected Q3_K layout");

void reference_q2(const unsigned char *block, float *out) {
    block_q2_K x;
    memcpy(&x, block, sizeof(x));
    dequantize_row_q2_K(&x, out, QK_K);
}

void reference_q3(const unsigned char *block, float *out) {
    block_q3_K x;
    memcpy(&x, block, sizeof(x));
    dequantize_row_q3_K(&x, out, QK_K);
}

void quantize_q2(const float *in, unsigned char *block) {
    block_q2_K x;
    quantize_row_q2_K_ref(in, &x, QK_K);
    memcpy(block, &x, sizeof(x));
}

void quantize_q3(const float *in, unsigned char *block) {
    block_q3_K x;
    quantize_row_q3_K_ref(in, &x, QK_K);
    memcpy(block, &x, sizeof(x));
}
