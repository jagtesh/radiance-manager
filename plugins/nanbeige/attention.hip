// 24 waves x 16 rows / 6 = 64 prefill positions. Decode holds ten positions.
#define R4D_ATTN_GQA 6
#define R4D_ATTN_H128 1
#define R4D_ATTN_H256 0
#define G8_MAX_DECODE_ROWS 60
#include "r4d_attn_paged_gqa8.hip"
