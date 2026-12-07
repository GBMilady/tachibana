/* Differential harness for the LNLR reader: loads an LNLR v1 image with the real
 * Lain-Language-Model/src/lain_lora.c, activates it, and prints what lain_lora_apply adds
 * for a fixed input at every layer and target. tests/lora.rs computes the same deltas with
 * the Rust reader (src/lora.rs).
 *
 *   tools/gen_lora_c_fixture.sh <path to Lain-Language-Model/src>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lain_lora.h"

/* The same exactly-representable input on both sides. */
static float input_at(int i, int layer, int target)
{
    return (float)((i * 37 + layer * 11 + target * 5) % 101) / 50.0f - 1.0f;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)size);
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) return 2;
    fclose(f);

    static LainLoraState st;
    lain_lora_init(&st);
    int idx = lain_lora_register_mem(&st, buf, (size_t)size);
    if (idx < 0) {
        printf("register %s\n", lain_lora_status_name(lain_lora_status(&st)));
        return 0;
    }
    const LainLoraBank *b = lain_lora_bank_info(&st, idx);
    printf("bank name=%s domain=%s keywords=%s aff=%d..%d wired_min=%d layers=%u dim=%u kv=%u hidden=%u rank=%u mask=%u fmt=%u alpha=%.9g\n",
           b->name, b->domain_tag, b->keywords, b->aff_min, b->aff_max, b->wired_min, b->n_layers, b->dim, b->kv_dim,
           b->hidden_dim, b->rank, b->target_mask, b->weight_fmt, (double)b->alpha);
    lain_lora_select_manual(&st, idx);
    int active = lain_lora_route_turn(&st, "", 0, 0, 0, 0, b->n_layers, b->dim, b->kv_dim, b->hidden_dim);
    printf("active %d %s\n", active, lain_lora_status_name(lain_lora_status(&st)));
    if (active < 0) return 0;
    printf("score %d %d %d\n", lain_lora_score(b, "tell me about the Wired and my navi", 0, 50),
           lain_lora_score(b, "heartwired", 500, 0), lain_lora_score(b, "", -100, 40));

    static float x[65536], out[65536];
    for (int l = 0; l < b->n_layers; ++l) {
        for (int t = 0; t < LAIN_LORA_TARGET_COUNT; ++t) {
            if (!(b->target_mask & (1u << t))) continue;
            int in = (t == 5) ? b->hidden_dim : b->dim;
            int od = (t == 1 || t == 2) ? b->kv_dim : (t == 4 || t == 6) ? b->hidden_dim : b->dim;
            for (int i = 0; i < in; ++i) x[i] = input_at(i, l, t);
            memset(out, 0, sizeof(float) * (size_t)od);
            lain_lora_apply(&st, out, x, l, (LainLoraTarget)(1 << t), in, od);
            printf("d %d %d", l, t);
            for (int i = 0; i < od; ++i) printf(" %.9g", (double)out[i]);
            putchar('\n');
        }
    }
    lain_lora_free(&st);
    free(buf);
    return 0;
}
