/* Differential harness for src/corpus/route.rs: scores prompts with the real
 * lain_lora_score() of Lain-Language-Model/src/lain_lora.c.
 *
 * stdin lines (tab separated):
 *   B <aff_min> <aff_max> <wired_min> <keywords>     register a bank
 *   Q <affinity> <wired_sync> <prompt>               score a prompt against every bank
 * stdout, one line per Q: "<best index or -1> <best score> | <score> <score> ..."
 * The winner is the first bank with the highest score above zero, as
 * lain_lora_route_turn() picks it in AUTO mode.
 *
 * Built and run by tools/gen_corpus_fixtures.py.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lain_lora.h"

int main(void)
{
    static LainLoraBank banks[32];
    int count = 0;
    static char line[8192];
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n < 2) continue;
        char *f[5] = {0};
        int nf = 0;
        char *p = line;
        while (nf < 4) {
            f[nf++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
            if (nf == ((line[0] == 'B') ? 4 : 3)) { f[nf++] = p; break; }
        }
        if (line[0] == 'B' && nf == 5 && count < 32) {
            LainLoraBank *b = &banks[count++];
            memset(b, 0, sizeof(*b));
            b->aff_min = (int16_t)atoi(f[1]);
            b->aff_max = (int16_t)atoi(f[2]);
            b->wired_min = (int16_t)atoi(f[3]);
            strncpy(b->keywords, f[4], sizeof(b->keywords) - 1);
        } else if (line[0] == 'Q' && nf == 4) {
            int aff = atoi(f[1]), wired = atoi(f[2]);
            int best = -1, best_score = 0;
            int scores[32];
            for (int i = 0; i < count; ++i) {
                scores[i] = lain_lora_score(&banks[i], f[3], aff, wired);
                if (scores[i] > best_score) { best_score = scores[i]; best = i; }
            }
            printf("%d %d |", best, best_score);
            for (int i = 0; i < count; ++i) printf(" %d", scores[i]);
            putchar('\n');
        }
    }
    return 0;
}
