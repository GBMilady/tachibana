/* Differential harness: replays a command script against the real
 * SeriaLLM-Experiments-LaiN64/src/chat/chat_memory.c and prints one result line per
 * command. tests/agent.rs replays the same script against the Rust port (src/agent.rs).
 *
 *   tools/gen_agent_fixture.sh <path to SeriaLLM-Experiments-LaiN64/src/chat>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_memory.h"

static ChatMemory mem;

/* In-place unescape: \n \t \\ and \xHH. A leading "rot13:" decodes the rest. */
static char *unesc(char *s)
{
    char *r = s, *w = s;
    while (*r) {
        if (r[0] == '\\' && r[1] == 'n') { *w++ = '\n'; r += 2; }
        else if (r[0] == '\\' && r[1] == 't') { *w++ = '\t'; r += 2; }
        else if (r[0] == '\\' && r[1] == '\\') { *w++ = '\\'; r += 2; }
        else if (r[0] == '\\' && r[1] == 'x' && r[2] && r[3]) {
            char hex[3] = {r[2], r[3], 0};
            *w++ = (char)strtol(hex, NULL, 16);
            r += 4;
        } else *w++ = *r++;
    }
    *w = '\0';
    if (strncmp(s, "rot13:", 6) == 0) {
        memmove(s, s + 6, strlen(s + 6) + 1);
        for (char *p = s; *p; ++p) {
            if (*p >= 'a' && *p <= 'z') *p = (char)('a' + (*p - 'a' + 13) % 26);
            else if (*p >= 'A' && *p <= 'Z') *p = (char)('A' + (*p - 'A' + 13) % 26);
        }
    }
    return s;
}

static void put_esc(const char *s)
{
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '\n') fputs("\\n", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c < 0x20 || c > 0x7E) printf("\\x%02x", c);
        else putchar(c);
    }
}

static void dump(void)
{
    printf("state name=");
    put_esc(mem.user_name);
    printf(" nick=");
    put_esc(mem.user_nick);
    printf(" a=%d t=%d p=%d w=%u tier=%s n=%u eps=%d\n", mem.affinity, mem.trust, mem.playfulness,
           (unsigned)mem.wired_sync, chat_memory_rel_tier_name(chat_memory_rel_tier(&mem)),
           (unsigned)mem.entry_count, chat_memory_episode_count(&mem));
    for (int i = 0; i < mem.entry_count; ++i) {
        const ChatMemEntry *e = &mem.entries[i];
        printf("  e%d %s f=%u i=%u v=%d cb=%u rb=%u rc=%u key=", i, chat_memory_kind_name((ChatMemKind)e->kind),
               (unsigned)e->flags, (unsigned)e->importance, (int)e->valence, (unsigned)e->created_boot,
               (unsigned)e->recalled_boot, (unsigned)e->recall_count);
        put_esc(e->key);
        printf(" text=");
        put_esc(e->text);
        putchar('\n');
    }
    for (int r = 0; r < chat_memory_episode_count(&mem); ++r) {
        const ChatEpisode *ep = chat_memory_episode(&mem, r);
        printf("  ep%d turn=%u boot=%u v=%d f=%u ", r, (unsigned)ep->turn_id, (unsigned)ep->boot, (int)ep->valence,
               (unsigned)ep->flags);
        put_esc(ep->summary);
        putchar('\n');
    }
}

static void tagres(const ChatTagResult *r)
{
    printf(" mod=%d mood=%d ep=%d tags=%d", r->modified, r->has_mood ? (int)r->mood_expr : -1, r->has_ep, r->tags_parsed);
}

int main(int argc, char **argv)
{
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    static char line[4096];
    chat_memory_init(&mem, 1);
    while (fgets(line, sizeof(line), f)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (!n || line[0] == '#') continue;
        char *arg = strchr(line, ' ');
        if (arg) *arg++ = '\0'; else arg = line + n;
        const char *cmd = line;
        if (!strcmp(cmd, "INIT")) { chat_memory_init(&mem, (uint16_t)atoi(arg)); puts("ok"); }
        else if (!strcmp(cmd, "CLEAR")) { chat_memory_clear(&mem, (uint16_t)atoi(arg)); puts("ok"); }
        else if (!strcmp(cmd, "BOOT")) { mem.current_boot = (uint16_t)atoi(arg); puts("ok"); }
        else if (!strcmp(cmd, "NAME")) { chat_memory_set_name(&mem, unesc(arg)); printf("name="); put_esc(mem.user_name); putchar('\n'); }
        else if (!strcmp(cmd, "NICK")) { chat_memory_set_nick(&mem, unesc(arg)); printf("nick="); put_esc(mem.user_nick); putchar('\n'); }
        else if (!strcmp(cmd, "REL")) {
            int a, t, p, w;
            sscanf(arg, "%d %d %d %d", &a, &t, &p, &w);
            chat_memory_adjust_rel(&mem, a, t, p, w);
            printf("a=%d t=%d p=%d w=%u tier=%s\n", mem.affinity, mem.trust, mem.playfulness, (unsigned)mem.wired_sync,
                   chat_memory_rel_tier_name(chat_memory_rel_tier(&mem)));
        }
        else if (!strcmp(cmd, "UPSERT")) {
            /* UPSERT kind imp val flags key<TAB>text */
            int kind, imp, val, flags, used = 0;
            sscanf(arg, "%d %d %d %d %n", &kind, &imp, &val, &flags, &used);
            char *key = arg + used;
            char *text = strchr(key, '\t');
            if (text) *text++ = '\0'; else text = key + strlen(key);
            int idx = chat_memory_upsert(&mem, (ChatMemKind)kind, unesc(key), unesc(text), (uint8_t)imp, (int8_t)val, (uint8_t)flags);
            printf("idx=%d n=%u\n", idx, (unsigned)mem.entry_count);
        }
        else if (!strcmp(cmd, "FILL")) {
            /* FILL count imp: count NOTE upserts k<i> = "val <i>" */
            int count, imp;
            sscanf(arg, "%d %d", &count, &imp);
            for (int i = 0; i < count; ++i) {
                char k[16], v[32];
                snprintf(k, sizeof(k), "k%d", i);
                snprintf(v, sizeof(v), "val %d", i);
                chat_memory_upsert(&mem, CHAT_MEM_NOTE, k, v, (uint8_t)imp, 0, 0);
            }
            printf("n=%u\n", (unsigned)mem.entry_count);
        }
        else if (!strcmp(cmd, "FORGET")) { printf("removed=%d\n", chat_memory_forget_key(&mem, unesc(arg))); }
        else if (!strcmp(cmd, "DEL")) { printf("ok=%d\n", chat_memory_delete_index(&mem, atoi(arg))); }
        else if (!strcmp(cmd, "PIN")) { printf("ok=%d\n", chat_memory_toggle_pin(&mem, atoi(arg))); }
        else if (!strcmp(cmd, "USER")) { printf("changes=%d\n", chat_memory_extract_user(&mem, unesc(arg))); }
        else if (!strcmp(cmd, "MODEL")) {
            /* MODEL cap text */
            int cap, used = 0;
            sscanf(arg, "%d %n", &cap, &used);
            static char vis[2048];
            ChatTagResult r;
            size_t len = chat_memory_process_model_output(&mem, unesc(arg + used), vis, (size_t)cap, &r);
            printf("len=%zu vis=", len);
            put_esc(vis);
            tagres(&r);
            putchar('\n');
        }
        else if (!strcmp(cmd, "STREAM")) {
            /* STREAM chunk text: feed in `chunk`-byte pieces, then flush */
            int chunk, used = 0;
            sscanf(arg, "%d %n", &chunk, &used);
            char *text = unesc(arg + used);
            size_t tl = strlen(text);
            static char acc[4096];
            size_t al = 0;
            ChatTagStream ts;
            chat_tag_stream_reset(&ts);
            ChatTagResult agg = {0};
            int last_mood = -1;
            for (size_t i = 0; i < tl; i += (size_t)chunk) {
                char out[256];
                ChatTagResult r;
                size_t take = tl - i < (size_t)chunk ? tl - i : (size_t)chunk;
                size_t got = chat_tag_stream_feed(&ts, &mem, text + i, take, out, sizeof(out), &r);
                memcpy(acc + al, out, got);
                al += got;
                agg.tags_parsed += r.tags_parsed;
                if (r.modified) agg.modified = true;
                if (r.has_ep) agg.has_ep = true;
                if (r.has_mood) { agg.has_mood = true; last_mood = (int)r.mood_expr; }
            }
            char tail[256];
            size_t got = chat_tag_stream_flush(&ts, tail, sizeof(tail));
            memcpy(acc + al, tail, got);
            al += got;
            acc[al] = '\0';
            printf("vis=");
            put_esc(acc);
            printf(" mod=%d mood=%d ep=%d tags=%d\n", agg.modified, last_mood, agg.has_ep, agg.tags_parsed);
        }
        else if (!strcmp(cmd, "EPISODE")) {
            /* EPISODE valence user<TAB>reply */
            int val, used = 0;
            sscanf(arg, "%d %n", &val, &used);
            char *u = arg + used;
            char *l = strchr(u, '\t');
            if (l) *l++ = '\0'; else l = u + strlen(u);
            printf("ok=%d\n", chat_memory_add_episode(&mem, unesc(u), unesc(l), (int8_t)val));
        }
        else if (!strcmp(cmd, "EPSUM")) { printf("ok=%d\n", chat_memory_add_episode_summary(&mem, unesc(arg), 0)); }
        else if (!strcmp(cmd, "CARD")) {
            /* CARD compact episodes max_k cap query */
            int compact, eps, max_k, cap, used = 0;
            sscanf(arg, "%d %d %d %d %n", &compact, &eps, &max_k, &cap, &used);
            static char out[1024];
            size_t len = chat_memory_format_context_ex(&mem, unesc(arg + used), out, (size_t)cap, max_k, compact != 0, eps != 0);
            printf("len=%zu card=", len);
            put_esc(len ? out : "");
            putchar('\n');
        }
        else if (!strcmp(cmd, "RETRIEVE")) {
            /* RETRIEVE max_k touch query */
            int max_k, touch, used = 0, idx[16];
            sscanf(arg, "%d %d %n", &max_k, &touch, &used);
            int got = chat_memory_retrieve(&mem, unesc(arg + used), idx, max_k, touch != 0);
            printf("got=%d", got);
            for (int i = 0; i < got; ++i) printf(" %d", idx[i]);
            putchar('\n');
        }
        else if (!strcmp(cmd, "SLUR")) { printf("slur=%d\n", chat_memory_contains_slur(unesc(arg))); }
        else if (!strcmp(cmd, "DUMP")) { dump(); }
        else { printf("?%s\n", cmd); }
    }
    fclose(f);
    return 0;
}
