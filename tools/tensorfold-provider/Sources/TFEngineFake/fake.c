// A stand-in for libtfqwen4.a with the real header: streams a canned reply in pieces, honours the piece callback's
// stop, and fills the stats the provider reads. max_new == 999 fails with ContextFull.
#include "tfqwen4.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
struct TFQwen4Session { size_t context; int turns; };
static const char *pieces[] = {"Hello", " world", " <tool_call>", "<function=search>", "</tool_call>", " tail"};
TFQwen4Session *tf_qwen4_open(const char *dir, size_t context, TFQwen4Stats *stats) {
    memset(stats, 0, sizeof *stats);
    if (!dir || !*dir) { strcpy(stats->error_name, "NoDir"); return NULL; }
    TFQwen4Session *s = calloc(1, sizeof *s);
    s->context = context;
    stats->load_seconds = 0.5;
    return s;
}
int tf_qwen4_complete(TFQwen4Session *s, const char *prompt, size_t len, size_t max_new, float temperature,
                      TFQwen4Piece piece, void *user, TFQwen4Stats *stats) {
    memset(stats, 0, sizeof *stats);
    (void)prompt; (void)temperature;
    if (max_new == 999) { strcpy(stats->error_name, "ContextFull"); stats->error_code = 1; return 1; }
    stats->reused_tokens = s->turns ? 40 : 0;
    stats->prompt_tokens = (uint32_t)len;
    stats->prefill_seconds = 0.25;
    for (size_t i = 0; i < sizeof pieces / sizeof *pieces && stats->generated < max_new; i++) {
        stats->generated++;
        usleep(20000);
        if (piece && piece(user, pieces[i], strlen(pieces[i])) != 0) break;
    }
    stats->decode_tokens_per_second = 6.0;
    stats->context_tokens = (uint32_t)len + stats->generated;
    s->turns++;
    return 0;
}
void tf_qwen4_close(TFQwen4Session *s) { free(s); }
