// C entry of libtfqwen4.a (zig/qwen4_app_lib.zig). Set TF_QWEN4_ROUTED=1, TF_QWEN4_RESIDENT_Q8=1 and
// TF_QWEN4_EXPERT_CACHE_MB in the environment (setenv) before the first call. Optional: TF_QWEN4_SYSTEM, a system
// message that heads every chat conversation (unset: none).
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    double load_seconds, prefill_seconds, decode_seconds, decode_tokens_per_second;
    uint32_t generated;
    int32_t error_code;
    char error_name[64];
    // chat, complete and prime turns: tokens prefilled this turn, tokens the stream holds after it, prefill rate
    uint32_t prompt_tokens, context_tokens;
    double prefill_tokens_per_second;
    // chat and complete turns: tokens the stream already held when the turn started (not prefilled again)
    uint32_t reused_tokens;
} TFQwen4Stats;
// Greedy decode of `max_new` tokens after `prompt`; returns 0 on success, else stats->error_name names the error.
// Loads the model on every call (the exactness check against the server's greedy reference).
int tf_qwen4_greedy(const char *model_dir, const uint32_t *prompt, size_t prompt_len, uint32_t *out, size_t max_new,
                    size_t context, TFQwen4Stats *stats);

// Chat session: the model and one stream of `context` tokens stay loaded until tf_qwen4_close. Not thread-safe:
// call one session from one thread (or a serial queue) at a time.
typedef struct TFQwen4Session TFQwen4Session;
// A complete UTF-8 piece of the reply (not NUL-terminated); return nonzero to stop the turn.
typedef int (*TFQwen4Piece)(void *user, const char *utf8, size_t len);
// Loads tokenizer.json, chat_template.jinja (or tokenizer-compat/chat_template.jinja) and the weights; NULL on
// failure (stats->error_name says why). stats->load_seconds is set.
TFQwen4Session *tf_qwen4_open(const char *model_dir, size_t context, TFQwen4Stats *stats);
// One turn: renders the conversation with the Qwen4 chat template (thinking off), prefills only the tokens the
// stream has not seen, and streams the reply through `piece` until <|im_end|>/EOS, `max_new` tokens or a nonzero
// return from `piece`. temperature <= 0 is greedy (else top-k 20, top-p 0.95). Returns 0 on success; on failure the
// user message is dropped and the next turn re-prefills the conversation (error "ContextFull": start a new chat).
int tf_qwen4_chat(TFQwen4Session *session, const char *text, size_t text_len, size_t max_new, float temperature,
                  TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Optional, after tf_qwen4_open, tf_qwen4_reset or a turn: prefills what the next turn starts with whatever the user
// says (the system message TF_QWEN4_SYSTEM of a new conversation, the closing ids of the last reply, the opening of
// the user message), so that turn prefills only the user's message. Returns 0 on success, also when there was
// nothing to prefill (stats->prompt_tokens is then 0). Same thread rule as the other session calls.
int tf_qwen4_prime(TFQwen4Session *session, TFQwen4Stats *stats);
// One turn on `prompt`, a conversation the caller rendered with its own chat template, ending in the generation
// prompt. Control tokens in it are parsed (tool results keep their own role). Only what extends the last turn's prompt
// and reply (closed by <|im_end|>) is prefilled; any other prompt starts the stream over. The reply streams as
// tf_qwen4_chat's does. A tf_qwen4_chat conversation is dropped; tf_qwen4_prime does nothing until the next
// tf_qwen4_chat or tf_qwen4_reset. Returns 0 on success; on failure the next turn re-prefills its whole prompt.
int tf_qwen4_complete(TFQwen4Session *session, const char *prompt, size_t prompt_len, size_t max_new,
                      float temperature, TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Forgets the conversation; the model stays loaded. Returns 0 on success.
int tf_qwen4_reset(TFQwen4Session *session);
void tf_qwen4_close(TFQwen4Session *session);
#ifdef __cplusplus
}
#endif
