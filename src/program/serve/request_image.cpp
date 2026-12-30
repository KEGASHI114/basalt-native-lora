// src/program/serve/request_image.cpp - what every model checks once the prompt's images are placed.
#include "basalt/protocol.hpp"
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::begin_quality_gate(const std::string& base, const std::string& out, const std::string& raw_out, int most_rows) {
    ppl = nullptr;
    if (req_ppl < 0 && req_score < 0 && req_raw_logits < 0) return Flow::proceed;
    const int active_modes = (req_ppl >= 0 ? 1 : 0) + (req_score >= 0 ? 1 : 0) + (req_raw_logits >= 0 ? 1 : 0);
    if (active_modes > 1) {
        std::printf("ERR raw_logits: cannot combine ppl=, score=, and raw_logits= in one request\n");
        return Flow::next;
    }
    std::string pe2;
    PplGate::configure(base, out);
    PplGate::configure_raw(raw_out);
    ppl = &PplGate::get();
    const bool begun = req_raw_logits >= 0 ? ppl->begin_raw_logits(ids.data(), n, req_raw_logits, runtime_.n_vocab, pe2)
                       : req_score >= 0    ? ppl->begin_stream(ids.data(), n, req_score, req_score_top, runtime_.n_vocab, pe2)
                                           : ppl->begin(req_ppl, ids.data(), n, runtime_.n_vocab, pe2);
    if (geni || !begun) {
        std::printf("ERR %s\n", geni ? "ppl: text only" : pe2.c_str());
        ppl = nullptr;
        return Flow::next;
    }
    if (req_score >= 0 || req_raw_logits >= 0) {   // the prompt is the stream up to the first scored row; the rest is forced
        const long long first_pos = req_raw_logits >= 0 ? req_raw_logits : req_score;
        n = (decltype(n)) (first_pos + 1);
        max_new = (decltype(max_new)) (ppl->end() - ppl->first());
    }
    req_temperature = 0.0f;
    req_think_temperature = -1.0f;
    req_think_close = -1;
    req_ppl_t = std::clamp(req_ppl_t, 1, most_rows);
    return Flow::proceed;
}

Flow Request::prepare_prompt() {
    if (const Flow flow = prepare_image(); flow != Flow::proceed) return flow;
    const int64_t ctx = runtime_.admit_slot >= 0 ? runtime_.slot_context(runtime_.admit_slot) : runtime_.o.max_context;
    long long& want = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : max_new;   // a slot's request: its own max_new
    if (from_text && req_clip) {
        const int64_t room = ctx - 8 - n;
        if (room < 1) {
            basalt::protocol::emit_text(basalt::protocol::context_no_room_line((long long) n, (long long) ctx));
            runtime_.admit_slot = -1;
            return Flow::next;
        }
        want = std::min<long long>(want, (long long) room);
    }
    if (ctx < 8 || n > ctx - 8 || want > ctx - 8 - n) {
        basalt::protocol::emit_text(basalt::protocol::context_overflow_line((long long) n, want, (long long) ctx,
                                                                            runtime_.admit_slot));
        runtime_.admit_slot = -1;
        return Flow::next;
    }
    if (from_text) { std::printf("PT %lld %lld\n", (long long) n, want); std::fflush(stdout); }
    bad = false;
    for (int64_t t : ids) bad = bad || t < 0 || t >= runtime_.n_vocab;
    if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); return Flow::next; }
    return admit_room();
}

}  // namespace basalt::program::serve
