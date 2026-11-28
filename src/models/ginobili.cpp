#include "models.h"

// Ginobili: a frozen Llama base with a grafted micro-expert bank in
// parallel with each layer's dense FFN. The layer output is
// dense_ffn(z) + routed_expert_sum(z) on the same normed input z,
// matching the PyTorch graft in sukuna-ginobili exactly.

void llama_model_ginobili::load_arch_hparams(llama_model_loader & ml) {
    uint32_t n_vocab = 0;
    ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab, false) || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab, false);

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // full-court mode: every expert plays (set by --ginobili-full-court)
    bool full_court = false;
    ml.get_key(LLM_KV_GINOBILI_FULL_COURT, full_court, false);
    if (full_court && hparams.n_expert > 0) {
        std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), hparams.n_expert);
    }

    switch (hparams.n_layer()) {
        case 32: type = LLM_TYPE_10B; break; // Llama 3.1 8B base + expert banks
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_ginobili::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const int64_t n_ff_exp = hparams.n_ff_exp();
    if (n_expert == 0 || n_ff_exp == 0) {
        throw std::runtime_error("ginobili requires expert_count and expert_feed_forward_length");
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        // dense FFN (the frozen base path)
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);

        // expert bank (the grafted path)
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_ginobili::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// The trainer's expert combination, built from lower-level ops instead of
// the shared build_moe_ffn: the shared helper renormalizes the selected
// weights over the top-k set when asked to, the ginobili graft must sum
// the raw softmax probabilities exactly as trained. Kept local to this
// arch so no stock MoE model changes behavior.
ggml_tensor * llama_model_ginobili::graph::build_experts(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_used   = hparams.n_expert_used(il);

    // router logits and softmax probabilities over the resident experts
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur); // [n_expert, n_tokens]
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
    cb(probs, "ffn_moe_probs", il);

    // select the top-k experts per token
    ggml_tensor * selected = ggml_argsort_top_k(ctx0, probs, n_used); // [n_used, n_tokens]
    cb(selected, "ffn_moe_topk", il);

    // the raw softmax weights of the selected experts
    probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected); // [1, n_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    const float w_scale = hparams.expert_weights_scale;
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    ggml_build_forward_expand(gf, weights);

    ggml_tensor * inp = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    ggml_tensor * up = build_lora_mm_id(layer.ffn_up_exps, inp, selected); // [n_ff_exp, n_used, n_tokens]
    cb(up, "ffn_moe_up", il);

    ggml_tensor * gate = build_lora_mm_id(layer.ffn_gate_exps, inp, selected); // [n_ff_exp, n_used, n_tokens]
    cb(gate, "ffn_moe_gate", il);

    ggml_tensor * act = ggml_swiglu_split(ctx0, gate, up);
    cb(act, "ffn_moe_swiglu", il);

    ggml_tensor * experts = build_lora_mm_id(layer.ffn_down_exps, act, selected); // [n_embd, n_used, n_tokens]
    cb(experts, "ffn_moe_down", il);

    experts = ggml_mul(ctx0, experts, weights);
    cb(experts, "ffn_moe_weighted", il);

    ggml_build_forward_expand(gf, experts);

    // aggregate the selected experts
    ggml_tensor * moe_out = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], 0);
    ggml_build_forward_expand(gf, moe_out);
    for (int64_t i = 1; i < n_used; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);
        ggml_build_forward_expand(gf, slice);
        moe_out = ggml_add(ctx0, moe_out, slice);
    }

    return moe_out;
}

llama_model_ginobili::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // hybrid FFN: the dense base path and the expert bank consume the
        // same normed input and their outputs are summed
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dense = build_ffn(cur,
                model.layers[il].ffn_up,   model.layers[il].ffn_up_b,   model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, model.layers[il].ffn_gate_b, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, model.layers[il].ffn_down_b, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_dense, "ffn_dense_out", il);

        ggml_tensor * ffn_moe = build_experts(cur, il);
        cb(ffn_moe, "ffn_moe_out", il);

        cur = ggml_add(ctx0, ffn_dense, ffn_moe);
        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "ffn_out", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
