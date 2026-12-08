// Re-derives the engine numbers qwen4_budget.py pins. Not built by mcpzim: append this test to
// mlx-serve's src/plugins/qwen4_exp/bill.zig, run
//   zig build test -Dtest-filter="iphone budget probe" --summary all 2>&1 | grep PROBE
// and restore the file. Every term is mlx-serve's own arithmetic on the pack's config.json.

test "iphone budget probe: engine arithmetic for Qwen4-35B-A3B 4-bit" {
    const t = std.testing;
    const fixture = @import("../../sdk/testing/fixture.zig");
    const preflight = @import("../../engines/mlx/runtime/preflight.zig");
    const json =
        \\{
        \\    "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\    "eos_token_id": [248046, 248044],
        \\    "image_token_id": 248056,
        \\    "language_model_only": false,
        \\    "model_type": "qwen4_moe",
        \\    "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        \\    "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
        \\    "text_config": {
        \\        "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 248044, "dtype": "bfloat16", "eos_token_id": 248044,
        \\        "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu",
        \\        "hidden_size": 2048, "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
        \\        "indexer_n_heads": 4, "initializer_range": 0.02,
        \\        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"],
        \\        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        \\        "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32",
        \\        "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
        \\        "mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000},
        \\        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "ngram_size": 3, "ngram_vocab_size_base": 10000000,
        \\        "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
        \\        "output_gate_type": "sigmoid", "output_router_logits": false, "pad_token_id": null, "partial_rotary_factor": 0.25,
        \\        "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
        \\        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
        \\        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "tie_word_embeddings": false,
        \\        "use_cache": true, "vocab_size": 248320
        \\    },
        \\    "tie_word_embeddings": false,
        \\    "transformers_version": "5.8.0.dev0",
        \\    "video_token_id": 248057,
        \\    "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3,
        \\        "initializer_range": 0.02, "intermediate_size": 4304, "model_type": "qwen4_moe_vision", "num_heads": 16, "num_position_embeddings": 2304,
        \\        "out_hidden_size": 2048, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
        \\    "vision_end_token_id": 248054,
        \\    "vision_start_token_id": 248053
        \\}
    ;
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try t.expect(qconfig.parse(&dir, .of(json), .{}, null, true, &p).isOk());
    defer qconfig.freeParsed(&p);
    const cfg = engineConfig(&p);
    var b: abi.Bill = .{};
    bill(&p, &.{ .context = 4096 }, &b);
    const pr = std.debug.print;
    pr("\nPROBE kv_bytes_per_token_bf16={d}\n", .{cfg.kvBytesPerToken()});
    pr("PROBE state_per_token={d} fixed_slot(qsa_ring)={d} ssm_checkpoint={d}\n", .{ b.state_per_token, b.fixed_slot_bytes, b.ssm_checkpoint });
    pr("PROBE long_ctx_gated={} score_head_dim={d} chunk_max={d} vocab={d}\n", .{ cfg.longCtxGated(), cfg.prefillScoreHeadDim(), cfg.prefillChunkMax(), cfg.vocab_size });
    for ([_]u64{ 512, 1024, 2048, 4096, 8192 }) |chunk| {
        pr("PROBE prefill_reserve chunk={d} at_kv=chunk {d} at_kv=4096 {d} at_kv=32768 {d} qsa(4096)={d}\n", .{ chunk, prefillTransientReserve(&cfg, 16, chunk), bills.prefillTransientReserveAtKv(&cfg, 16, chunk, 4096), bills.prefillTransientReserveAtKv(&cfg, 16, chunk, 32768), b.prefill_bytes.?(&p, 4096, @intCast(chunk), 0, 0) });
    }
    const gib: u64 = 1 << 30;
    for ([_]u64{ 5, 6, 7 }) |ceil_gib| {
        for ([_]u64{ 2_900_000_000, 3_400_000_000 }) |active| {
            pr("PROBE chunk ceiling={d}GiB active={d} -> {d} (cap {d})\n", .{ ceil_gib, active, resolvePrefillChunk(&cfg, 16, ceil_gib * gib, active, 0, 0), @import("../../engines/mlx/admission/prefill_chunk.zig").prefillChunkCap(&cfg, ceil_gib * gib, active, 0, 0) });
        }
    }
    pr("PROBE load_requirement(upstream resident 20.2e9)={d} load_requirement(streamed 3.1e9)={d}\n", .{ preflight.loadRequirementBytes(20_200_000_000), preflight.loadRequirementBytes(3_100_000_000) });
}
