window.CODE = {
"input_norm": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_add_rms_norm.py",
"a": 98,
"b": 130,
"code": "def fused_add_rms_norm_cast(\n    x: torch.Tensor,\n    residual: torch.Tensor | None,\n    weight: torch.Tensor,\n    eps: float,\n    zero_centered: bool,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    \"\"\"Return BF16 norm output and FP32 residual, reusing x when residual is None.\"\"\"\n    out = x.new_empty(x.shape, dtype=torch.bfloat16)\n    residual_out = x if residual is None else x.new_empty(x.shape, dtype=torch.float32)\n    if x.numel() == 0:\n        return out, residual_out\n\n    hidden_size = x.shape[-1]\n    total_rows = x.numel() // hidden_size\n    grid = (min(get_vectorcore_num(), total_rows),)\n    block_n = triton.next_power_of_2(hidden_size)\n    _fused_add_rms_norm_cast_kernel[grid](\n        x,\n        residual,\n        out,\n        residual_out if residual is not None else None,\n        weight,\n        eps,\n        total_rows,\n        hidden_size,\n        HAS_RESIDUAL=residual is not None,\n        ZERO_CENTERED=zero_centered,\n        BLOCK_N=block_n,\n    )\n    return out, residual_out"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 970,
"b": 977,
"code": "    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        dtype = hidden_states.dtype\n        hidden_states = hidden_states.float()\n        variance = hidden_states.pow(2).mean(-1, keepdim=True)\n        normed = hidden_states * torch.rsqrt(variance + self.variance_epsilon)\n        return (normed * (self.weight.float() + 1.0)).to(dtype)"
}
],
"post_norm": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_add_rms_norm.py",
"a": 98,
"b": 130,
"code": "def fused_add_rms_norm_cast(\n    x: torch.Tensor,\n    residual: torch.Tensor | None,\n    weight: torch.Tensor,\n    eps: float,\n    zero_centered: bool,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    \"\"\"Return BF16 norm output and FP32 residual, reusing x when residual is None.\"\"\"\n    out = x.new_empty(x.shape, dtype=torch.bfloat16)\n    residual_out = x if residual is None else x.new_empty(x.shape, dtype=torch.float32)\n    if x.numel() == 0:\n        return out, residual_out\n\n    hidden_size = x.shape[-1]\n    total_rows = x.numel() // hidden_size\n    grid = (min(get_vectorcore_num(), total_rows),)\n    block_n = triton.next_power_of_2(hidden_size)\n    _fused_add_rms_norm_cast_kernel[grid](\n        x,\n        residual,\n        out,\n        residual_out if residual is not None else None,\n        weight,\n        eps,\n        total_rows,\n        hidden_size,\n        HAS_RESIDUAL=residual is not None,\n        ZERO_CENTERED=zero_centered,\n        BLOCK_N=block_n,\n    )\n    return out, residual_out"
}
],
"add_attn": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_add_rms_norm.py",
"a": 131,
"b": 168,
"code": "def rounded_add_rms_norm(\n    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float\n) -> tuple[torch.Tensor, torch.Tensor]:\n    \"\"\"Normalize the dtype-rounded sum of strided [T,H] inputs out of place.\n\n    Both outputs use x.dtype. The norm weight is a contiguous [H] vector;\n    inputs remain read-only. The Step5 entry retains its FP32 residual mode.\n    \"\"\"\n    if x.shape != residual.shape or x.ndim != 2:\n        raise ValueError(\"Rounded add/RMSNorm requires matching [T,H] inputs\")\n    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)\n    residual_out = torch.empty_like(out)\n    rows, hidden_size = x.shape\n    if not rows:\n        return out, residual_out\n    _fused_add_rms_norm_cast_kernel[(rows,)](\n        x,\n        residual,\n        out,\n        residual_out,\n        weight,\n        eps,\n        rows,\n        hidden_size,\n        HAS_RESIDUAL=True,\n        ZERO_CENTERED=False,\n        BLOCK_N=triton.next_power_of_2(hidden_size),\n        ROUND_RESIDUAL=True,\n        X_ROW_STRIDE=x.stride(0),\n        X_COL_STRIDE=x.stride(1),\n        RESIDUAL_ROW_STRIDE=residual.stride(0),\n        RESIDUAL_COL_STRIDE=residual.stride(1),\n        ROUNDED_WIDTH=hidden_size,\n        ROUNDED_EPS=eps,\n        enable_fp_fusion=False,\n    )\n    return out, residual_out"
}
],
"qk_rope": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_qknorm_rope.py",
"a": 251,
"b": 280,
"code": "def fused_qknorm_rope(\n    qkv: torch.Tensor,\n    q_weight: torch.Tensor,\n    k_weight: torch.Tensor,\n    cos: torch.Tensor,\n    sin: torch.Tensor,\n    positions: torch.Tensor,\n    *,\n    head_dim: int,\n    num_q_heads: int,\n    num_kv_heads: int,\n    rotary_pairs: int,\n    eps: float = EPS,\n    norm_weight_bias: float = NORM_WEIGHT_BIAS,\n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.ascend_step5_fused_qknorm_rope(\n        qkv,\n        q_weight,\n        k_weight,\n        cos,\n        sin,\n        positions,\n        head_dim=head_dim,\n        num_q_heads=num_q_heads,\n        num_kv_heads=num_kv_heads,\n        rotary_pairs=rotary_pairs,\n        eps=eps,\n        norm_weight_bias=norm_weight_bias,\n    )"
}
],
"rope_apply": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_qknorm_rope.py",
"a": 251,
"b": 280,
"code": "def fused_qknorm_rope(\n    qkv: torch.Tensor,\n    q_weight: torch.Tensor,\n    k_weight: torch.Tensor,\n    cos: torch.Tensor,\n    sin: torch.Tensor,\n    positions: torch.Tensor,\n    *,\n    head_dim: int,\n    num_q_heads: int,\n    num_kv_heads: int,\n    rotary_pairs: int,\n    eps: float = EPS,\n    norm_weight_bias: float = NORM_WEIGHT_BIAS,\n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.ascend_step5_fused_qknorm_rope(\n        qkv,\n        q_weight,\n        k_weight,\n        cos,\n        sin,\n        positions,\n        head_dim=head_dim,\n        num_q_heads=num_q_heads,\n        num_kv_heads=num_kv_heads,\n        rotary_pairs=rotary_pairs,\n        eps=eps,\n        norm_weight_bias=norm_weight_bias,\n    )"
}
],
"q_norm": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_qknorm_rope.py",
"a": 251,
"b": 280,
"code": "def fused_qknorm_rope(\n    qkv: torch.Tensor,\n    q_weight: torch.Tensor,\n    k_weight: torch.Tensor,\n    cos: torch.Tensor,\n    sin: torch.Tensor,\n    positions: torch.Tensor,\n    *,\n    head_dim: int,\n    num_q_heads: int,\n    num_kv_heads: int,\n    rotary_pairs: int,\n    eps: float = EPS,\n    norm_weight_bias: float = NORM_WEIGHT_BIAS,\n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.ascend_step5_fused_qknorm_rope(\n        qkv,\n        q_weight,\n        k_weight,\n        cos,\n        sin,\n        positions,\n        head_dim=head_dim,\n        num_q_heads=num_q_heads,\n        num_kv_heads=num_kv_heads,\n        rotary_pairs=rotary_pairs,\n        eps=eps,\n        norm_weight_bias=norm_weight_bias,\n    )"
}
],
"k_norm": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/fused_qknorm_rope.py",
"a": 251,
"b": 280,
"code": "def fused_qknorm_rope(\n    qkv: torch.Tensor,\n    q_weight: torch.Tensor,\n    k_weight: torch.Tensor,\n    cos: torch.Tensor,\n    sin: torch.Tensor,\n    positions: torch.Tensor,\n    *,\n    head_dim: int,\n    num_q_heads: int,\n    num_kv_heads: int,\n    rotary_pairs: int,\n    eps: float = EPS,\n    norm_weight_bias: float = NORM_WEIGHT_BIAS,\n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.ascend_step5_fused_qknorm_rope(\n        qkv,\n        q_weight,\n        k_weight,\n        cos,\n        sin,\n        positions,\n        head_dim=head_dim,\n        num_q_heads=num_q_heads,\n        num_kv_heads=num_kv_heads,\n        rotary_pairs=rotary_pairs,\n        eps=eps,\n        norm_weight_bias=norm_weight_bias,\n    )"
}
],
"idx_norm": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py",
"a": 468,
"b": 509,
"code": "def fused_indexer_qkz_norm_rope(\n    index_q: torch.Tensor,\n    index_k: torch.Tensor,\n    index_z: torch.Tensor,\n    q_norm_weight: torch.Tensor,\n    k_norm_weight: torch.Tensor,\n    cos_sin_cache: torch.Tensor,\n    positions: torch.Tensor,\n    k_norm_bias: torch.Tensor,\n    *,\n    head_dim: int,\n    num_q_heads: int,\n    num_k_heads: int,\n    rotary_dim: int,\n    eps: float = 1e-6,\n    q_norm_weight_bias: float = 1.0,\n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n    \"\"\"Fused Step5 sparse-indexer Q/K norm + RoPE with Z passthrough.\n\n    ``index_q`` is ``[tokens, num_q_heads * head_dim]`` (RMSNorm, zero-\n    centered weights add ``q_norm_weight_bias``), ``index_k`` /\n    ``index_z`` are ``[tokens, num_k_heads * head_dim]`` (K: LayerNorm with\n    ``k_norm_bias``; Z: passthrough). Inputs may be strided views (the\n    ``split_indexer`` slices of the packed qkv+indexer GEMM output) -- the\n    kernel reads them in place through their row strides. RoPE angles come\n    from a single caller-provided ``[cos | sin]`` cache\n    (``cos_sin_cache``), rows indexed by ``positions``; ``rotary_dim`` is\n    the rotated dim count and is converted to NeoX pairs internally.\n    Returns ``(index_q e4m3, index_k bf16, index_z bf16)``: the fp8\n    quantization of index_q rides along with the norm+rope store (its only\n    consumer, the fused indexer scoring, wants fp8).\n    \"\"\"\n    # ``rotary_dim`` follows the module convention: the number of rotated\n    # dims at the head of each indexer head (sparse_indexer_rope_dim, e.g.\n    # 32). The kernel works in NeoX pairs: real = dims[:rotary_pairs],\n    # imag = dims[rotary_pairs:2*rotary_pairs], and indexes the cos/sin cache\n    # rows (width = rotary_pairs) by pair id. Passing the dim count through\n    # unchanged made the kernel treat 32 dims as 32 pairs -- imag landed on\n    # dims 32-63 and cache reads ran past the 16-wide row into the next\n    # position's angles. Convert dims -> pairs here.\n    if rotary_dim % 2 != 0:\n        raise ValueError(f\"rotary_dim must be even, got {rotary_dim}\")"
}
],
"summary": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/summary_update.py",
"a": 266,
"b": 290,
"code": "def update_decode(key, z, slots, positions, ring_base, mean, ring, capacity):\n    # num_warps=4 with fp fusion disabled is the launch configuration the\n    # bit-exactness against the torch reference was verified with.\n    if slots.numel():\n        _update_decode[(slots.numel(),)](\n            key,\n            z,\n            slots,\n            positions,\n            ring_base,\n            mean,\n            ring,\n            key.stride(0),\n            z.stride(0),\n            capacity,\n            *summary_layout(mean),\n            PROXY_DIM,\n            REGION_SIZE,\n            RING_ROW_ELEMENTS,\n            DENOMINATOR_FLOOR,\n            num_warps=4,\n            enable_fp_fusion=False,\n        )"
},
{
"src": "reference",
"path": "inference/kernel.py",
"a": 2046,
"b": 2079,
"code": "def update_summaries_decode(\n    cache: DSALayerCache, index_k: torch.Tensor, index_z: torch.Tensor\n) -> None:\n    \"\"\"Append one token per request and summarise any region that just filled.\n\n    ``cache.lengths`` must already have been advanced past the new token, so the pending\n    slot is derived from it rather than tracked separately -- one counter that can be wrong\n    instead of two that can disagree.\n    \"\"\"\n    geometry = cache.geometry\n    region_size = geometry.region_size\n    lengths = cache.lengths.tolist()\n\n    for request in range(cache.batch):\n        length = int(lengths[request])\n        slot = (length - 1) % region_size\n        cache.pending_key[request, slot] = index_k[request].to(cache.pending_key.dtype)\n        cache.pending_z[request, slot] = index_z[request].to(cache.pending_z.dtype)\n        if slot != region_size - 1:\n            continue\n\n        region = (length - 1) // region_size\n        starts = torch.zeros((1,), device=index_k.device, dtype=torch.int32)\n        counts = torch.full((1,), region_size, device=index_k.device, dtype=torch.int32)\n        _, summary_fp8 = csa_compress_regions(\n            cache.pending_key[request].contiguous(),\n            cache.pending_z[request].contiguous(),\n            starts,\n            counts,\n            region_size=region_size,\n        )\n        cache.summary[request * cache.max_regions + region] = summary_fp8[0]"
}
],
"score": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/ops/indexer_region_score.py",
"a": 26,
"b": 67,
"code": "def indexer_score_topk(\n    index_q: torch.Tensor,\n    weights: torch.Tensor,\n    mean_cache: torch.Tensor,\n    block_table: torch.Tensor,\n    cu_seq_lens: torch.Tensor,\n    actual_kv_lengths: torch.Tensor,\n    *,\n    max_region_len: int,\n    topk: int,\n    region_size: int = 8,\n    # Weights arrive pre-scaled by H**-0.5 (model.py scales them before the\n    # attention call), so no extra scaling is applied here.\n    head_scale: float = 1.0,\n) -> torch.Tensor:\n    \"\"\"Fused score + topk + sort via aclnnIndexerRegionScore.\n\n    Args:\n        index_q:  [T, G, H, D] — float8_e4m3fn from the fused indexer\n            norm+rope kernel (quantized at the store); bf16 inputs from the\n            non-fused fallback path are quantized here.\n        weights:  [T, G, H] fp32 — signed per-head weights.\n        mean_cache: [P, S, 1, D] float8_e4m3fn — paged summary cache.\n        block_table: [N, C] int32 — logical-to-physical page map.\n        cu_seq_lens: [N+1] int32 — cumulative packed query lengths.\n        actual_kv_lengths: [N] int32 — effective KV sequence length of\n            each request including the current queries (``seq_len``;\n            mask_mode=3 causal input). The operator restores the first\n            query position as ``actual_kv_lengths[n] - q_len`` (``q_len``\n            from ``cu_seq_lens``) and selects only from regions strictly\n            below ``floor((ctx + j) / region_size)``, i.e. the current\n            region never competes for a slot.\n        max_region_len: number of logical regions to score.\n        topk: history candidate count.\n        region_size: tokens per region (8).\n\n    Returns:\n        (ids [G*T, topk] int32) — ``ids`` rows hold logical region ids in\n        ascending order with ``-1`` tail padding, the exact contract of\n        ``region_topk_ids`` / ``topk_select_new`` outputs. With ``top_k > 0``\n        only the causally visible score columns are defined (the operator\n        skips fetching/scoring/writing masked macros); masked and tail"
},
{
"src": "reference",
"path": "inference/kernel.py",
"a": 518,
"b": 559,
"code": "def indexer_logits(\n    index_q: torch.Tensor,\n    weights: torch.Tensor,\n    index_k: torch.Tensor,\n    *,\n    block_q: int = 64,\n    block_k: int = 128,\n) -> torch.Tensor:\n    \"\"\"Weighted-ReLU indexer scores over proxy keys.\n\n    Args:\n        index_q: ``[seq_q, groups, heads_per_group, proxy_dim]``.\n        weights: ``[seq_q, groups, heads_per_group]``, already carrying the\n            ``heads_per_group ** -0.5`` prescale.\n        index_k: ``[seq_k, 1, proxy_dim]`` -- one shared key head (the indexer is MQA\n            even though the main attention is GQA).\n\n    Returns:\n        ``[groups * seq_q, seq_k]`` float32, group-major then query. That row order is\n        what the region selector consumes, so it is a contract rather than a convenience.\n    \"\"\"\n    if index_k.shape[1] != 1:\n        raise ValueError(f\"indexer keys are MQA; expected one head, got {index_k.shape[1]}\")\n    seq_q, groups, heads_per_group, proxy_dim = index_q.shape\n    seq_k = index_k.shape[0]\n    if index_k.shape[2] != proxy_dim:\n        raise ValueError(f\"proxy_dim mismatch: q={proxy_dim} k={index_k.shape[2]}\")\n\n    quantized_q = round_activations_e4m3(index_q)\n    quantized_k = round_activations_e4m3(index_k)\n    out = torch.empty((groups * seq_q, seq_k), device=index_q.device, dtype=torch.float32)\n\n    _indexer_logits_kernel[\n        (triton.cdiv(seq_q, block_q), triton.cdiv(seq_k, block_k), groups)\n    ](\n        quantized_q,\n        quantized_k,\n        weights,\n        out,\n        seq_q,\n        seq_k,\n        quantized_q.stride(0),"
}
],
"topk": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/ops/indexer_region_score.py",
"a": 26,
"b": 67,
"code": "def indexer_score_topk(\n    index_q: torch.Tensor,\n    weights: torch.Tensor,\n    mean_cache: torch.Tensor,\n    block_table: torch.Tensor,\n    cu_seq_lens: torch.Tensor,\n    actual_kv_lengths: torch.Tensor,\n    *,\n    max_region_len: int,\n    topk: int,\n    region_size: int = 8,\n    # Weights arrive pre-scaled by H**-0.5 (model.py scales them before the\n    # attention call), so no extra scaling is applied here.\n    head_scale: float = 1.0,\n) -> torch.Tensor:\n    \"\"\"Fused score + topk + sort via aclnnIndexerRegionScore.\n\n    Args:\n        index_q:  [T, G, H, D] — float8_e4m3fn from the fused indexer\n            norm+rope kernel (quantized at the store); bf16 inputs from the\n            non-fused fallback path are quantized here.\n        weights:  [T, G, H] fp32 — signed per-head weights.\n        mean_cache: [P, S, 1, D] float8_e4m3fn — paged summary cache.\n        block_table: [N, C] int32 — logical-to-physical page map.\n        cu_seq_lens: [N+1] int32 — cumulative packed query lengths.\n        actual_kv_lengths: [N] int32 — effective KV sequence length of\n            each request including the current queries (``seq_len``;\n            mask_mode=3 causal input). The operator restores the first\n            query position as ``actual_kv_lengths[n] - q_len`` (``q_len``\n            from ``cu_seq_lens``) and selects only from regions strictly\n            below ``floor((ctx + j) / region_size)``, i.e. the current\n            region never competes for a slot.\n        max_region_len: number of logical regions to score.\n        topk: history candidate count.\n        region_size: tokens per region (8).\n\n    Returns:\n        (ids [G*T, topk] int32) — ``ids`` rows hold logical region ids in\n        ascending order with ``-1`` tail padding, the exact contract of\n        ``region_topk_ids`` / ``topk_select_new`` outputs. With ``top_k > 0``\n        only the causally visible score columns are defined (the operator\n        skips fetching/scoring/writing masked macros); masked and tail"
},
{
"src": "reference",
"path": "inference/kernel.py",
"a": 814,
"b": 851,
"code": "def region_topk_ids(\n    logits: torch.Tensor,\n    lengths: torch.Tensor,\n    *,\n    topk: int,\n    block_r: int = 1024,\n) -> torch.Tensor:\n    \"\"\"Top-k region selection, returning logical region ids in ascending order.\n\n    Args:\n        logits: ``[rows, seq_regions]`` float32 indexer scores, which may be signed.\n        lengths: ``[rows]`` int32, candidate region count per row. For DSA this is the\n            **history** length, ``q_position // region_size``, which excludes the region\n            containing the query itself -- that one is appended by the metadata builder\n            rather than made to compete.\n\n    Returns:\n        ``[rows, topk]`` int32 logical region ids, ``-1`` padding the tail.\n    \"\"\"\n    if logits.dtype != torch.float32:\n        raise ValueError(f\"selector expects float32 scores, got {logits.dtype}\")\n\n    rows, seq_regions = logits.shape\n    out = torch.empty((rows, int(topk)), device=logits.device, dtype=torch.int32)\n    _region_topk_ids_kernel[(rows,)](\n        logits,\n        lengths,\n        out,\n        seq_regions,\n        logits.stride(0),\n        out.stride(0),\n        topk=int(topk),\n        BLOCK_R=min(block_r, triton.next_power_of_2(seq_regions)),\n        BLOCK_TOPK=triton.next_power_of_2(int(topk)),\n    )\n    return out"
}
],
"sparse_attn": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/ops/generic_block_sparse_attention.py",
"a": 143,
"b": 184,
"code": "def gbsa_sparse_attention(\n    query: torch.Tensor,\n    key_cache: torch.Tensor,\n    value_cache: torch.Tensor,\n    ids: torch.Tensor,\n    positions: torch.Tensor,\n    block_table: torch.Tensor,\n    cu_seqlens_q: torch.Tensor,\n    seqused_kv: torch.Tensor,\n    metadata: torch.Tensor,\n    *,\n    num_kv_groups: int,\n    region_size: int,\n    softmax_scale: float,\n) -> torch.Tensor:\n    \"\"\"Sparse attention over per-(group, token) selected logical regions.\n\n    Args:\n        query: ``[total_q, num_heads, head_dim]`` (``TND``).\n        key_cache, value_cache: ``[num_blocks, page_size, G, head_dim]`` paged\n            cache views (``PA_BBND``), passed through to the operator.\n        ids: ``[G * total_q, topk]`` int32 logical region ids, ascending,\n            ``-1`` tail padding, current region not included.\n        positions: ``[total_q]`` absolute position of each query token; the\n            current region is derived per token and appended internally.\n        block_table: ``[num_reqs, max_pages]`` int32 logical-to-physical map.\n        cu_seqlens_q: ``[num_reqs + 1]`` cumulative query lengths (1 per\n            request for decode, ``K+1`` per request for the multi-token MTP\n            verify path).\n        seqused_kv: ``[num_reqs]`` used KV length per request (right-aligned\n            causal anchor; must be ``>=`` the request's query length).\n        metadata: per-step AICPU scheduling tensor from\n            ``gbsa_sparse_attention_metadata`` (built once in the attention\n            metadata builder and shared across layers; the counts it was\n            scheduled from are the ``gbsa_expected_counts`` of ``positions``).\n        num_kv_groups: G, the number of KV head groups.\n        region_size: tokens per region (sparse block height).\n        softmax_scale: attention softmax scale.\n\n    Returns:\n        ``out`` shaped ``[total_q, num_heads, head_dim]``, same dtype as\n        ``query``."
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1686,
"b": 1727,
"code": "    def _sparse_attention(\n        self,\n        query: torch.Tensor,\n        key: torch.Tensor,\n        value: torch.Tensor,\n        layer_cache: DSALayerCache,\n        hidden_states: torch.Tensor,\n        positions: torch.Tensor,\n        seq_lens: torch.Tensor,\n        past_lens: torch.Tensor,\n        *,\n        is_decode: bool,\n    ) -> torch.Tensor:\n        index_q, index_k, index_z, weights = self.indexer.project(hidden_states, positions)\n\n        offset = 0\n        for request in range(layer_cache.batch):\n            length = int(seq_lens[request])\n            layer_cache.write_kv(\n                request, int(past_lens[request]), key[offset : offset + length], value[offset : offset + length]\n            )\n            offset += length\n\n        if is_decode:\n            update_summaries_decode(layer_cache, index_k, index_z)\n            packed, counts = decode_metadata(self.indexer, layer_cache, index_q, weights)\n            out, _ = sparse_attention_decode(\n                query,\n                layer_cache.key,\n                layer_cache.value,\n                packed,\n                counts,\n                layer_cache.lengths,\n                num_kv_groups=self.num_kv_groups,\n                region_size=layer_cache.geometry.region_size,\n                softmax_scale=self.scaling,\n            )\n            return out\n\n        update_summaries_prefill(layer_cache, index_k, index_z, seq_lens)\n        packed, counts = prefill_metadata(\n            self.indexer, layer_cache, index_q, weights, seq_lens, past_lens"
}
],
"gate_o": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/gated_scale.py",
"a": 129,
"b": 145,
"code": "def gated_scale(\n    attn_output: torch.Tensor,\n    gate_base: torch.Tensor,\n    gate_col_offset: int,\n    num_heads: int,\n) -> torch.Tensor:\n    \"\"\"Apply the head-wise sigmoid gate: ``out[t] = attn[t] * sigmoid(gate[t])``.\n\n    ``attn_output`` is ``(tokens, num_heads * head_dim)``. The gate is\n    addressed through ``gate_base`` -- an offset-0 tensor sharing the gate's\n    storage -- as ``gate_base[t, gate_col_offset:gate_col_offset+num_heads]``.\n    The row stride is the base's own ``stride(0)``, so a front row-slice of a\n    wider packed GEMM row (the DSA ``qkv`` view) also qualifies and the kernel\n    reads the gate tail in place.\n    \"\"\"\n    return torch.ops.vllm.ascend_step5_gated_scale(attn_output, gate_base, gate_col_offset, num_heads)"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1627,
"b": 1638,
"code": "    def _gate_and_project(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"Apply the per-head sigmoid gate, then ``o_proj``.\n\n        The gate is applied *before* the output projection and per head, so it can suppress\n        an entire head's contribution. Applying it after ``o_proj`` would need a different\n        weight shape and is not the same function.\n        \"\"\"\n        if self.use_head_wise_attn_gate:\n            gate = self.g_proj(hidden_states).sigmoid().unsqueeze(-1)\n            attn_output = attn_output * gate.to(attn_output.dtype)\n        return self.o_proj(attn_output.reshape(attn_output.shape[0], -1))"
}
],
"gate_apply": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/gated_scale.py",
"a": 129,
"b": 145,
"code": "def gated_scale(\n    attn_output: torch.Tensor,\n    gate_base: torch.Tensor,\n    gate_col_offset: int,\n    num_heads: int,\n) -> torch.Tensor:\n    \"\"\"Apply the head-wise sigmoid gate: ``out[t] = attn[t] * sigmoid(gate[t])``.\n\n    ``attn_output`` is ``(tokens, num_heads * head_dim)``. The gate is\n    addressed through ``gate_base`` -- an offset-0 tensor sharing the gate's\n    storage -- as ``gate_base[t, gate_col_offset:gate_col_offset+num_heads]``.\n    The row stride is the base's own ``stride(0)``, so a front row-slice of a\n    wider packed GEMM row (the DSA ``qkv`` view) also qualifies and the kernel\n    reads the gate tail in place.\n    \"\"\"\n    return torch.ops.vllm.ascend_step5_gated_scale(attn_output, gate_base, gate_col_offset, num_heads)"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1627,
"b": 1638,
"code": "    def _gate_and_project(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"Apply the per-head sigmoid gate, then ``o_proj``.\n\n        The gate is applied *before* the output projection and per head, so it can suppress\n        an entire head's contribution. Applying it after ``o_proj`` would need a different\n        weight shape and is not the same function.\n        \"\"\"\n        if self.use_head_wise_attn_gate:\n            gate = self.g_proj(hidden_states).sigmoid().unsqueeze(-1)\n            attn_output = attn_output * gate.to(attn_output.dtype)\n        return self.o_proj(attn_output.reshape(attn_output.shape[0], -1))"
}
],
"gate_proj": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/ops/triton/step5/gated_scale.py",
"a": 129,
"b": 145,
"code": "def gated_scale(\n    attn_output: torch.Tensor,\n    gate_base: torch.Tensor,\n    gate_col_offset: int,\n    num_heads: int,\n) -> torch.Tensor:\n    \"\"\"Apply the head-wise sigmoid gate: ``out[t] = attn[t] * sigmoid(gate[t])``.\n\n    ``attn_output`` is ``(tokens, num_heads * head_dim)``. The gate is\n    addressed through ``gate_base`` -- an offset-0 tensor sharing the gate's\n    storage -- as ``gate_base[t, gate_col_offset:gate_col_offset+num_heads]``.\n    The row stride is the base's own ``stride(0)``, so a front row-slice of a\n    wider packed GEMM row (the DSA ``qkv`` view) also qualifies and the kernel\n    reads the gate tail in place.\n    \"\"\"\n    return torch.ops.vllm.ascend_step5_gated_scale(attn_output, gate_base, gate_col_offset, num_heads)"
}
],
"qkv": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 548,
"b": 590,
"code": "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n    ) -> torch.Tensor:\n        qkv, qkzg = self.qkv_indexer_proj(hidden_states)\n\n        if self.use_fused_qknorm_rope:\n            q, k, v = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions,\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_heads,\n                rotary_pairs=self._fused_rotary_pairs,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0 if self.zero_centered else 0.0,\n            )\n        else:\n            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n            q_by_head = q.view(*q.shape[:-1], self.num_heads, self.head_dim)\n            q = self.q_norm(q_by_head.contiguous()).view(q.shape)\n            k_by_head = k.view(*k.shape[:-1], self.num_kv_heads, self.head_dim)\n            k = self.k_norm(k_by_head.contiguous()).view(k.shape)\n            if self.use_rope:\n                q, k = self.rotary_emb(positions, q, k)\n\n        index_q_raw, index_k_raw, index_z_raw, gate = self.qkv_indexer_proj.split_indexer(qkzg)\n        query = q.view(-1, self.num_heads, self.head_dim)\n        output = q.new_empty((q.shape[0], self.num_heads, self.head_dim))\n        torch.ops.vllm.step5_sparse_attention_forward(\n            hidden_states,\n            positions,\n            query,\n            k,\n            v,\n            index_q_raw,\n            index_k_raw,\n            index_z_raw,"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1591,
"b": 1626,
"code": "    def _project(\n        self, hidden_states: torch.Tensor, positions: torch.Tensor\n    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n        qkv = self._project_packed_qkv(hidden_states)\n        if qkv.is_cuda and self.head_dim == 192:\n            # Keep the projection packed all the way into the Triton kernel.  Besides\n            # avoiding three launches and an intermediate concat, this reproduces the\n            # deployed norm -> BF16 materialisation -> RoPE rounding boundary.\n            query, key, value = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions.contiguous(),\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_groups,\n                rotary_pairs=self.rotary_span // 2,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0,\n            )\n            tokens = qkv.shape[0]\n            return (\n                query.view(tokens, self.num_heads, self.head_dim),\n                key.view(tokens, self.num_kv_groups, self.head_dim),\n                value.view(tokens, self.num_kv_groups, self.head_dim),\n            )\n\n        # CPU and non-Step5 geometries retain a transparent reference fallback for\n        # configuration tooling and the small assembled-model tests.\n        query, key, value = self._split_packed_qkv(qkv)\n        query = self._apply_rope(self.q_norm(query), positions)\n        key = self._apply_rope(self.k_norm(key), positions)\n        return query, key, value"
}
],
"q_proj": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 548,
"b": 590,
"code": "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n    ) -> torch.Tensor:\n        qkv, qkzg = self.qkv_indexer_proj(hidden_states)\n\n        if self.use_fused_qknorm_rope:\n            q, k, v = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions,\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_heads,\n                rotary_pairs=self._fused_rotary_pairs,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0 if self.zero_centered else 0.0,\n            )\n        else:\n            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n            q_by_head = q.view(*q.shape[:-1], self.num_heads, self.head_dim)\n            q = self.q_norm(q_by_head.contiguous()).view(q.shape)\n            k_by_head = k.view(*k.shape[:-1], self.num_kv_heads, self.head_dim)\n            k = self.k_norm(k_by_head.contiguous()).view(k.shape)\n            if self.use_rope:\n                q, k = self.rotary_emb(positions, q, k)\n\n        index_q_raw, index_k_raw, index_z_raw, gate = self.qkv_indexer_proj.split_indexer(qkzg)\n        query = q.view(-1, self.num_heads, self.head_dim)\n        output = q.new_empty((q.shape[0], self.num_heads, self.head_dim))\n        torch.ops.vllm.step5_sparse_attention_forward(\n            hidden_states,\n            positions,\n            query,\n            k,\n            v,\n            index_q_raw,\n            index_k_raw,\n            index_z_raw,"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1591,
"b": 1626,
"code": "    def _project(\n        self, hidden_states: torch.Tensor, positions: torch.Tensor\n    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n        qkv = self._project_packed_qkv(hidden_states)\n        if qkv.is_cuda and self.head_dim == 192:\n            # Keep the projection packed all the way into the Triton kernel.  Besides\n            # avoiding three launches and an intermediate concat, this reproduces the\n            # deployed norm -> BF16 materialisation -> RoPE rounding boundary.\n            query, key, value = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions.contiguous(),\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_groups,\n                rotary_pairs=self.rotary_span // 2,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0,\n            )\n            tokens = qkv.shape[0]\n            return (\n                query.view(tokens, self.num_heads, self.head_dim),\n                key.view(tokens, self.num_kv_groups, self.head_dim),\n                value.view(tokens, self.num_kv_groups, self.head_dim),\n            )\n\n        # CPU and non-Step5 geometries retain a transparent reference fallback for\n        # configuration tooling and the small assembled-model tests.\n        query, key, value = self._split_packed_qkv(qkv)\n        query = self._apply_rope(self.q_norm(query), positions)\n        key = self._apply_rope(self.k_norm(key), positions)\n        return query, key, value"
}
],
"k_proj": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 548,
"b": 590,
"code": "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n    ) -> torch.Tensor:\n        qkv, qkzg = self.qkv_indexer_proj(hidden_states)\n\n        if self.use_fused_qknorm_rope:\n            q, k, v = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions,\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_heads,\n                rotary_pairs=self._fused_rotary_pairs,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0 if self.zero_centered else 0.0,\n            )\n        else:\n            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n            q_by_head = q.view(*q.shape[:-1], self.num_heads, self.head_dim)\n            q = self.q_norm(q_by_head.contiguous()).view(q.shape)\n            k_by_head = k.view(*k.shape[:-1], self.num_kv_heads, self.head_dim)\n            k = self.k_norm(k_by_head.contiguous()).view(k.shape)\n            if self.use_rope:\n                q, k = self.rotary_emb(positions, q, k)\n\n        index_q_raw, index_k_raw, index_z_raw, gate = self.qkv_indexer_proj.split_indexer(qkzg)\n        query = q.view(-1, self.num_heads, self.head_dim)\n        output = q.new_empty((q.shape[0], self.num_heads, self.head_dim))\n        torch.ops.vllm.step5_sparse_attention_forward(\n            hidden_states,\n            positions,\n            query,\n            k,\n            v,\n            index_q_raw,\n            index_k_raw,\n            index_z_raw,"
}
],
"v_proj": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 548,
"b": 590,
"code": "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n    ) -> torch.Tensor:\n        qkv, qkzg = self.qkv_indexer_proj(hidden_states)\n\n        if self.use_fused_qknorm_rope:\n            q, k, v = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions,\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_heads,\n                rotary_pairs=self._fused_rotary_pairs,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0 if self.zero_centered else 0.0,\n            )\n        else:\n            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n            q_by_head = q.view(*q.shape[:-1], self.num_heads, self.head_dim)\n            q = self.q_norm(q_by_head.contiguous()).view(q.shape)\n            k_by_head = k.view(*k.shape[:-1], self.num_kv_heads, self.head_dim)\n            k = self.k_norm(k_by_head.contiguous()).view(k.shape)\n            if self.use_rope:\n                q, k = self.rotary_emb(positions, q, k)\n\n        index_q_raw, index_k_raw, index_z_raw, gate = self.qkv_indexer_proj.split_indexer(qkzg)\n        query = q.view(-1, self.num_heads, self.head_dim)\n        output = q.new_empty((q.shape[0], self.num_heads, self.head_dim))\n        torch.ops.vllm.step5_sparse_attention_forward(\n            hidden_states,\n            positions,\n            query,\n            k,\n            v,\n            index_q_raw,\n            index_k_raw,\n            index_z_raw,"
}
],
"sliding_attn": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 799,
"b": 840,
"code": "    def forward(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n    ) -> torch.Tensor:\n        qkvg = None\n        if self.fuse_qkv_gate:\n            qkvg, _ = self.qkvg_proj(hidden_states)\n            qkv = qkvg[..., : self.q_size + 2 * self.kv_size]\n        else:\n            qkv, _ = self.qkv_proj(hidden_states)\n        if self.use_fused_qknorm_rope:\n            q, k, v = fused_qknorm_rope(\n                qkv,\n                self.q_norm.weight,\n                self.k_norm.weight,\n                self.rope_cos,\n                self.rope_sin,\n                positions,\n                head_dim=self.head_dim,\n                num_q_heads=self.num_heads,\n                num_kv_heads=self.num_kv_heads,\n                rotary_pairs=self._fused_rotary_pairs,\n                eps=self.q_norm.variance_epsilon,\n                norm_weight_bias=1.0 if self.zero_centered else 0.0,\n            )\n        else:\n            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n            q_by_head = q.view(*q.shape[:-1], self.num_heads, self.head_dim)\n            q = self.q_norm(q_by_head.contiguous()).view(q.shape)\n            k_by_head = k.view(*k.shape[:-1], self.num_kv_heads, self.head_dim)\n            k = self.k_norm(k_by_head.contiguous()).view(k.shape)\n            if self.use_rope:\n                q, k = self.rotary_emb(positions, q, k)\n\n        attn_output = self.attn(q, k, v)\n        if qkvg is not None:\n            # Packed layout: the gate is the tail of the qkvg row and anchors\n            # at the packed GEMM output (offset-0), so no mid-storage view\n            # crosses the op boundary (the dispatch layer would materialize\n            # it first: TensorMove).\n            gate_base = qkvg"
},
{
"src": "reference",
"path": "inference/model.py",
"a": 1741,
"b": 1782,
"code": "    def _sliding_attention(\n        self,\n        query: torch.Tensor,\n        key: torch.Tensor,\n        value: torch.Tensor,\n        layer_cache: DenseLayerCache,\n        seq_lens: torch.Tensor,\n        past_lens: torch.Tensor,\n        *,\n        is_decode: bool,\n    ) -> torch.Tensor:\n        window = layer_cache.window\n        if is_decode:\n            lengths = past_lens + 1\n            batch = layer_cache.key.shape[0]\n            for request in range(batch):\n                layer_cache.write(\n                    request,\n                    int(past_lens[request]),\n                    key[request : request + 1],\n                    value[request : request + 1],\n                )\n            out = torch.nn.functional.scaled_dot_product_attention(\n                query.unsqueeze(2),\n                layer_cache.key.transpose(1, 2),\n                layer_cache.value.transpose(1, 2),\n                attn_mask=layer_cache.valid_mask(lengths).view(\n                    batch, 1, 1, -1\n                ),\n                scale=self.scaling,\n                enable_gqa=True,\n            )\n            return out.reshape(batch, self.num_heads, self.head_dim)\n\n        out = torch.empty_like(query)\n        offset = 0\n        for request in range(layer_cache.key.shape[0]):\n            length = int(seq_lens[request])\n            past = int(past_lens[request])\n            if past:\n                raise NotImplementedError(\n                    \"dense prefill on top of an existing cache is not implemented; chunked \""
}
],
"router": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 899,
"b": 935,
"code": "        quant_config = vllm_config.quant_config\n        parallel_config = vllm_config.parallel_config\n\n        self.hidden_size = config.hidden_size\n        self.enable_eplb = parallel_config.enable_eplb\n        self.n_routed_experts = config.moe_num_experts\n        self.n_logical_experts = self.n_routed_experts\n        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts\n        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts\n        self.n_local_physical_experts = self.n_physical_experts // ep_size\n\n        if self.tp_size > config.moe_num_experts:\n            raise ValueError(\n                f\"Tensor parallel size {self.tp_size} is greater than the number of experts {config.moe_num_experts}.\"\n            )\n        self.gate = GateLinear(\n            config.hidden_size,\n            config.moe_num_experts,\n            bias=False,\n            out_dtype=torch.float32,\n            params_dtype=torch.float32,\n            prefix=f\"{prefix}.gate\",\n        )\n        if not config.use_moe_router_bias:\n            raise ValueError(\"Step5 MoE currently requires use_moe_router_bias=true.\")\n        self.router_bias = nn.Parameter(\n            torch.zeros(config.moe_num_experts, dtype=torch.float32),\n            requires_grad=False,\n        )\n        if not config.need_fp32_gate:\n            raise ValueError(\"Step5 MoE requires need_fp32_gate=true for stable router logits.\")\n\n        activation = \"silu\"\n        swiglu_limits = config.swiglu_limits or []\n        swiglu_limit = swiglu_limits[self.layer_idx] if self.layer_idx < len(swiglu_limits) else None\n        if swiglu_limit not in (None, 0):\n            activation = \"swiglustep\""
},
{
"src": "reference",
"path": "inference/model.py",
"a": 2020,
"b": 2031,
"code": "    def route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:\n        \"\"\"Pick ``top_k`` experts per token and weight them.\"\"\"\n        logits = torch.nn.functional.linear(hidden_states.float(), self.gate.weight.float())\n        gate_prob = torch.sigmoid(logits)\n        scores = gate_prob + self.router_bias.view(1, -1)\n        top_scores, expert_ids = torch.topk(scores, self.top_k, dim=-1)\n\n        weights = top_scores - self.router_bias[expert_ids]\n        if self.renormalize:\n            weights = weights / (weights.sum(dim=-1, keepdim=True) + ROUTER_RENORM_EPS)\n        return weights * self.scaling_factor, expert_ids"
}
],
"experts": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 899,
"b": 935,
"code": "        quant_config = vllm_config.quant_config\n        parallel_config = vllm_config.parallel_config\n\n        self.hidden_size = config.hidden_size\n        self.enable_eplb = parallel_config.enable_eplb\n        self.n_routed_experts = config.moe_num_experts\n        self.n_logical_experts = self.n_routed_experts\n        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts\n        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts\n        self.n_local_physical_experts = self.n_physical_experts // ep_size\n\n        if self.tp_size > config.moe_num_experts:\n            raise ValueError(\n                f\"Tensor parallel size {self.tp_size} is greater than the number of experts {config.moe_num_experts}.\"\n            )\n        self.gate = GateLinear(\n            config.hidden_size,\n            config.moe_num_experts,\n            bias=False,\n            out_dtype=torch.float32,\n            params_dtype=torch.float32,\n            prefix=f\"{prefix}.gate\",\n        )\n        if not config.use_moe_router_bias:\n            raise ValueError(\"Step5 MoE currently requires use_moe_router_bias=true.\")\n        self.router_bias = nn.Parameter(\n            torch.zeros(config.moe_num_experts, dtype=torch.float32),\n            requires_grad=False,\n        )\n        if not config.need_fp32_gate:\n            raise ValueError(\"Step5 MoE requires need_fp32_gate=true for stable router logits.\")\n\n        activation = \"silu\"\n        swiglu_limits = config.swiglu_limits or []\n        swiglu_limit = swiglu_limits[self.layer_idx] if self.layer_idx < len(swiglu_limits) else None\n        if swiglu_limit not in (None, 0):\n            activation = \"swiglustep\""
},
{
"src": "reference",
"path": "inference/model.py",
"a": 2032,
"b": 2073,
"code": "    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"Return this rank's BF16 routed-expert contribution without a collective.\n\n        Iterates over this rank's local experts (the contiguous index slice\n        ``[start, end)``) and gathers, for each, the tokens routed to that expert's global\n        index. The residual stream is full on every rank, so the routed tokens are the same\n        everywhere. Expert GEMMs are grouped by expert for efficiency, but the deployed\n        ``ep_gather`` accumulates their BF16 outputs in top-k *slot* order using an FP32\n        accumulator and only then rounds the local result to BF16. Keep that order here;\n        the decoder combines this local result with its local shared-expert result and\n        performs one FP32 all-reduce.\n        \"\"\"\n        weights, expert_ids = self.route(hidden_states)\n        slot_output = torch.zeros(\n            (*hidden_states.shape[:-1], self.top_k, hidden_states.shape[-1]),\n            device=hidden_states.device,\n            dtype=hidden_states.dtype,\n        )\n        for local in range(self.n_local_experts):\n            global_idx = self.experts_start_idx + local\n            rows, slots = (expert_ids == global_idx).nonzero(as_tuple=True)\n            if rows.numel() == 0:\n                continue\n            tokens = hidden_states[rows]\n            hidden = clamped_swiglu(\n                self.gate_proj.apply_expert(local, tokens),\n                self.up_proj.apply_expert(local, tokens),\n                self.limit,\n            )\n            contribution = self.down_proj.apply_expert(local, hidden)\n            slot_output[rows, slots] = contribution.to(hidden_states.dtype)\n\n        if slot_output.is_cuda:\n            return weighted_topk_gather(\n                slot_output.contiguous(), weights.contiguous()\n            )\n\n        # CPU fallback mirrors the Triton kernel's logical slot order.\n        out = torch.zeros(\n            hidden_states.shape, device=hidden_states.device, dtype=torch.float32\n        )\n        for slot in range(self.top_k):"
}
],
"shared": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 899,
"b": 935,
"code": "        quant_config = vllm_config.quant_config\n        parallel_config = vllm_config.parallel_config\n\n        self.hidden_size = config.hidden_size\n        self.enable_eplb = parallel_config.enable_eplb\n        self.n_routed_experts = config.moe_num_experts\n        self.n_logical_experts = self.n_routed_experts\n        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts\n        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts\n        self.n_local_physical_experts = self.n_physical_experts // ep_size\n\n        if self.tp_size > config.moe_num_experts:\n            raise ValueError(\n                f\"Tensor parallel size {self.tp_size} is greater than the number of experts {config.moe_num_experts}.\"\n            )\n        self.gate = GateLinear(\n            config.hidden_size,\n            config.moe_num_experts,\n            bias=False,\n            out_dtype=torch.float32,\n            params_dtype=torch.float32,\n            prefix=f\"{prefix}.gate\",\n        )\n        if not config.use_moe_router_bias:\n            raise ValueError(\"Step5 MoE currently requires use_moe_router_bias=true.\")\n        self.router_bias = nn.Parameter(\n            torch.zeros(config.moe_num_experts, dtype=torch.float32),\n            requires_grad=False,\n        )\n        if not config.need_fp32_gate:\n            raise ValueError(\"Step5 MoE requires need_fp32_gate=true for stable router logits.\")\n\n        activation = \"silu\"\n        swiglu_limits = config.swiglu_limits or []\n        swiglu_limit = swiglu_limits[self.layer_idx] if self.layer_idx < len(swiglu_limits) else None\n        if swiglu_limit not in (None, 0):\n            activation = \"swiglustep\""
}
],
"moe_block": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/model.py",
"a": 899,
"b": 935,
"code": "        quant_config = vllm_config.quant_config\n        parallel_config = vllm_config.parallel_config\n\n        self.hidden_size = config.hidden_size\n        self.enable_eplb = parallel_config.enable_eplb\n        self.n_routed_experts = config.moe_num_experts\n        self.n_logical_experts = self.n_routed_experts\n        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts\n        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts\n        self.n_local_physical_experts = self.n_physical_experts // ep_size\n\n        if self.tp_size > config.moe_num_experts:\n            raise ValueError(\n                f\"Tensor parallel size {self.tp_size} is greater than the number of experts {config.moe_num_experts}.\"\n            )\n        self.gate = GateLinear(\n            config.hidden_size,\n            config.moe_num_experts,\n            bias=False,\n            out_dtype=torch.float32,\n            params_dtype=torch.float32,\n            prefix=f\"{prefix}.gate\",\n        )\n        if not config.use_moe_router_bias:\n            raise ValueError(\"Step5 MoE currently requires use_moe_router_bias=true.\")\n        self.router_bias = nn.Parameter(\n            torch.zeros(config.moe_num_experts, dtype=torch.float32),\n            requires_grad=False,\n        )\n        if not config.need_fp32_gate:\n            raise ValueError(\"Step5 MoE requires need_fp32_gate=true for stable router logits.\")\n\n        activation = \"silu\"\n        swiglu_limits = config.swiglu_limits or []\n        swiglu_limit = swiglu_limits[self.layer_idx] if self.layer_idx < len(swiglu_limits) else None\n        if swiglu_limit not in (None, 0):\n            activation = \"swiglustep\""
}
],
"mtp_fuse": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/mtp.py",
"a": 46,
"b": 82,
"code": "class AscendStep5MultiTokenPredictorLayer(Step5MultiTokenPredictorLayer):\n    \"\"\"Upstream predictor layer with the draft block swapped to Ascend.\"\"\"\n\n    def __init__(\n        self,\n        vllm_config: VllmConfig,\n        prefix: str,\n    ) -> None:\n        # Bypass the parent __init__: it hardcodes the CUDA\n        # Step5DecoderLayer. Everything else mirrors it verbatim so\n        # module/parameter names stay checkpoint-compatible.\n        nn.Module.__init__(self)\n        mtp_vllm_config = _get_mtp_vllm_config(vllm_config)\n        config = mtp_vllm_config.model_config.hf_text_config\n        self.fp32_residual_connection = config.fp32_residual_connection\n        quant_config = vllm_config.quant_config\n        self.enorm = AscendStep5RMSNorm(\n            config.hidden_size,\n            eps=config.rms_norm_eps,\n            zero_centered=config.zero_centered,\n            dtype=get_step5_norm_dtype(config),\n        )\n        self.hnorm = AscendStep5RMSNorm(\n            config.hidden_size,\n            eps=config.rms_norm_eps,\n            zero_centered=config.zero_centered,\n            dtype=get_step5_norm_dtype(config),\n        )\n        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)\n        self.shared_head = Step5MTPSharedHead(config=config, quant_config=quant_config, prefix=f\"{prefix}.shared_head\")\n        self.mtp_block = AscendStep5DecoderLayer(\n            mtp_vllm_config,\n            prefix=f\"{prefix}.mtp_block\",\n        )\n\n\nclass AscendStep5MultiTokenPredictor(Step5MultiTokenPredictor):"
}
],
"mtp_head": [
{
"src": "vllm-ascend",
"path": "vllm_ascend/models/step5/mtp.py",
"a": 46,
"b": 82,
"code": "class AscendStep5MultiTokenPredictorLayer(Step5MultiTokenPredictorLayer):\n    \"\"\"Upstream predictor layer with the draft block swapped to Ascend.\"\"\"\n\n    def __init__(\n        self,\n        vllm_config: VllmConfig,\n        prefix: str,\n    ) -> None:\n        # Bypass the parent __init__: it hardcodes the CUDA\n        # Step5DecoderLayer. Everything else mirrors it verbatim so\n        # module/parameter names stay checkpoint-compatible.\n        nn.Module.__init__(self)\n        mtp_vllm_config = _get_mtp_vllm_config(vllm_config)\n        config = mtp_vllm_config.model_config.hf_text_config\n        self.fp32_residual_connection = config.fp32_residual_connection\n        quant_config = vllm_config.quant_config\n        self.enorm = AscendStep5RMSNorm(\n            config.hidden_size,\n            eps=config.rms_norm_eps,\n            zero_centered=config.zero_centered,\n            dtype=get_step5_norm_dtype(config),\n        )\n        self.hnorm = AscendStep5RMSNorm(\n            config.hidden_size,\n            eps=config.rms_norm_eps,\n            zero_centered=config.zero_centered,\n            dtype=get_step5_norm_dtype(config),\n        )\n        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)\n        self.shared_head = Step5MTPSharedHead(config=config, quant_config=quant_config, prefix=f\"{prefix}.shared_head\")\n        self.mtp_block = AscendStep5DecoderLayer(\n            mtp_vllm_config,\n            prefix=f\"{prefix}.mtp_block\",\n        )\n\n\nclass AscendStep5MultiTokenPredictor(Step5MultiTokenPredictor):"
}
],
"o_proj": [
{
"src": "reference",
"path": "inference/model.py",
"a": 1627,
"b": 1638,
"code": "    def _gate_and_project(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"Apply the per-head sigmoid gate, then ``o_proj``.\n\n        The gate is applied *before* the output projection and per head, so it can suppress\n        an entire head's contribution. Applying it after ``o_proj`` would need a different\n        weight shape and is not the same function.\n        \"\"\"\n        if self.use_head_wise_attn_gate:\n            gate = self.g_proj(hidden_states).sigmoid().unsqueeze(-1)\n            attn_output = attn_output * gate.to(attn_output.dtype)\n        return self.o_proj(attn_output.reshape(attn_output.shape[0], -1))"
}
],
"dense_mlp": [
{
"src": "reference",
"path": "inference/model.py",
"a": 1874,
"b": 1879,
"code": "    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        gate = self.gate_proj(hidden_states)\n        up = self.up_proj(hidden_states)\n        return self.down_proj(clamped_swiglu(gate, up, self.limit))"
}
],
"idx_proj": [
{
"src": "reference",
"path": "inference/kernel.py",
"a": 1953,
"b": 1994,
"code": "    def project(\n        self, hidden_states: torch.Tensor, positions: torch.Tensor\n    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:\n        \"\"\"Project and normalise the indexer's q/k/z, and scale its per-head weights.\n\n        Returns:\n            ``(index_q [tokens, groups, heads_per_group, proxy], index_k [tokens, 1, proxy],\n            index_z [tokens, 1, proxy], weights [tokens, groups, heads_per_group] fp32)``.\n        \"\"\"\n\n        owner = self.owner\n        proxy_dim = self.geometry.proxy_dim\n        tokens = hidden_states.shape[0]\n\n        index_q = owner.sparse_indexer_q(hidden_states)\n        index_k = owner.sparse_indexer_k(hidden_states)\n        index_z = owner.sparse_indexer_z(hidden_states)\n\n        index_q, index_k, index_z = indexer_norm_rope(\n            index_q.contiguous(),\n            index_k.contiguous(),\n            index_z.contiguous(),\n            # Keep registered norm parameters in FP32 for checkpoint loading;\n            # round them to the activation dtype before the fused operation.\n            owner.sparse_indexer_q_norm.weight.to(dtype=index_q.dtype),\n            owner.sparse_indexer_k_norm.weight.to(dtype=index_k.dtype),\n            owner.sparse_indexer_k_norm.bias.to(dtype=index_k.dtype),\n            owner.sparse_indexer_rope_cos,\n            owner.sparse_indexer_rope_sin,\n            positions,\n            head_dim=proxy_dim,\n            num_q_heads=self.num_heads,\n            num_k_heads=1,\n            rotary_dim=owner.sparse_indexer_rope_cos.shape[1],\n            eps=owner.sparse_indexer_q_norm.variance_epsilon,\n            q_norm_weight_bias=1.0,\n        )\n\n        # Store the checkpoint weight in FP32, round it to the activation dtype\n        # for the GEMM, then widen the result before applying the prescale.\n        weights = torch.nn.functional.linear(\n            hidden_states,"
}
]
};
