import io, json, os, re
VA = r"D:\codex\step5\_meta\va"
REF = r"D:\codex\step5\_meta\inference"
OUT = r"D:\codex\step5\model-atlas\assets\code.js"

def read(p):
    return io.open(p, encoding="utf-8-sig").read().split("\n")

def grab_func(lines, name, cap=42):
    pat = re.compile(r"^(\s*)(async def|def|class)\s+" + re.escape(name) + r"\b")
    for i, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        ind = len(m.group(1))
        j = i + 1
        while j < len(lines) and j - i < cap:
            s = lines[j]
            if s.strip() and (len(s) - len(s.lstrip())) <= ind and re.match(r"\s*(def |class |@|async def )", s):
                break
            j += 1
        return i + 1, j, "\n".join(lines[i:j]).rstrip()
    return None

def grab_range(lines, a, b):
    return a, b, "\n".join(lines[a-1:b]).rstrip()

VAMAP = {
  "input_norm": ("fused_add_rms_norm.py", "func", "fused_add_rms_norm_cast"),
  "post_norm": ("fused_add_rms_norm.py", "func", "fused_add_rms_norm_cast"),
  "add_attn": ("fused_add_rms_norm.py", "func", "rounded_add_rms_norm"),
  "qk_rope": ("fused_qknorm_rope.py", "func", "fused_qknorm_rope"),
  "rope_apply": ("fused_qknorm_rope.py", "func", "fused_qknorm_rope"),
  "q_norm": ("fused_qknorm_rope.py", "func", "fused_qknorm_rope"),
  "k_norm": ("fused_qknorm_rope.py", "func", "fused_qknorm_rope"),
  "idx_norm": ("indexer_qkz_norm_rope.py", "func", "fused_indexer_qkz_norm_rope"),
  "summary": ("summary_update.py", "func", "update_decode"),
  "score": ("indexer_region_score.py", "func", "indexer_score_topk"),
  "topk": ("indexer_region_score.py", "func", "indexer_score_topk"),
  "sparse_attn": ("generic_block_sparse_attention.py", "func", "gbsa_sparse_attention"),
  "gate_o": ("gated_scale.py", "func", "gated_scale"),
  "gate_apply": ("gated_scale.py", "func", "gated_scale"),
  "gate_proj": ("gated_scale.py", "func", "gated_scale"),
  "qkv": ("model.py", "range", (548, 590)),
  "q_proj": ("model.py", "range", (548, 590)),
  "k_proj": ("model.py", "range", (548, 590)),
  "v_proj": ("model.py", "range", (548, 590)),
  "sliding_attn": ("model.py", "range", (799, 840)),
  "router": ("model.py", "range", (899, 935)),
  "experts": ("model.py", "range", (899, 935)),
  "shared": ("model.py", "range", (899, 935)),
  "moe_block": ("model.py", "range", (899, 935)),
  "mtp_fuse": ("mtp.py", "range", (46, 82)),
  "mtp_head": ("mtp.py", "range", (46, 82)),
}
REFMAP = {
  "input_norm": ("model.py", "func", "forward", 970),
  "qkv": ("model.py", "func", "_project", 1591),
  "q_proj": ("model.py", "func", "_project", 1591),
  "gate_o": ("model.py", "func", "_gate_and_project", 1627),
  "gate_apply": ("model.py", "func", "_gate_and_project", 1627),
  "o_proj": ("model.py", "func", "_gate_and_project", 1627),
  "sparse_attn": ("model.py", "func", "_sparse_attention", 1686),
  "sliding_attn": ("model.py", "func", "_sliding_attention", 1741),
  "router": ("model.py", "func", "route", 2020),
  "experts": ("model.py", "func", "forward", 2032),
  "dense_mlp": ("model.py", "func", "forward", 1874),
  "idx_proj": ("kernel.py", "func", "project", 1953),
  "summary": ("kernel.py", "func", "update_summaries_decode", 2046),
  "score": ("kernel.py", "func", "indexer_logits", 518),
  "topk": ("kernel.py", "func", "region_topk_ids", 814),
}

FILEPATH = {
  "fused_add_rms_norm.py": "vllm_ascend/ops/triton/step5/fused_add_rms_norm.py",
  "fused_qknorm_rope.py": "vllm_ascend/ops/triton/step5/fused_qknorm_rope.py",
  "indexer_qkz_norm_rope.py": "vllm_ascend/ops/triton/step5/indexer_qkz_norm_rope.py",
  "summary_update.py": "vllm_ascend/ops/triton/step5/summary_update.py",
  "gated_scale.py": "vllm_ascend/ops/triton/step5/gated_scale.py",
  "indexer_region_score.py": "vllm_ascend/models/step5/ops/indexer_region_score.py",
  "generic_block_sparse_attention.py": "vllm_ascend/models/step5/ops/generic_block_sparse_attention.py",
  "model.py": "vllm_ascend/models/step5/model.py",
  "mtp.py": "vllm_ascend/models/step5/mtp.py",
}
cache = {}
def lines_of(base, key):
    k = (base, key)
    if k not in cache:
        path = os.path.join(base, key) if base == REF else os.path.join(base, FILEPATH[key].replace("/", "__"))
        cache[k] = read(path)
    return cache[k]

out = {}
def emit(op, src, path, a, b, code):
    out.setdefault(op, []).append({"src": src, "path": path, "a": a, "b": b, "code": code})

for op, (f, kind, arg) in VAMAP.items():
    ls = lines_of(VA, f)
    if kind == "func":
        r = grab_func(ls, arg)
        if not r:
            print("miss va", op, arg); continue
        a, b, code = r
    else:
        a, b = arg; a, b, code = grab_range(ls, a, b)
    emit(op, "vllm-ascend", FILEPATH[f], a, b, code)

for op, (f, kind, name, hint) in REFMAP.items():
    ls = lines_of(REF, f)
    sub = ls[hint-1:]
    r = grab_func(sub, name)
    if not r:
        print("miss ref", op, name); continue
    a, b, code = r
    emit(op, "reference", "inference/" + f, hint + a - 1, hint + b - 1, code)

io.open(OUT, "w", encoding="utf-8").write("window.CODE = " + json.dumps(out, ensure_ascii=False, indent=0) + ";\n")
print("ops with code", len(out), "snippets", sum(len(v) for v in out.values()), "bytes", os.path.getsize(OUT))

