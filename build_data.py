import json, os, re, glob

META = r"D:\codex\step5\_meta"
OUT = r"D:\codex\step5\model-atlas\assets"
os.makedirs(OUT, exist_ok=True)

def load(name):
    with open(os.path.join(META, name), encoding="utf-8-sig") as f:
        return json.load(f)

cfg = load("config.json")
txt = cfg["text_config"]
idx = load("model.safetensors.index.json")
wmap = idx["weight_map"]

headers = {}
for path in glob.glob(os.path.join(META, "hdr_*.json")):
    with open(path, encoding="utf-8-sig") as f:
        head = json.load(f)
    for k, v in head.items():
        if k == "__metadata__":
            continue
        headers.setdefault(k, {"dtype": v["dtype"], "shape": v["shape"], "file": os.path.basename(path)[4:-5]})

H = txt["hidden_size"]
NQ = txt["num_attention_heads"]
NKV = txt["num_attention_groups"]
HD = txt["head_dim"]
INTER = txt["intermediate_size"]
E = txt["moe_num_experts"]
EI = txt["moe_intermediate_size"]
SD = txt["share_expert_dim"]
V = txt["vocab_size"]
PD = txt["sparse_config"]["proxy_dim"]
IH = txt["sparse_config"]["sparse_indexer_num_heads"]
NL = txt["num_hidden_layers"]
MTP = txt["num_nextn_predict_layers"]
TYPES = txt["layer_types"]
MOE = set(txt["moe_layer_list"])

RULES = [
    (r"\.input_layernorm\.weight$", "F32", [H]),
    (r"\.post_attention_layernorm\.weight$", "F32", [H]),
    (r"\.self_attn\.q_proj\.weight$", "BF16", [NQ * HD, H]),
    (r"\.self_attn\.[kv]_proj\.weight$", "BF16", [NKV * HD, H]),
    (r"\.self_attn\.o_proj\.weight$", "BF16", [H, NQ * HD]),
    (r"\.self_attn\.g_proj\.weight$", "BF16", [NQ, H]),
    (r"\.self_attn\.[qk]_norm\.weight$", "F32", [HD]),
    (r"sparse_indexer_q\.weight$", "BF16", [IH * PD, H]),
    (r"sparse_indexer_[kz]\.weight$", "BF16", [PD, H]),
    (r"sparse_indexer_w\.weight$", "F32", [IH, H]),
    (r"sparse_indexer_q_norm\.weight$", "F32", [PD]),
    (r"sparse_indexer_k_norm\.(weight|bias)$", "F32", [PD]),
    (r"\.ssmax_s$", "F32", [NQ]),
    (r"\.moe\.gate\.weight$", "BF16", [E, H]),
    (r"\.moe\.router_bias$", "F32", [E]),
    (r"\.moe\.(gate|up)_proj\.weight_scale_inv$", "F32", [E, EI // 128, H // 128]),
    (r"\.moe\.down_proj\.weight_scale_inv$", "F32", [E, H // 128, EI // 128]),
    (r"\.moe\.(gate|up)_proj\.weight$", "FP8", [E, EI, H]),
    (r"\.moe\.down_proj\.weight$", "FP8", [E, H, EI]),
    (r"share_expert\.(gate|up)_proj\.weight$", "BF16", [SD, H]),
    (r"share_expert\.down_proj\.weight$", "BF16", [H, SD]),
    (r"\.mlp\.(gate|up)_proj\.weight$", "BF16", [INTER, H]),
    (r"\.mlp\.down_proj\.weight$", "BF16", [H, INTER]),
    (r"\.enorm\.weight$", "F32", [H]),
    (r"\.hnorm\.weight$", "F32", [H]),
    (r"\.eh_proj\.weight$", "BF16", [H, 2 * H]),
    (r"shared_head\.norm\.weight$", "F32", [H]),
    (r"shared_head\.output\.weight$", "BF16", [V, H]),
]

def scale_key(li):
    return "model.layers.%d.moe.gate_proj.weight_scale_inv" % li

def resolve(name, li):
    if name in headers:
        h = headers[name]
        return {"name": name, "dtype": h["dtype"], "shape": h["shape"], "src": "header", "file": h["file"]}
    for pat, dt, shp in RULES:
        if re.search(pat, name):
            if dt == "FP8" and scale_key(li) not in wmap:
                dt = "BF16"
            return {"name": name, "dtype": dt, "shape": shp, "src": "derived"}
    return {"name": name, "dtype": "?", "shape": [], "src": "unknown"}

by_layer = {}
for name in wmap:
    m = re.match(r"model\.layers\.(\d+)\.", name)
    if m:
        by_layer.setdefault(int(m.group(1)), []).append(name)

layers = []
for li in range(NL + MTP):
    names = sorted(by_layer.get(li, []))
    attn = TYPES[li] if li < len(TYPES) else "sliding_attention"
    is_moe = li in MOE
    if li >= NL:
        kind = "mtp"
    elif is_moe:
        kind = "moe"
    else:
        kind = "dense"
    tensors = [resolve(n, li) for n in names]
    verified = all(t["src"] == "header" for t in tensors) and len(tensors) > 0
    expert_dtype = ("FP8" if scale_key(li) in wmap else "BF16")
    layers.append({
        "idx": li, "kind": kind, "attn": attn, "moe": is_moe,
        "sparse": attn == "full_attention" and li < NL,
        "expertDtype": expert_dtype if is_moe else None,
        "ropeTheta": txt["rope_theta"][li],
        "rotarySpan": int(round(HD * txt["partial_rotary_factors"][li])),
        "window": txt["sliding_window"] if attn == "sliding_attention" else None,
        "tensors": tensors, "verified": verified,
    })

vision = []
for name, h in sorted(headers.items()):
    if name.startswith("vision_model.") or name.startswith("vit_large_projector"):
        vision.append({"name": name, "dtype": h["dtype"], "shape": h["shape"]})

top = []
for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]:
    if name in headers:
        h = headers[name]
        top.append({"name": name, "dtype": h["dtype"], "shape": h["shape"]})

asc = load("ascend_quant_model_description.json")
quant = {"fp8Layers": [], "bf16ExpertLayers": [], "ascendTarget": "W8A8_MXFP8"}
for li in range(NL):
    if li in MOE:
        key = "model.layers.%d.moe.gate_proj.weight" % li
        if key.replace(".weight", ".weight_scale_inv") in wmap:
            quant["fp8Layers"].append(li)
        else:
            quant["bf16ExpertLayers"].append(li)
quant["ascendFloat"] = sum(1 for k, v in asc.items() if v == "FLOAT" and k != "model_quant_type")
quant["ascendMxfp8"] = sum(1 for k, v in asc.items() if v == "W8A8_MXFP8" and k != "model_quant_type")
quant["ascendMxfp8Weights"] = sum(1 for k, v in asc.items() if v == "W8A8_MXFP8" and k.endswith(".weight"))
quant["ascendMxfp8Scales"] = sum(1 for k, v in asc.items() if v == "W8A8_MXFP8" and k.endswith("weight_scale"))
quant["officialScaleTensors"] = sum(1 for k in wmap if k.endswith("weight_scale_inv"))

groups = []
gmap = {}
for L in layers:
    sig = (L["kind"], L["attn"], L["expertDtype"], L["rotarySpan"], L["ropeTheta"], L["window"])
    key = "|".join(str(x) for x in sig)
    if key not in gmap:
        gmap[key] = {"id": len(groups), "key": key, "kind": L["kind"], "attn": L["attn"],
                     "expertDtype": L["expertDtype"], "rotarySpan": L["rotarySpan"],
                     "ropeTheta": L["ropeTheta"], "window": L["window"], "layers": [], "rep": L["idx"]}
        groups.append(gmap[key])
    gmap[key]["layers"].append(L["idx"])
for g in groups:
    g["count"] = len(g["layers"])
    g["tensors"] = len(by_layer.get(g["rep"], []))

quant["ascendFp8Layers"] = []
quant["ascendBf16ExpertLayers"] = []
quant["ascendPerLayer"] = {}
for li in range(NL):
    if li not in MOE:
        continue
    k = "model.layers.%d.moe.gate_proj.weight" % li
    v = asc.get(k, "?")
    quant["ascendPerLayer"][str(li)] = v
    if v == "W8A8_MXFP8":
        quant["ascendFp8Layers"].append(li)
    else:
        quant["ascendBf16ExpertLayers"].append(li)

def rng(xs):
    if not xs:
        return "-"
    return str(xs[0]) + "~" + str(xs[-1]) if len(xs) > 1 else str(xs[0])

quant["officialRange"] = rng(quant["fp8Layers"])
quant["ascendRange"] = rng(quant["ascendFp8Layers"])
quant["officialBf16"] = quant["bf16ExpertLayers"]
quant["ascendBf16"] = quant["ascendBf16ExpertLayers"]
quant["sameRange"] = quant["fp8Layers"] == quant["ascendFp8Layers"]
payload = {
    "meta": {
        "model": "Step-5-Preview", "arch": cfg["architectures"][0], "modelType": cfg["model_type"],
        "totalParamsB": 601, "activeParamsB": 26.6, "repoBytes": idx["metadata"]["total_size"],
        "tensorCount": len(wmap), "headerTensors": len(headers),
        "sources": ["modelscope: stepfun-ai/Step-5-Preview (config + index + safetensors headers)",
                     "modelscope: Eco-Tech/Step-5-Preview-w8a8-mxfp8",
                     "inference/model.py + kernel.py"],
    },
    "cfg": {
        "hidden": H, "heads": NQ, "kvGroups": NKV, "headDim": HD, "inter": INTER,
        "experts": E, "topk": txt["moe_top_k"], "expertInner": EI, "sharedInner": SD,
        "vocab": V, "layers": NL, "mtp": MTP, "window": txt["sliding_window"],
        "ctx": txt["max_position_embeddings"], "routerScale": txt["moe_router_scaling_factor"],
        "swigluLimit": txt["swiglu_limits"][0], "normEps": txt["rms_norm_eps"],
    },
    "sparse": txt["sparse_config"],
    "vision": cfg["vision_config"],
    "visionTensors": vision,
    "topTensors": top,
    "layers": layers, "groups": groups,
    "quant": quant,
    "imageTokens": {"overview": cfg["image_token_len"], "crop": cfg["patch_token_len"],
                     "imageSize": cfg["vision_config"]["image_size"], "patch": cfg["vision_config"]["patch_size"]},
}

with open(os.path.join(OUT, "data.js"), "w", encoding="utf-8-sig") as f:
    f.write("window.ATLAS = ")
    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    f.write(";\n")

print("layers", len(layers), "tensors", len(wmap), "header", len(headers))
print("verified layers", sum(1 for l in layers if l["verified"]))
print("fp8", len(quant["fp8Layers"]), "bf16 experts", quant["bf16ExpertLayers"])
print("vision tensors", len(vision))







