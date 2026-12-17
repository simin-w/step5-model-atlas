import io, os
base = r"D:\codex\step5\model-atlas\assets"
parts = ["_core.js", "_atlas.js", "_views.js", "_boot.js"]
out = "\n".join(io.open(os.path.join(base, p), encoding="utf-8-sig").read() for p in parts)
io.open(os.path.join(base, "app.js"), "w", encoding="utf-8").write(out)
print("assembled from", parts, "chars", len(out))
