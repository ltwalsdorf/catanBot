"""Add pinned runtime and approved catanBot weights to an existing Pages checkout."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

BASE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
ASSETS = {
    "numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl": "ebb61241d962b98b21597d7ce43b67668a6d5bab3acec4fbe958657320d7cd08",
    "pyodide-lock.json": "9c45b916001a750f4102fc287494f3eab215909c7535c626a20db80fd6333e2c",
    "pyodide.asm.js": "6b4c90de5b7172873f04f21884d0e9d2274e305fe32116558fe3e4fbe3618d51",
    "pyodide.asm.wasm": "a50dd1843f805a0b7c45b61037ee0d7b26dfe85efe0e18ef95a34ad24e401f5f",
    "pyodide.js": "b4cb23a53aba19c221659b9fb40a2f18281d685691dc06647fb0afd0681baf98",
    "python_stdlib.zip": "16611534726e5d8ac2bd8f926410b2dcb8d6f49aa24913463533b457a2115c16",
}
MODEL_NAMES = {
    "graph-imitation": "Graph imitation",
    "graph-strategy": "Graph + strategy reranker",
    "imitation": "Original imitation",
    "imitation-trade": "Trade-aware imitation",
    "imitation-trade-road": "Trade + road imitation",
    "imitation-trade-road-opening": "Trade + road + opening imitation",
    "imitation-opponent-beliefs": "Opponent-belief imitation",
    "ppo-opening-vs-planning": "Opening PPO vs. planning",
    "ppo-warm": "Warm-start PPO",
    "ppo-smoke": "PPO smoke-test checkpoint",
}
GROUPS = {
    "evolution-strategies-01": "Evolution strategies",
    "graph-ppo-pilot": "Graph PPO pilot",
    "neuroevolution-01": "Neuroevolution",
    "tournament-evolution-01": "Tournament evolution",
}
OPTIONS = ("trade_features", "road_features", "opening_features", "belief_features", "graph", "action_reranker_inputs")

def populate_runtime(root):
    vendor = root / "vendor" / "pyodide"
    vendor.mkdir(parents=True, exist_ok=True)
    for name, expected in ASSETS.items():
        dest = vendor / name
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(Request(BASE+name, headers={"User-Agent":"catanBot-Pages"}), timeout=75) as response:
            data = response.read(16*1024*1024+1)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Could not verify {name}")
        dest.write_bytes(data)

def export_models(root, checkpoint_dir):
    import numpy as np
    import torch
    checkpoint_dir = checkpoint_dir.resolve(strict=True)
    out = root / "models"
    out.mkdir(exist_ok=True)
    catalog = [entry for entry in json.loads((root/"bots.json").read_text("utf-8")) if not entry.get("path") or entry.get("kind") == "planning-v2"]
    exported = []
    for checkpoint in sorted(checkpoint_dir.rglob("*.pt")):
        if checkpoint.resolve().parent != checkpoint.parent.resolve() or checkpoint.is_symlink():
            raise ValueError(f"Refusing to follow checkpoint link: {checkpoint.name}")
        relative = checkpoint.relative_to(checkpoint_dir).with_suffix("")
        name = relative.as_posix()
        if not re.fullmatch(r"[a-zA-Z0-9/_-]+",name): raise ValueError(f"Invalid model filename: {name}")
        path = "models/" + str(relative).replace("\\","/") + ".npz"
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state.get("version") != 1 or not isinstance(state.get("model"), dict):
            raise ValueError(f"Unsupported checkpoint: {name}")
        arrays = {}
        for key, tensor in state["model"].items():
            if not isinstance(tensor,torch.Tensor) or tensor.dtype != torch.float32 or not tensor.isfinite().all():
                raise ValueError(f"Unsupported tensor in {name}: {key}")
            arrays[key] = tensor.detach().numpy()
        meta = {key:state[key] for key in ("version", *OPTIONS) if key in state}
        arrays["__catanbot__"] = np.frombuffer(json.dumps(meta,sort_keys=True).encode(), dtype=np.uint8)
        stream=BytesIO(); np.savez_compressed(stream, **arrays)
        dest.write_bytes(stream.getvalue())
        group = GROUPS.get(relative.parts[0],"Trained models")
        label = MODEL_NAMES.get(name,f"{group} · {relative.name.replace('-', ' ')}")
        catalog.append({"id":name,"name":label,"group":group,"path":"./"+path,
                        "description":"Trained checkpoint · runs on this device."})
        exported.append(name)
    if not exported: raise ValueError("No checkpoints found")
    (root/"bots.json").write_text(json.dumps(catalog, indent=2)+"\n","utf-8")
    return exported

def verify_models(root):
    sys.path.insert(0,str(root/"runtime"))
    from browser_tensor import install
    install()
    from browser_checkpoint import load_model
    from browser_game import BrowserGame
    catalog=json.loads((root/"bots.json").read_text("utf-8"))
    exports=[row for row in catalog if row.get("path")]
    for row in exports:
        path=str(root/row["path"])
        if row.get("kind") != "planning-v2":
            load_model(Path(path).read_bytes())
        game=BrowserGame(103,[row["id"],"scripted","planning"],[row["name"],"Scripted","Planning"],{row["id"]:path})
        for _ in range(4):
            game.act(game.snapshot()["actions"][0]["id"],None)
            game.advance_bots(skip=True)
        assert game.snapshot()["phase"]=="roll",row["id"]
        print("Verified:",row["id"])

def bump_version(root):
    digest=hashlib.sha256()
    candidates = [p for p in root.iterdir()
                  if p.is_file() and p.name not in {"sw.js", "PAGES.md", ".gitattributes"}
                  and p.suffix in {".html", ".css", ".js", ".json", ".webmanifest", ".png", ".svg"}]
    for directory, suffixes in (
        ("runtime", {".py"}), ("models", {".npz"}), ("vendor/pyodide", {".js", ".wasm", ".whl", ".zip", ".json"})
    ):
        candidates.extend(p for p in (root/directory).rglob("*") if p.is_file() and p.suffix in suffixes)
    for p in sorted(candidates):
        digest.update(p.relative_to(root).as_posix().encode())
        digest.update(p.read_bytes())
    f=root/"sw.js"
    f.write_text(re.sub(r"catanBot-pwa-[a-zA-Z0-9]+","catanBot-pwa-"+digest.hexdigest()[:12],
                        f.read_text("utf-8"),count=1),"utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--skip-runtime", action="store_true")
    args=parser.parse_args()
    pages=Path(__file__).resolve().parents[1]
    if not args.skip_runtime: populate_runtime(pages)
    if args.checkpoints:
        names=export_models(pages,args.checkpoints)
        verify_models(pages)
        print(f"Verified {len(names)} public opponent exports")
    bump_version(pages)
