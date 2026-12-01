"""Download the third-party assets the scenes use, as listed in assets/manifest.json:

- the Franka Panda arm and the Isaac Sim 5.1 office and warehouse props, from NVIDIA's public Isaac Sim asset server;
- the NVIDIA SimReady props (CC-BY-4.0), from the Hugging Face dataset nvidia/simready-assets;
- the CC0 texture library (ambientCG, Poly Haven) with the maps derived from it, from FudanCVL/RoboEscape on Hugging Face.

    python -m scripts.fetch_assets

Files already present are skipped, so an interrupted download resumes by running it again.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import urllib.parse
import urllib.request

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    partial.rename(target)


def main():
    manifest = json.loads((ROOT / "assets/manifest.json").read_text())
    isaac = manifest["isaac"]
    with ThreadPoolExecutor(16) as pool:
        for future in [pool.submit(fetch, isaac["url"] + urllib.parse.quote(source), ROOT / target) for target, source in isaac["files"].items()]:
            future.result()
    print(f"Isaac Sim assets: {len(isaac['files'])} files", flush=True)
    simready = manifest["simready"]
    cache = ROOT / "assets/.simready"
    snapshot_download(simready["repo"], repo_type="dataset", local_dir=cache,
                      allow_patterns=[f"{folder}/*" for folder in simready["folders"].values()])
    for target, folder in simready["folders"].items():
        if not (ROOT / target).exists():
            (ROOT / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(cache / folder, ROOT / target)
    print(f"SimReady props: {len(simready['folders'])} folders", flush=True)
    library = manifest["library"]
    snapshot_download(library["repo"], local_dir=ROOT, allow_patterns=[library["path"] + "/*"])
    print("texture library: " + library["path"], flush=True)


if __name__ == "__main__":
    main()
