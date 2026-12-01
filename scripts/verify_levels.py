"""Physical verification: run the reference controller on every level of a directory, one shard per GPU.

    python -m scripts.verify_levels runs/batch/staging/levels --output runs/batch/verify --gpus 0 1 2 3

Each shard is a scripts.procedural_oracle process run with --python (the interpreter that has Isaac Sim). Writes
<output>/oracle/<level>.json and <output>/summary.json with {"solved": [...], "failed": {level: "<atom> <phase> <error>"}};
with --video also <level>.mp4.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("levels", type=Path, help="directory of level YAML files")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--python", default="python", help="Python interpreter with Isaac Sim 5.1")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ids = sorted(p.stem for p in args.levels.glob("*.yaml"))
    environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONPATH=str(ROOT))
    shards = []
    for k, gpu in enumerate(args.gpus):
        log = (args.output / f"shard-{k}.log").open("w")
        shards.append(subprocess.Popen([args.python, "-m", "scripts.procedural_oracle", str(args.levels.resolve()),
                                        "--output", str((args.output / "oracle").resolve()),
                                        "--shard", f"{k}/{len(args.gpus)}", "--gpu", str(gpu),
                                        *(["--video"] if args.video else [])],
                                       stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=ROOT))
    print(f"verifying {len(ids)} levels on gpus {args.gpus}", flush=True)
    for shard in shards:
        shard.wait()
    results = {i: json.loads((args.output / "oracle" / f"{i}.json").read_text()) for i in ids
               if (args.output / "oracle" / f"{i}.json").exists()}
    summary = {"levels": len(ids), "missing": sorted(set(ids) - set(results)),
               "solved": sorted(k for k, r in results.items() if r["solved"]),
               "failed": {k: f"{r['failed_atom']} {r['phase']} {r['error']}" for k, r in sorted(results.items())
                          if not r["solved"]}}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"solved {len(summary['solved'])}/{len(ids)}, missing {len(summary['missing'])}", flush=True)


if __name__ == "__main__":
    main()
