# RoboEscape: Generating Verifiable Escape Rooms for Long-Horizon Robot-Use Agents

Kaining Ying, Lihong Lin, Haonan Han, Zhiquan Wu, Junyan He, Chen Xin, Guanglu Wan, Jie Hu, Henghui Ding<sup>✉</sup><br>
*Fudan University, Tsinghua University, Meituan*

[![Project Page](https://img.shields.io/badge/Project-Page-514579?logo=googlechrome&logoColor=white)](https://fudancvl.github.io/robotics/roboescape/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](RoboEscape.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RoboEscape-ffd21e)](https://huggingface.co/FudanCVL/RoboEscape)

![RoboEscape](assets/teaser.png)

> **TL;DR:** RoboEscape composes reusable mechanisms into multi-room escape rooms, admits a level only after a symbolic solver plans it and a reference controller escapes it in Isaac Sim, and evaluates foundation models that drive a mobile manipulator through low-level robot tools.

## Release

- [x] Paper ([RoboEscape.pdf](RoboEscape.pdf))
- [x] The 100 physically verified levels across five difficulty tiers ([Hugging Face](https://huggingface.co/FudanCVL/RoboEscape))
- [x] Level generator, symbolic solver, Isaac Sim scenes and reference controller
- [x] Robot tools, agent harnesses and evaluation scripts
- [x] The 560 scored evaluation attempts of the paper ([Hugging Face](https://huggingface.co/FudanCVL/RoboEscape))

## Installation

RoboEscape runs on Linux with an NVIDIA RTX GPU (24 GB is enough for two concurrent scenes) and Python 3.11, the
version Isaac Sim 5.1 supports. Recording videos (`--video`) also needs `ffmpeg` on the PATH.

```bash
git clone https://github.com/FudanCVL/RoboEscape.git && cd RoboEscape
conda create -n roboescape python=3.11 -y && conda activate roboescape
pip install -e ".[sim]" --extra-index-url https://pypi.nvidia.com
python -m scripts.fetch_assets
```

`scripts.fetch_assets` downloads the third-party assets listed in `assets/manifest.json` into `assets/`: the Franka
Panda and the office and warehouse props from NVIDIA's public Isaac Sim 5.1 asset server, seven NVIDIA SimReady props
from the Hugging Face dataset `nvidia/simready-assets`, and the CC0 texture library from this project's Hugging Face
repository. Download the levels and the evaluation attempts into `data/`:

```bash
hf download FudanCVL/RoboEscape --local-dir data --include "levels/*"   # levels only
hf download FudanCVL/RoboEscape --local-dir data                        # levels and the 560 attempts
```

The agent harnesses call the model through its own command line tool: [Codex CLI](https://github.com/openai/codex)
(`agents.codex`), [Claude Code](https://github.com/anthropics/claude-code) (`agents.claude_code`) or the Antigravity
CLI `agy` (`agents.antigravity`). Install the one you use.

## Quick Start

Let the reference controller escape a Basic level in Isaac Sim and record a video:

```bash
OMNI_KIT_ACCEPT_EULA=YES python -m scripts.procedural_oracle data/levels/basic --only $(ls data/levels/basic | head -1 | cut -d. -f1) \
    --output runs/oracle --video
```

`runs/oracle/<level>.json` logs every plan step and `runs/oracle/<level>.mp4` shows the room from above beside the
robot's left, right and wrist cameras.

## Evaluation

`scripts.evaluate` starts the robot server (`roboescape.serve`) for each level and lets a model play it through a
harness. The model sees the three camera images and controls the arm, gripper and base through low-level robot tools;
it also has a shell in a sandbox with the observations it has received. The tool budget per level is set from the
reference plan's length.

```bash
OPENAI_API_KEY=... python -m scripts.evaluate --levels data/levels/basic --harness codex --model gpt-5.1 \
    --output runs/basic-gpt --gpus 0 0 1 1
ANTHROPIC_BASE_URL=... ANTHROPIC_AUTH_TOKEN=... python -m scripts.evaluate --levels data/levels/easy \
    --harness claude_code --model <model> --output runs/easy-claude --gpus 0 0
```

`--gpus` lists one entry per concurrent attempt; a 24 GB card holds two. Each attempt is written to
`<output>/<level>/<model>-r<k>/`, and `verdict.json` there decides success: the level is escaped when the symbolic
state read from the physics reaches the goal. The shell sandbox does not cut network access, so run evaluations on a
machine you are willing to expose to the model.

## Analysis

Score the released attempts, or your own runs, with the paper's metrics (escape rate, mean progress, median robot and
shell calls, mean output tokens):

```bash
python -m scripts.analyze data
python -m scripts.analyze data --runs runs/basic-gpt
```

## Level generation

`scripts.make_levels` generates symbolic levels, keeps those that fit the scene templates, replays the reference plan
through the text interface, asks a language model to review clue sufficiency and to stage every room, and finally
admits the levels the reference controller escapes in Isaac Sim.

```bash
OPENAI_API_KEY=... python -m scripts.make_levels --output runs/batch-a --gpus 0 1 2 3 \
    --count 40 --rooms 6 --loops 1 --spread 2 --seed 41
```

`runs/batch-a/levels/` then holds the admitted levels, and `summary.json` records where each rejected level stopped.

## Code layout

| Path | Content |
|---|---|
| `roboescape/tasks/` | atoms, level schema, symbolic solver, generator, text interface |
| `roboescape/mechanisms/` | physical mechanism templates and the bridge from physics to symbolic state |
| `roboescape/scenes/`, `roboescape/realism/` | room layout, staging, materials and props |
| `roboescape/procedural_room.py`, `roboescape/robots/` | the Isaac Sim world and the mobile Panda |
| `roboescape/oracles/` | the reference controller |
| `roboescape/serve.py`, `roboescape/interface.py` | the robot server and its tools |
| `agents/` | the Codex, Claude Code and Antigravity harnesses and the sandboxed shell |
| `scripts/` | asset download, level pipeline, evaluation and analysis |

## License

The code is released under the [Apache License 2.0](LICENSE). The levels and evaluation attempts on Hugging Face are
released under CC BY 4.0. Third-party assets keep their own licenses:

- Omron mobile base mesh from [robosuite](https://github.com/ARISE-Initiative/robosuite) and camera poses from
  [RoboCasa](https://github.com/robocasa/robocasa), MIT (`assets/pandaomron/`);
- Franka Panda and Isaac Sim props, under the NVIDIA Isaac Sim asset terms, downloaded and not redistributed;
- NVIDIA SimReady props from `nvidia/simready-assets`, CC BY 4.0, downloaded and not redistributed;
- textures from [ambientCG](https://ambientcg.com) and [Poly Haven](https://polyhaven.com), CC0.

## Citation

```bibtex
@article{ying2026roboescape,
  title   = {RoboEscape: Generating Verifiable Escape Rooms for Long-Horizon Robot-Use Agents},
  author  = {Ying, Kaining and Lin, Lihong and Han, Haonan and Wu, Zhiquan and He, Junyan and Xin, Chen and Wan, Guanglu and Hu, Jie and Ding, Henghui},
  journal = {arXiv preprint},
  year    = {2026}
}
```
