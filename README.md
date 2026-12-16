# LoGeR: Long-Context Geometric Reconstruction with Hybrid Memory

> **Notice: This is a reimplementation of LoGeR; complete code and models will be released upon approval.**

LoGeR processes long video streams in chunks with a hybrid memory design to improve large-scale geometric reconstruction quality and consistency.

[**LoGeR: Long-Context Geometric Reconstruction with Hybrid Memory**](https://arxiv.org/abs/2603.03269) [*Junyi Zhang*](https://junyi42.github.io/), [*Charles Herrmann*](https://scholar.google.com/citations?user=LQvi5XAAAAAJ), [*Junhwa Hur*](https://hurjunhwa.github.io/), [*Chen Sun*](https://chensun.me/index.html), [*Ming-Hsuan Yang*](https://faculty.ucmerced.edu/mhyang/), [*Forrester Cole*](https://scholar.google.com/citations?user=xZRRr-IAAAAJ&hl), [*Trevor Darrell*](https://people.eecs.berkeley.edu/~trevor/), [*Deqing Sun*](https://deqings.github.io/)
| [**[Project Webpage]**](https://LoGeR-project.github.io/) | [**[arXiv]**](https://arxiv.org/abs/2603.03269)

<p align="center">
  <img src="https://loger-project.github.io/figs/fig1_teaser.png" alt="LoGeR Teaser" width="100%">
</p>

## Installation

```bash
git clone https://github.com/junyi42/LoGeR
cd LoGeR
conda create -n loger python=3.11 cmake=3.14.0
conda activate loger
pip install -r requirements.txt
```

## Checkpoint Download

Checkpoints are hosted on [Hugging Face](https://huggingface.co/Junyi42/LoGeR):


Please place files as:
- `ckpts/LoGeR/latest.pt`
- `ckpts/LoGeR_star/latest.pt`

Example commands:

```bash
wget -O ckpts/LoGeR/latest.pt "https://huggingface.co/Junyi42/LoGeR/resolve/main/LoGeR/latest.pt?download=true"
wget -O ckpts/LoGeR_star/latest.pt "https://huggingface.co/Junyi42/LoGeR/resolve/main/LoGeR_star/latest.pt?download=true"
```

## Demo

For demo usage, please directly refer to:

- [`demo_run.sh`](demo_run.sh)

## Evaluation

For evaluation instructions, please refer to:

- [`eval/eval.md`](eval/eval.md)

## Satellite localization

Training jointly fine-tunes LoGeR's temporal decoder, TTT/SWA, satellite
projection/PE, nine satellite update blocks, LoopMap-style chunk fusion and
SAH from the first step. Both DINO encoders and all geometry decoders/heads
remain frozen. Cross reads UAV features without writing UAV states.

The frozen satellite DINOv2-L/14-Reg encoder samples its tile features directly
at 28 px intervals. A prepared H×W crop produces `ceil(H/28) × ceil(W/28)`
spatial tokens plus one view token. Overlapping tiles blend at common sample
locations. Fourier positions use the visible center of each cell, including
partial cells along the edges. Satellite tokens read UAV features after decoder
indices 3, 7, ..., 35. Each 512D update includes satellite self-attention,
cross attention and MLP. Across chunks, LoopMap fusion initializes the state as
`W_X S0 + W_Z S_previous + b`, initialized as `S0`. The X-VGGT-style SAH
projects all per-frame Camera tokens from the final two decoder layers and the
last two Satellite View Tokens to 512D, then uses a shared Transformer Refine4
readout to predict gravity, yaw, scale and XY translation.

Training uses 48-frame rollouts with a window/overlap curriculum from 12/3
to 4/1. Frozen UAV DINO processes each unique frame once in batches of eight.
The satellite state and native TTT/SWA history persist within a rollout.

The default objective is `L_native + 0.5 * L_geographic`. Native geometry uses
full-resolution local and global pointmaps and relative poses. Only its shared
weighted median scale fit uses a stride-4 grid during training. Geographic
alignment uses the first predicted camera and first-view median distance as a
fixed reference. Projection inputs are detached. Each of four refinements
aligns the full observed prefix, assigning overlaps to the later window.
Training uses one random stride-4 grid per sequence for geographic points
and retains every camera. XY camera, XY point and XYZ point weights are
1, 1 and 0.2. SAH updates center-relative XY in units of 512 pixels.

On 24 GB GPUs, `offload_chunk_state` checkpoints window decoding and stages
recurrent tensors and AdamW moments in host memory. This preserves gradients
through all windows at the cost of recomputation and CPU/GPU transfers.

Validation uses the fixed configured window and overlap, all points, a dense
scale fit and the last refinement of each prefix. Its loss differs from the
training objective. Every 100 steps a quick pass evaluates four sequences.
Every 500 steps the full 24-sequence pass replaces the quick pass, reuses
correct-map results for the four paired map ablations and saves a checkpoint.
Only full validation selects the best checkpoint. Every 2,000 steps an
additional sequence is evaluated at 128 and 256 frames. The default
`footprint` protocol uses a GT-guided crop. Use `--satellite-mode full`
for full-tile localization. Logs and rollout JSON are under the output directory.

Configure checkpoint and data paths in
[configs/satellite_cross_sah.yaml](/home/right/LoGeR/configs/satellite_cross_sah.yaml).
Training uses the same torchrun/DDP layout as local Terra3R: one process per GPU,
one sequence per process, default two GPUs (global batch size 2). Each rank has
its own sequence state, data sampler and RNG. Gradients and training metrics are
synchronized; rank 0 validates and saves checkpoints. The entry points are:

```bash
bash train/run.sh --smoke-steps 3
bash train/run.sh
python -m train.validation --config configs/satellite_cross_sah.yaml --checkpoint runs/satellite_cross_sah_native_b/best.pt --max-windows 24
```

## Citation

If you find our work useful, please cite:

```bibtex
@article{zhang2026loger,
  title={LoGeR: Long-Context Geometric Reconstruction with Hybrid Memory},
  author={Zhang, Junyi and Herrmann, Charles and Hur, Junhwa and Sun, Chen and Yang, Ming-Hsuan and Cole, Forrester and Darrell, Trevor and Sun, Deqing},
  journal={arXiv preprint arXiv:2603.03269},
  year={2026}
}
```

## Acknowledgments
Our code is based on [Pi3](https://github.com/yyfz/Pi3) and [LaCT](https://github.com/a1600012888/LaCT), our camera pose estimation evaluation script is based on [TTT3R](https://github.com/Inception3D/TTT3R) & [VBR](https://github.com/rvp-group/vbr-slam-benchmark), and our visualization code is based on [Viser](https://github.com/nerfstudio-project/viser). We thank the authors for their excellent work!
