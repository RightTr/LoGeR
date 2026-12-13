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

LoGeR is initialized from its pretrained checkpoint. All 36 decoder blocks
fine-tune their frame/global attention and attention input normalization (`attn`,
`norm1`); DINO encoders, decoder MLPs, TTT/SWA and prediction heads remain frozen.
The satellite projection/PE, two Cross blocks and MLP SAH start from fresh
initialization. Base-checkpoint satellite weights are excluded. Cross remains
read-only in the forward pass, while gradients reach the selected LoGeR attention.

Satellite features are computed on demand by a frozen DINOv2-L/14-Reg encoder,
pooled to 16×16 tokens, receive
Terra3R-style Fourier position embeddings, and read UAV features after decoder
indices 10 and 26 (after native TTT/SWA). One MLP predicts gravity, yaw, scale and
XY translation from the satellite view token and mean spatial tokens.

Following local Terra3R, prediction and GT use their first camera origin and
median first-view point distance as a differentiable canonical gauge, shared
across all recurrent windows of a sequence. Geometry
supervision compares canonical 3D points/cameras in their first-camera orientation,
canonical log-depth, and relative rotations. Point distance uses Terra3R's log-norm
and per-view 95% trimming. Absolute GT stays outside network inputs. Geographic
camera XY, dense point XY and point 3D supervision retain fixed 512-pixel units;
3D height is relative to the first camera and converted with DOP GSD.

The final recurrent satellite state produces one alignment for the entire trajectory.
All chunks are projected with that final alignment; overlap frames are assigned to
the later chunk and geographic losses are weighted by valid frame/pixel counts.
Validation traces report both each chunk’s online alignment and final alignment.

The objective is `L = 1.0 * L_canonical_geometry + 0.2 * L_geographic`; geographic
camera/point-XY/point-3D weights are all 1. Frame/global attention use `1e-5`, while
fresh satellite PE/Cross/SAH use `1e-4`, with warmup/cosine decay. Geometry outputs
can change during fine-tuning; the satellite branch still never writes UAV states.

Satellite tokens are initialized once per sequence and carried through every window,
with gradients across the entire rollout. A fresh sequence resets satellite state;
native geometry merging and TTT/SWA history keep their original behavior. Cross
activation checkpointing reduces training memory without truncating state gradients.

Training draws 18 frames per sample, mixing consecutive, interval and
chronologically irregular frames, with sequence-consistent color jitter. Following
LoGeR's curriculum, chunk/overlap sizes decrease from 12/3 to 4/1. Satellite crops
follow local Terra3R's 2–98% depth footprint, 8-patch crop jitter and 0.5–1.0 resize;
the pixel-center affine and GSD are updated together. RGB, depth and pose pairing,
map loading and augmentations run inside the dataset loader; no
preparation script or feature cache is required. Optional `data_root` remaps split
paths to `<data_root>/<scene>/<tile>`. Inputs use the configured format directly,
without extra shape/path checks, resume compatibility checks or silent error recovery.

Validation uses fixed chronological sequences, deterministic crops, and samples
across the complete split. It records geographic/geometry metrics, per-window
alignment/state traces and correct/wrong/shuffled-map comparisons. `footprint`
validation uses a **GT-guided map ROI**, as in Terra3R; use `--satellite-mode full`
for full-tile localization. Training writes `train.log`, atomic `status.json`,
`val/rollout_*.json`, and resumable `latest.pt`/`best.pt` (all trainable attention and satellite parameters, optimizer,
scheduler, per-rank RNG, epoch and sampler offset). Logs include throughput, timings, learning
rate, gradient norm, Cross gates, state RMS, process RAM/swap and GPU memory.

Configure checkpoint and data paths in
[configs/satellite_cross_sah.yaml](/home/right/LoGeR/configs/satellite_cross_sah.yaml).
Training uses the same torchrun/DDP layout as local Terra3R: one process per GPU,
one sequence per process, default two GPUs (global batch size 2). Each rank has
its own sequence state, data sampler and RNG. Gradients and training metrics are
synchronized; rank 0 validates and saves checkpoints. The entry points are:

```bash
bash train/run.sh --smoke-steps 3
bash train/run.sh
bash train/run.sh --resume runs/satellite_cross_sah_joint/latest.pt
python -m train.validation --config configs/satellite_cross_sah.yaml --checkpoint runs/satellite_cross_sah_joint/best.pt --max-windows 24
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
