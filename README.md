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

## MovingDrone Satellite Attention Training

Train the current UAV and satellite joint attention model with:

```bash
python -m train.train_alternating_satellite --config configs/alternating_satellite.yaml
```

Each training sample contains 24 consecutive UAV frames. Their GT visible area
selects one fixed DOP crop; the frozen DINOv2-L encoder runs once before the
single LoGeR forward call. LoGeR then processes the sequence in six-frame
windows with two-frame overlap, resetting Satellite hidden tokens from the
same crop for each window while retaining its own TTT/SWA state. `dop_year`
may select an available year; when null, the latest year in `meta.json` is used.
Training windows start every eight frames and are sampled with equal weight
per scene and then per tile. Validation uses three evenly spaced 24-frame
windows from each of the nine held-out tiles, with each of the five scenes
weighted equally in the reported mean. `validation_windows.json` records the
fixed selection; each validation pass writes per-window, per-tile, and
per-scene depth, trajectory, pointmap, and geometry-loss metrics.
Depth and pointmap errors use the sequence scale estimated from GT depth;
trajectory ATE uses per-window Sim(3) alignment to GT camera centers.
The crop side is capped at 1036 pixels without resizing; DINOv2-L runs on the
second GPU, while LoGeR trains on the first with CPU activation offload.
Each train and validation sample is recorded in `crop_records.jsonl`, including
the DOP year, file, original size and bounds, 24-frame GT coverage, crop box,
coverage-to-crop ratios, fraction of sampled GT points inside the crop, and
crop-to-DOP ratios. Validation uses a **GT Oracle Crop** selected from all 24
frames; its results therefore assume known GT coverage for crop selection.
Satellite context is fused across layers and injected before the original point
and camera decoders. Learned attention pooling over dynamic Satellite tokens is
a LoGeR adaptation of the Cross3R paper's broadcast injection.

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
