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

## MovingDrone Satellite Geometry Training

```bash
python -m train.train_alternating_satellite --config configs/alternating_satellite.yaml
```

Each sample contains 24 UAV frames and one GT-selected DOP crop. The frozen
satellite DINOv2-L encoder runs on the second GPU; LoGeR and the trainable
satellite modules run on the first GPU. The satellite head predicts one
relative pixel scale `rho`, a dense virtual depth map, a confidence map, and
one satellite pose relative to the first UAV camera. Its pointmap XY is fixed
by centered DOP pixels times `rho`.

Registered UAV depth and poses are projected into the DOP grid to create a
sparse valid mask and a dense-grid target. One scale is fitted jointly from
sampled UAV and satellite pointmaps, then used for both geometry losses and
satellite pose translation. The target construction uses DOP bounds; `rho`
does not receive a GSD label. Validation reports satellite pointmap and depth
RMSE, satellite-pose translation error, and UAV localization error in the DOP
coordinate system. The DOP crop itself still uses GT coverage, so these
numbers describe an oracle-crop setting.

The run keeps three evenly spaced validation windows per tile, aggregates
metrics equally by scene, and writes each validation pass to JSON. The
orthographic satellite head predicts pixel-grid depth by interpolating
learned patch-grid depth logits; this is a LoGeR adaptation rather than an
exact reproduction of Cross3R's shared point decoder. The pseudo-depth map
is sparse where the 24 UAV frames do not observe the DOP surface.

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
