# <p align="center">🚀 DoU</p>

## <p align="center">Diversity over Uniformity: Rethinking Representation in Generated Image Detection</p>

<p align="center">
  Official PyTorch implementation for generated image detection.
</p>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/He_Diversity_over_Uniformity_Rethinking_Representation_in_Generated_Image_Detection_CVPR_2026_paper.pdf">
    <img src="https://img.shields.io/badge/Paper-CVPR%202026-blue?logo=adobeacrobatreader&logoColor=white" alt="Paper">
  </a>
  <a href="https://huggingface.co/Yanmou/DoU">
    <img src="https://img.shields.io/badge/🤗-Hugging%20Face-yellow" alt="Hugging Face">
  </a>
</p>



---

## 🧠 Overview

DoU revisits representation learning for generated image detection. Instead of enforcing representation uniformity, DoU promotes **cue diversity** while preserving robustness and generalization ability.

---

## 🔑 Core Components

| Component | Full Name | Description |
| --- | --- | --- |
| 🧩 CIB | Cue Information Bottleneck | A VAE-style variational bottleneck applied to multi-stage visual cues. |
| 🔄 AFCL | Adaptive Feature Correlation Learning | An inter-cue decorrelation mechanism that encourages diverse visual cues. |
| 🖼️ Multi-Stage CLIP | Multi-Stage CLIP Aggregation | Hierarchical CLIP visual features for robust generated image detection. |

---

## 🏋️ Training

### 1. Install dependencies

Run the commands from the repository root. Use a CUDA-enabled PyTorch build with a matching torchvision version. If you already have both installed, skip the first command.

```bash
python -m pip install torch torchvision
python -m pip install numpy Pillow scipy opencv-python-headless scikit-learn tqdm
python -m pip install git+https://github.com/openai/CLIP.git
```

Training starts from OpenAI CLIP ViT-L/14. The first run downloads the backbone to `~/.cache/clip/` if needed. The released DoU checkpoint is only needed for evaluating the pretrained detector.

### 2. Prepare the image lists

Keep training and validation images in separate folders. Within each split, place real images under `0_real/` and generated images under `1_fake/`.

```text
data/
  train/
    0_real/
    1_fake/
  val/
    0_real/
    1_fake/
```

```bash
python dataset/csv_maker.py --train-root data/train --val-root data/val
```

Replace the two paths with your own split directories. The script scans recursively and writes `dataset/train.csv` and `dataset/val.csv` with columns `path,label` (`0` = real, `1` = generated). Check the printed class counts. The paths are absolute, so regenerate the lists if you move the images.

### 3. Train DoU

```bash
python main.py
```

The defaults are **1 epoch**, **512 images per batch**, **500 warmup steps** and output directory `runs/DoU/`. Use a separate `--outdir` if you already have a checkpoint there.

The loader drops incomplete training batches. Reduce `--batch-size` to fit your GPU and keep at least one full batch. For a short check with at least four training images, disable warmup and mixed precision. This avoids a zero learning rate on the first step and skipped updates while the gradient scaler adjusts.

```bash
python main.py --epochs 1 --batch-size 4 --warmup-steps 0 --disable-amp --outdir runs/small
```

Each epoch produces validation metrics. The output directory contains `best.pth` (highest validation accuracy), `last.pth` (latest training state) and `log.json` (one JSON record per line).

To resume the example through epoch 2, keep the same data and output directory. `--epochs` specifies the total number of epochs.

```bash
python main.py --epochs 2 --batch-size 4 --warmup-steps 0 --disable-amp --outdir runs/small --resume
```

Use `--train-csv` and `--val-csv` for custom lists. Run `python main.py --help` for all flags. [TrainCfg](utils/options.py) defines the learning rates, loss weights and other training settings.

---

## 📁 Evaluation Data Format

Each test dataset uses the same real/fake folder structure.

```text
test_root/
  progan/
    0_real/
    1_fake/
  stylegan/
    0_real/
    1_fake/
```

Label meaning:

| Folder | Class |
| --- | --- |
| `0_real` | Real |
| `1_fake` | Generated / Fake |

---

## 🏆 Pretrained Weights

Download the released pretrained weights before running evaluation.

| Source | Link | Access Code / Notes |
| --- | --- |---------------------|
| 百度网盘 | [Download](https://pan.baidu.com/s/1tXBYHT2C2ixOoTBd0taPWA?pwd=8pkh) | 提取码: `8pkh`         |
| Google Drive | [Download](https://drive.google.com/file/d/1S8g99k-42NjulNGcGHxnm1xZuUWwvm9k/view?usp=drive_link) | \                   |

After downloading, place the checkpoint under `runs/DoU/`:

```text
runs/
  DoU/
    best.pth
```

Then use `--ckpt runs/DoU/best.pth` when running evaluation.

---

## ⚡ Evaluation

### ✅ Main Command

Use the released checkpoint or pass the path to your own `best.pth` with `--ckpt`.

```bash
python test.py \
  --data-root  xxx\
  --ckpt runs/DoU/best.pth \
  --output result.xlsx \
  --batch-size 256
```

---

### 🔧 Optional Evaluation Commands

The commands below are alternative or advanced evaluation usages. You do **not** need to run all of them.

#### Evaluate selected datasets only

```bash
python test.py \
  --data-root xxx \
  --datasets progan stylegan biggan \
  --ckpt runs/DoU/best.pth \
  --output result.xlsx
```

#### Run evaluation on CPU

```bash
python test.py \
  --data-root xxx \
  --ckpt runs/DoU/best.pth \
  --device cpu
```

#### Skip missing dataset folders

```bash
python test.py \
  --data-root xxx \
  --ckpt runs/DoU/best.pth \
  --skip-missing
```

---


## 📚 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{he2026diversity,
  title={Diversity over uniformity: Rethinking representation in generated image detection},
  author={He, Qinghui and Zhang, Haifeng and Qin, Qiao and Liu, Bo and Bi, Xiuli and Xiao, Bin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={40407--40417},
  year={2026}
}
```
