# Vision Transformer (ViT)

A PyTorch implementation of the Vision Transformer (ViT) from the paper [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929).

## Project Structure

```
vision-transformer-vit/
│
├── data/               # Dataset directory (train/ and val/ subdirs expected)
├── models/             # Saved model checkpoints
├── src/
│   ├── model.py        # ViT architecture
│   ├── train.py        # Training loop
│   └── inference.py    # Single-image inference
│
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

Organize your dataset under `data/` following ImageFolder format:

```
data/
├── train/
│   ├── class_a/
│   └── class_b/
└── val/
    ├── class_a/
    └── class_b/
```

Then run:

```bash
python src/train.py --data_dir data --model_dir models --epochs 30 --batch_size 64
```

### Training arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data` | Path to dataset root |
| `--model_dir` | `models` | Directory to save checkpoints |
| `--image_size` | `224` | Input image resolution |
| `--batch_size` | `64` | Batch size |
| `--epochs` | `30` | Number of training epochs |
| `--lr` | `1e-3` | Learning rate |
| `--weight_decay` | `0.05` | AdamW weight decay |
| `--num_workers` | `4` | DataLoader workers |

## Inference

```bash
python src/inference.py \
    --image path/to/image.jpg \
    --checkpoint models/best_model.pth \
    --num_classes 1000 \
    --top_k 5
```

Optionally provide a JSON file mapping class indices to names:

```bash
python src/inference.py \
    --image path/to/image.jpg \
    --checkpoint models/best_model.pth \
    --class_names data/class_names.json \
    --top_k 5
```

## Model Variants

| Model | Layers | Hidden dim | Heads | Params |
|---|---|---|---|---|
| ViT-Base/16 | 12 | 768 | 12 | ~86M |
| ViT-Large/16 | 24 | 1024 | 16 | ~307M |

Both variants are available in `src/model.py` via `vit_base_patch16_224()` and `vit_large_patch16_224()`.

## References

- Dosovitskiy et al. (2020) — [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
