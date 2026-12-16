import argparse
from pathlib import Path

from utils.options import TrainCfg


def main():
    parser = argparse.ArgumentParser(
        description="Train DoU with OpenAI CLIP ViT-L/14.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train-csv", default="dataset/train.csv", help="Training image list")
    parser.add_argument("--val-csv", default="dataset/val.csv", help="Validation image list")
    parser.add_argument("--epochs", type=int, default=TrainCfg.epochs, help="Total number of epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="Images per batch")
    parser.add_argument("--warmup-steps", type=int, default=TrainCfg.warmup_steps, help="Learning rate warmup steps")
    parser.add_argument("--disable-amp", action="store_true", help="Train in full precision")
    parser.add_argument("--outdir", default="runs/DoU", help="Checkpoint and log directory")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pth in the output directory")
    args = parser.parse_args()

    if args.batch_size < 1 or args.epochs < 1 or args.warmup_steps < 0:
        parser.error("Use positive --batch-size and --epochs, and nonnegative --warmup-steps.")
    for path in (args.train_csv, args.val_csv):
        if not Path(path).is_file():
            parser.error(f"Missing {path}. Generate the CSV files with dataset/csv_maker.py first.")
    if args.resume and not (Path(args.outdir) / "last.pth").is_file():
        parser.error(f"Missing last.pth in {args.outdir}. Check --outdir or omit --resume.")

    import torch

    from models.dou import DoUNet, load_clip_to_cpu
    from trainer.trainer import Trainer
    from utils.utils import set_seed

    cfg = TrainCfg(
        method="DoU",
        classnames=("real", "generated"),
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        amp=torch.cuda.is_available() and not args.disable_amp,
        learn_logit_scale=False,
        outdir=args.outdir,
    )

    # Seed before initializing model parameters; Trainer also seeds training.
    set_seed(cfg.seed)
    clip_model = load_clip_to_cpu(cfg)
    if not cfg.amp:
        clip_model.float()
    model = DoUNet(cfg, clip_model)

    trainer = Trainer(model, args.train_csv, args.val_csv, cfg)
    trainer.fit(resume=args.resume)


if __name__ == "__main__":
    main()
