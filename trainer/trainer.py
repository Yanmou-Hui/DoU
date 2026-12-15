import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from dataset.dataset import ImageDataset
from utils.utils import set_seed, cosine_warmup_scheduler, freeze_model_except_prompts, gather_trainable_params
from utils.loss import kl_normal, pairwise_linear_hsic, compute_cue_removal_consistency
from utils.options import TrainCfg


class Trainer:
    """Train and validate DoU, saving checkpoints after each epoch."""

    def __init__(self,
                 model,
                 train_csv: str,
                 val_csv: str,
                 cfg: TrainCfg):

        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)

        # Data
        self.train_set = ImageDataset(train_csv, is_train=True, opt=cfg)
        self.val_set = ImageDataset(val_csv)
        if len(self.train_set) < cfg.batch_size:
            raise ValueError(
                f"{train_csv} has {len(self.train_set)} images, fewer than one full "
                f"batch of {cfg.batch_size}. Check the CSV or reduce --batch-size."
            )
        if not len(self.val_set):
            raise ValueError(f"{val_csv} contains no validation images.")
        self.train_loader = DataLoader(self.train_set, batch_size=cfg.batch_size,
                                       shuffle=True, num_workers=cfg.workers,
                                       pin_memory=True, drop_last=True)
        self.val_loader = DataLoader(self.val_set, batch_size=cfg.batch_size,
                                     shuffle=False, num_workers=cfg.workers,
                                     pin_memory=True)

        # Optimizer
        freeze_model_except_prompts(self.model, cfg)
        params = gather_trainable_params(self.model, cfg)
        self.optimizer = torch.optim.AdamW(params)

        # Print parameter groups for checking
        for i, g in enumerate(params):
            n_params = sum(p.numel() for p in g["params"])
            print(f"Group {i}: {n_params} params, lr={g['lr']}, wd={g['weight_decay']}")

        # Scheduler (updated per step)
        total_steps = cfg.epochs * max(1, len(self.train_loader)) // max(1, cfg.grad_accum_steps)
        self.scheduler = cosine_warmup_scheduler(self.optimizer, cfg.lr, cfg.warmup_steps, total_steps)

        # AMP
        self.scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)

        # Others
        self.ce = nn.CrossEntropyLoss()
        os.makedirs(cfg.outdir, exist_ok=True)
        self.best_ckpt = os.path.join(cfg.outdir, "best.pth")
        self.last_ckpt = os.path.join(cfg.outdir, "last.pth")
        self.log_path = os.path.join(cfg.outdir, "log.json")

    def train_one_epoch(self, epoch: int, global_step: int) -> int:
        self.model.train()
        cfg = self.cfg
        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch}")
        running = {"loss": 0.0, "acc": 0.0}
        accum = 0

        for it, batch in enumerate(pbar):
            imgs, y = batch
            imgs = imgs.to(self.device)
            y = y.to(self.device)

            with torch.amp.autocast('cuda', enabled=cfg.amp):
                logits, (mu, logvar), image_features, text_features, z_stack = self.model(
                    imgs, return_features=True
                )  # [B, 2]

                ce_loss = self.ce(logits, y)

                # ------- Contrastive loss: reuse internal model modules to obtain features -------
                logit_scale = self.model.logit_scale.exp().clamp(1e-3, 100.0)

                # Select the positive text vector for each sample in the batch based on y
                txt_feat_pos = text_features[y]  # [B, D]

                # Build the B x B similarity matrix (image ↔ positive text of each sample)
                sim_i2t = logit_scale * (image_features @ txt_feat_pos.t())  # [B, B]
                sim_t2i = sim_i2t.t()
                labels = torch.arange(imgs.size(0), device=imgs.device)
                contrastive_loss = 0.5 * (
                        F.cross_entropy(sim_i2t, labels) +
                        F.cross_entropy(sim_t2i, labels)
                )

                # Information bottleneck
                CIB_loss = kl_normal(mu, logvar) + compute_cue_removal_consistency(
                    z_stack=z_stack,
                    alpha=self.model.alpha,
                    visual_proj=self.model.clip.visual.proj,
                    text_features=text_features,
                    logit_scale=logit_scale,
                )
            # Alpha aggregation-weight regularization to encourage a more uniform weight distribution
            alpha_norm = self.model.alpha.softmax(dim=1)
            H = alpha_norm.size(1)
            reg_alpha = ((alpha_norm.pow(2).sum(dim=1) - (1.0 / H)) ** 2).mean()

            AFCL_loss = pairwise_linear_hsic(z_stack)

            # ------- Total loss: CE + alpha * contrastive + lambda_CIB * IB + regularization + HSIC -------
            loss = (
                    ce_loss
                    + cfg.alpha * contrastive_loss
                    + cfg.lambda_CIB * CIB_loss
                    + cfg.lambda_AFCL * AFCL_loss
                    + cfg.lambda_reg * reg_alpha
            )

            self.scaler.scale(loss).backward()
            accum += 1
            if accum % cfg.grad_accum_steps == 0:
                scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                # On overflow GradScaler skips the optimizer step and lowers the scale.
                if self.scaler.get_scale() >= scale:
                    self.scheduler.step()
                    global_step += 1

            # Logging
            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == y).float().mean().item()
            running["loss"] += loss.item()
            running["acc"] += acc
            if (it + 1) % cfg.log_interval == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "loss_CSP": f"{ce_loss.item() + cfg.alpha * contrastive_loss.item():.4f}",
                    "loss_CIB": f"{cfg.lambda_CIB * CIB_loss.item():.4f}",
                    "loss_AFCL": f"{cfg.lambda_AFCL * AFCL_loss.item():.4f}",
                    "loss_reg": f"{cfg.lambda_reg * reg_alpha.item():.4f}",
                    "acc": f"{acc:.3f}",
                })
        n = len(self.train_loader)
        self._log_json({"phase": "train", "epoch": epoch, "loss": running["loss"] / n,
                        "acc": running["acc"] / n})
        return global_step

    @torch.no_grad()
    def evaluate(self, epoch: int):
        self.model.eval()
        all_y, all_pred, all_score = [], [], []
        for batch in tqdm(self.val_loader, desc="Val", ncols=100):
            imgs, y = batch
            imgs = imgs.to(self.device)
            y = y.to(self.device)

            with torch.amp.autocast('cuda', enabled=self.cfg.amp):
                logits = self.model(imgs)
                prob_fake = logits.softmax(dim=-1)[:, 1]
                pred = logits.argmax(dim=-1)
            all_y.append(y.cpu())
            all_pred.append(pred.cpu())
            all_score.append(prob_fake.cpu())

        y_true = torch.cat(all_y).numpy()
        y_pred = torch.cat(all_pred).numpy()
        y_score = torch.cat(all_score).numpy()
        acc = float(accuracy_score(y_true, y_pred))
        try:
            auroc = float(roc_auc_score(y_true, y_score))
        except Exception:
            auroc = float("nan")
        self._log_json({"phase": "val", "epoch": epoch, "acc": acc, "auroc": auroc})
        return acc, auroc

    def fit(self, resume: bool = False):
        best_metric = -1.0
        no_improve = 0
        start_epoch = 1
        global_step = 0

        if resume and os.path.isfile(self.last_ckpt):
            print(f"=> Resume from {self.last_ckpt}")
            ckpt = torch.load(self.last_ckpt, map_location="cpu")
            self.model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            self.scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            best_metric = ckpt.get("best_metric", -1.0)
            global_step = ckpt.get("global_step", 0)
            if start_epoch > self.cfg.epochs:
                raise ValueError(f"Checkpoint already finished epoch {ckpt['epoch']}. Increase --epochs.")

            # Extending a completed cosine schedule would otherwise start at the old final LR.
            for group, base_lr, schedule in zip(
                self.optimizer.param_groups, self.scheduler.base_lrs, self.scheduler.lr_lambdas
            ):
                group["lr"] = base_lr * schedule(global_step)

        for epoch in range(start_epoch, self.cfg.epochs + 1):
            previous_step = global_step
            global_step = self.train_one_epoch(epoch, global_step)
            if global_step == previous_step:
                print("Warning: no optimizer steps this epoch. For short runs, try --disable-amp.")
            acc, auroc = self.evaluate(epoch)
            metric = auroc if self.cfg.save_best_metric == "auroc" else acc

            # Save best checkpoint
            improved = metric >= best_metric
            if improved:
                best_metric = metric
                self._save_ckpt(self.best_ckpt, epoch, global_step, best_metric)
                print(f">> New best {self.cfg.save_best_metric}: {best_metric:.4f} @ epoch {epoch}")
                no_improve = 0
            else:
                no_improve += 1

            self._save_ckpt(self.last_ckpt, epoch, global_step, best_metric)

            # Early stopping
            if no_improve >= self.cfg.early_stop_patience:
                print(f">> Early stop at epoch {epoch} (no improvement for {no_improve} epochs)")
                break

        print(f"Training done. Best {self.cfg.save_best_metric}: {best_metric:.4f}")

    # ============== Internal Utilities ==============
    def _save_ckpt(self, path, epoch, global_step, best_metric):
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_metric": best_metric,
            "cfg": self.cfg.__dict__,
        }, path)

    def _log_json(self, obj: dict):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
