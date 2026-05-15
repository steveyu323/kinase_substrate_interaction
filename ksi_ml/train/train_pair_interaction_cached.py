#!/usr/bin/env python3
"""
Cached trainer for kinase–substrate interaction.

Supports:
- Exp1 (no cross-attn): uses cached pooled embeddings:
    cache_root/<run_name>/kinase_emb.pt
    cache_root/<run_name>/substrate_emb.pt
- Exp2 (cross-attn): uses cached token embeddings + masks:
    cache_root/<run_name>/kinase_tok.pt
    cache_root/<run_name>/substrate_tok.pt

Split files (both modes):
    train.pt / val.pt / test.pt / (optional) test2.pt
Each split contains: {"kin_idx": (M,), "sub_idx": (M,), "y": (M,)}

Usage:
  python train_pair_interaction_cached.py --config configs/exp2_esmc_frozen_xattn.yml --cache_root cache_v1
"""

from __future__ import annotations
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


# ----------------------------
# metrics (same shape/keys as original)
# ----------------------------
def safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0

def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    ks: Tuple[int, ...] = (50, 100, 200),
) -> Dict[str, float]:
    y_true = y_true.astype(np.int32)
    y_prob = y_prob.astype(np.float64)

    y_pred = (y_prob >= threshold).astype(np.int32)
    cc = confusion_counts(y_true, y_pred)
    tp, tn, fp, fn = cc["tp"], cc["tn"], cc["fp"], cc["fn"]

    acc = safe_div(tp + tn, tp + tn + fp + fn)
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec) if (prec + rec) > 0 else 0.0
    spec = safe_div(tn, tn + fp)
    bal_acc = 0.5 * (rec + spec)

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = safe_div((tp * tn - fp * fn), denom) if denom > 0 else 0.0

    eps = 1e-12
    p = np.clip(y_prob, eps, 1 - eps)
    logloss = float(-(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)).mean())
    brier = float(((y_prob - y_true) ** 2).mean())

    # compute AUROC/AUPRC independently (so AUROC failure doesn't nuke AUPRC)
    auroc = np.nan
    auprc = np.nan
    try:
        from sklearn.metrics import roc_auc_score
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        pass
    try:
        from sklearn.metrics import average_precision_score
        auprc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pass

    order = np.argsort(-y_prob)
    total_pos = int(y_true.sum())
    out: Dict[str, float] = {}
    for K in ks:
        K_eff = min(K, len(y_true))
        top = order[:K_eff]
        tp_k = int(y_true[top].sum())
        out[f"precision@{K}"] = safe_div(tp_k, K_eff)
        out[f"recall@{K}"] = safe_div(tp_k, total_pos) if total_pos > 0 else 0.0

    out.update({
        "threshold": float(threshold),
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "balanced_acc": bal_acc,
        "mcc": mcc,
        "logloss": logloss,
        "brier": brier,
        "auroc": float(auroc) if auroc == auroc else np.nan,
        "auprc": float(auprc) if auprc == auprc else np.nan,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    })
    return out

def choose_threshold_on_val(y_true: np.ndarray, y_prob: np.ndarray, policy: str) -> float:
    if policy == "fixed_0.5":
        return 0.5
    probs = np.unique(y_prob)
    if len(probs) > 2000:
        probs = np.quantile(y_prob, np.linspace(0.0, 1.0, 2000))
        probs = np.unique(probs)

    best_t, best = 0.5, -1e9
    for t in probs:
        m = compute_metrics(y_true, y_prob, threshold=float(t), ks=())
        score = m["mcc"] if policy == "val_max_mcc" else m["f1"]
        if score > best:
            best = score
            best_t = float(t)
    return best_t


# ----------------------------
# config
# ----------------------------
@dataclass
class Config:
    # data
    train_csv: str
    val_csv: str
    test_csv: str
    test2_csv: Optional[str] = None

    # run/logging
    run_name: str = "run"
    out_dir: str = "./runs"

    # model
    backbone: str = "esmc_large"
    freeze_backbone: bool = True

    use_cross_attn: bool = False
    xattn_layers: int = 1
    xattn_heads: int = 8

    use_egnn: bool = False  # cached trainer does not support EGNN mode

    kinase_max_len: int = 384
    substrate_max_len: int = 32

    # training
    epochs: int = 20
    batch_size: int = 128
    grad_accum: int = 1
    num_workers: int = 4

    lr_backbone: float = 0.0
    lr_head: float = 1e-3
    weight_decay: Any = 0.0
    warmup_ratio: float = 0.0
    max_grad_norm: float = 0.0
    dropout: float = 0.1
    bf16: bool = True

    use_pos_weight: bool = True

    # scheduler (ReduceLROnPlateau)
    scheduler_type: str = "plateau"     # plateau | none
    plateau_monitor: str = "val_loss"   # val_loss | val_auprc | val_mcc | val_f1
    plateau_mode: str = "min"           # min for loss, max for metrics
    plateau_factor: float = 0.5
    plateau_patience: int = 2
    plateau_threshold: float = 0.0
    plateau_threshold_mode: str = "rel" # rel | abs
    plateau_cooldown: int = 0
    plateau_min_lr: float = 1e-6
    # eval
    threshold_policy: str = "val_max_mcc"
    ks: Tuple[int, ...] = (50, 100, 200)
    early_stop_metric: str = "auprc"
    patience: int = 3
    test_on_val_improve: bool = True

def dict_to_config(d: Dict[str, Any]) -> Config:
    d = dict(d)
    # allow ks as list in YAML
    if "ks" in d and isinstance(d["ks"], list):
        d["ks"] = tuple(int(x) for x in d["ks"])

    # allow nested scheduler block (same as train_pair_interaction.py)
    sch = d.pop("scheduler", None)
    if sch is not None and isinstance(sch, dict):
        d["scheduler_type"] = sch.get("type", d.get("scheduler_type", "plateau"))
        d["plateau_monitor"] = sch.get("monitor", d.get("plateau_monitor", "val_loss"))
        d["plateau_mode"] = sch.get("mode", d.get("plateau_mode", "min"))
        d["plateau_factor"] = float(sch.get("factor", d.get("plateau_factor", 0.5)))
        d["plateau_patience"] = int(sch.get("patience", d.get("plateau_patience", 2)))
        d["plateau_threshold"] = float(sch.get("threshold", d.get("plateau_threshold", 0.0)))
        d["plateau_threshold_mode"] = sch.get("threshold_mode", d.get("plateau_threshold_mode", "rel"))
        d["plateau_cooldown"] = int(sch.get("cooldown", d.get("plateau_cooldown", 0)))
        d["plateau_min_lr"] = float(sch.get("min_lr", d.get("plateau_min_lr", 1e-6)))

    return Config(**d)

def parse_weight_decay(wd_any: Any) -> float:
    if wd_any is None:
        return 0.0
    if isinstance(wd_any, str) and wd_any.strip().lower() in ("none", "null", "na", ""):
        return 0.0
    return float(wd_any)


# ----------------------------
# cached datasets
# ----------------------------
class CachedPairDataset(Dataset):
    def __init__(self, split_pt: Path):
        pack = torch.load(split_pt, map_location="cpu")
        self.kin_idx = pack["kin_idx"].long()
        self.sub_idx = pack["sub_idx"].long()
        self.y = pack["y"].float()

    def __len__(self) -> int:
        return int(self.y.numel())

    def __getitem__(self, i: int):
        return int(self.kin_idx[i]), int(self.sub_idx[i]), float(self.y[i])

def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int):
    def collate(batch):
        ki, si, y = zip(*batch)
        return (
            torch.tensor(ki, dtype=torch.long),
            torch.tensor(si, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )


# ----------------------------
# model (cached)
# ----------------------------
def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # x: (B,T,D), mask: (B,T) bool
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, q_mask: torch.Tensor, k_mask: torch.Tensor):
        # q_mask unused by torch MHA; kept for parity
        key_pad = ~k_mask
        out, _ = self.attn(q, k, k, key_padding_mask=key_pad, need_weights=False)
        return self.ln(q + self.drop(out))

class PairHead(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, pk: torch.Tensor, ps: torch.Tensor):
        z = torch.cat([pk, ps, (pk - ps).abs(), pk * ps], dim=-1)
        return self.mlp(z).squeeze(-1)

class CachedInteractionModel(nn.Module):
    """
    If use_cross_attn == False:
        uses pooled buffers: kin_emb (Nk,D), sub_emb (Ns,D)
    If use_cross_attn == True:
        uses token buffers: kin_tok (Nk,Lk,D), kin_mask (Nk,Lk), sub_tok (Ns,Ls,D), sub_mask (Ns,Ls)
    """
    def __init__(
        self,
        *,
        use_cross_attn: bool,
        dim: int,
        dropout: float,
        xattn_layers: int,
        xattn_heads: int,
        kin_emb: Optional[torch.Tensor] = None,
        sub_emb: Optional[torch.Tensor] = None,
        kin_tok: Optional[torch.Tensor] = None,
        kin_mask: Optional[torch.Tensor] = None,
        sub_tok: Optional[torch.Tensor] = None,
        sub_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.use_cross_attn = bool(use_cross_attn)

        if not self.use_cross_attn:
            assert kin_emb is not None and sub_emb is not None
            self.register_buffer("kin_emb", kin_emb)  # (Nk,D)
            self.register_buffer("sub_emb", sub_emb)  # (Ns,D)
            self.head = PairHead(dim, dropout)
            self.xattn = None
        else:
            assert kin_tok is not None and kin_mask is not None and sub_tok is not None and sub_mask is not None
            self.register_buffer("kin_tok", kin_tok)    # (Nk,Lk,D)
            self.register_buffer("kin_mask", kin_mask)  # (Nk,Lk) bool
            self.register_buffer("sub_tok", sub_tok)    # (Ns,Ls,D)
            self.register_buffer("sub_mask", sub_mask)  # (Ns,Ls) bool

            self.xattn = nn.ModuleList([
                CrossAttentionBlock(dim, xattn_heads, dropout)
                for _ in range(int(xattn_layers))
            ])
            self.head = PairHead(dim, dropout)

    def forward(self, kin_idx: torch.Tensor, sub_idx: torch.Tensor) -> torch.Tensor:
        if not self.use_cross_attn:
            pk = self.kin_emb.index_select(0, kin_idx)
            ps = self.sub_emb.index_select(0, sub_idx)
            return self.head(pk, ps)

        hk = self.kin_tok.index_select(0, kin_idx)      # (B,Lk,D)
        mk = self.kin_mask.index_select(0, kin_idx)     # (B,Lk)
        hs = self.sub_tok.index_select(0, sub_idx)      # (B,Ls,D)
        ms = self.sub_mask.index_select(0, sub_idx)     # (B,Ls)

        qs = hs
        for blk in self.xattn:
            qs = blk(qs, hk, ms, mk)

        ps = masked_mean_pool(qs, ms)
        pk = masked_mean_pool(hk, mk)
        return self.head(pk, ps)


@torch.no_grad()
def run_eval(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool):
    model.eval()
    ys, ps = [], []
    loss_sum, n = 0.0, 0
    for ki, si, y in loader:
        ki = ki.to(device)
        si = si.to(device)
        y = y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(ki, si)
            loss = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        loss_sum += float(loss.item())
        n += int(y.numel())
        ys.append(y.detach().float().cpu().numpy())
        ps.append(torch.sigmoid(logits).detach().float().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(1, n)





def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache_root", default="cache_embeddings")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config, "r"))
    cfg = dict_to_config(raw)

    if cfg.use_egnn:
        raise ValueError("Cached trainer currently supports only use_egnn=false (token cache does not include coords).")
    if not cfg.freeze_backbone:
        raise ValueError("Cached trainer assumes freeze_backbone=true (backbone outputs are precomputed).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and bool(cfg.bf16)

    cache_dir = Path(args.cache_root) / cfg.run_name
    if not cache_dir.exists():
        raise FileNotFoundError(f"cache_dir not found: {cache_dir}")

    # loaders
    train_loader = make_loader(CachedPairDataset(cache_dir / "train.pt"), cfg.batch_size, True, cfg.num_workers)
    val_loader   = make_loader(CachedPairDataset(cache_dir / "val.pt"),   cfg.batch_size, False, cfg.num_workers)
    test_loader  = make_loader(CachedPairDataset(cache_dir / "test.pt"),  cfg.batch_size, False, cfg.num_workers)
    test2_path = cache_dir / "test2.pt"
    test2_loader = make_loader(CachedPairDataset(test2_path), cfg.batch_size, False, cfg.num_workers) if test2_path.exists() else None

    # load cached representations
    if cfg.use_cross_attn:
        kin_pack = torch.load(cache_dir / "kinase_tok.pt", map_location="cpu")
        sub_pack = torch.load(cache_dir / "substrate_tok.pt", map_location="cpu")

        kin_tok = kin_pack["tok"].to(torch.float32)
        kin_mask = kin_pack["mask"].to(torch.bool)
        sub_tok = sub_pack["tok"].to(torch.float32)
        sub_mask = sub_pack["mask"].to(torch.bool)
        dim = int(kin_tok.shape[-1])

        model = CachedInteractionModel(
            use_cross_attn=True,
            dim=dim,
            dropout=cfg.dropout,
            xattn_layers=cfg.xattn_layers,
            xattn_heads=cfg.xattn_heads,
            kin_tok=kin_tok.to(device),
            kin_mask=kin_mask.to(device),
            sub_tok=sub_tok.to(device),
            sub_mask=sub_mask.to(device),
        ).to(device)
    else:
        kin_pack = torch.load(cache_dir / "kinase_emb.pt", map_location="cpu")
        sub_pack = torch.load(cache_dir / "substrate_emb.pt", map_location="cpu")

        kin_emb = kin_pack["emb"].to(torch.float32)
        sub_emb = sub_pack["emb"].to(torch.float32)
        dim = int(kin_emb.shape[-1])

        model = CachedInteractionModel(
            use_cross_attn=False,
            dim=dim,
            dropout=cfg.dropout,
            xattn_layers=0,
            xattn_heads=0,
            kin_emb=kin_emb.to(device),
            sub_emb=sub_emb.to(device),
        ).to(device)

    # pos_weight from TRAIN only
    pos_weight = None
    if cfg.use_pos_weight:
        ytr = torch.load(cache_dir / "train.pt", map_location="cpu")["y"].float().numpy()
        n_pos = float((ytr == 1).sum())
        n_neg = float((ytr == 0).sum())
        if n_pos > 0:
            pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], device=device)

    # optimizer (match train_pair_interaction.py): SGD + momentum + Nesterov
    # cached trainer only has a single param group (backbone is frozen in the cache)
    wd = parse_weight_decay(cfg.weight_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr_head), weight_decay=wd)

    
    # opt = torch.optim.SGD(model.parameters(), lr=float(cfg.lr_head), momentum=0.9, nesterov=True)

    # scheduler: ReduceLROnPlateau (epoch-level, after validation) — same as train_pair_interaction.py
    sched = None
    if cfg.scheduler_type in (None, "none", "NONE", "None"):
        sched = None
    elif cfg.scheduler_type == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode=str(cfg.plateau_mode),
            factor=float(cfg.plateau_factor),
            patience=int(cfg.plateau_patience),
            threshold=float(cfg.plateau_threshold),
            threshold_mode=str(cfg.plateau_threshold_mode),
            cooldown=int(cfg.plateau_cooldown),
            min_lr=float(cfg.plateau_min_lr),
        )
    else:
        raise ValueError(f"Unknown scheduler_type: {cfg.scheduler_type}")

    out_dir = Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(log_dir=str(out_dir / ("tb_cached_xattn" if cfg.use_cross_attn else "tb_cached")))

    best_val = -1e9
    bad_epochs = 0
    global_step = 0
    metrics_path = out_dir / ("metrics_cached_xattn.csv" if cfg.use_cross_attn else "metrics_cached.csv")

    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        opt.zero_grad(set_to_none=True)

        running_loss, n_seen = 0.0, 0

        for step, (ki, si, y) in enumerate(pbar, start=1):
            ki = ki.to(device)
            si = si.to(device)
            y = y.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(ki, si)
                loss = F.binary_cross_entropy_with_logits(
                    logits, y,
                    pos_weight=pos_weight if pos_weight is not None else None,
                    reduction="mean"
                )
                loss = loss / max(1, int(cfg.grad_accum))

            loss.backward()
            running_loss += float(loss.item()) * y.numel() * max(1, int(cfg.grad_accum))
            n_seen += int(y.numel())

            if step % int(cfg.grad_accum) == 0:
                if cfg.max_grad_norm and float(cfg.max_grad_norm) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm))

                opt.step()
                opt.zero_grad(set_to_none=True)


                global_step += 1

                # step-level logging
                for gi, pg in enumerate(opt.param_groups):
                    tb.add_scalar(f"train/lr_group{gi}", pg["lr"], global_step)
                tb.add_scalar("train/loss_step", float(loss.item()) * max(1, int(cfg.grad_accum)), global_step)

            pbar.set_postfix(loss=float(loss.item()) * max(1, int(cfg.grad_accum)))

        train_loss = running_loss / max(1, n_seen)

        # val
        yv, pv, val_loss = run_eval(model, val_loader, device=device, amp_enabled=amp_enabled)
        thr = choose_threshold_on_val(yv, pv, policy=cfg.threshold_policy)
        val_metrics = compute_metrics(yv, pv, threshold=thr, ks=cfg.ks)
        val_metrics["loss"] = float(val_loss)
        val_metrics["train_loss"] = float(train_loss)

        # step ReduceLROnPlateau scheduler once per epoch (after validation) — same as train_pair_interaction.py
        if sched is not None:
            if cfg.plateau_monitor == "val_loss":
                monitor_value = float(val_loss)
            elif cfg.plateau_monitor == "val_auprc":
                monitor_value = float(val_metrics.get("auprc", np.nan))
            elif cfg.plateau_monitor == "val_mcc":
                monitor_value = float(val_metrics.get("mcc", np.nan))
            elif cfg.plateau_monitor == "val_f1":
                monitor_value = float(val_metrics.get("f1", np.nan))
            else:
                raise ValueError(f"Unknown plateau_monitor: {cfg.plateau_monitor}")

            # guard against NaN monitor
            if monitor_value == monitor_value:
                sched.step(monitor_value)

        key = cfg.early_stop_metric
        val_score = val_metrics.get(key, np.nan)
        improved = (val_score == val_score) and (val_score > best_val)

        # test/test2 only when val improves unless disabled
        test_metrics, test2_metrics = {}, {}
        if (not cfg.test_on_val_improve) or improved:
            yt, pt, test_loss = run_eval(model, test_loader, device=device, amp_enabled=amp_enabled)
            test_metrics = compute_metrics(yt, pt, threshold=thr, ks=cfg.ks)
            test_metrics["loss"] = float(test_loss)

            if test2_loader is not None:
                y2, p2, t2_loss = run_eval(model, test2_loader, device=device, amp_enabled=amp_enabled)
                test2_metrics = compute_metrics(y2, p2, threshold=thr, ks=cfg.ks)
                test2_metrics["loss"] = float(t2_loss)

        # tensorboard: log all metrics per split (excluding confusion counts)
        tb.add_scalar("train/loss_epoch", train_loss, epoch)
        tb.add_scalar("val/loss", val_loss, epoch)

        for gi, pg in enumerate(opt.param_groups):
            tb.add_scalar(f"epoch/lr_group{gi}", pg["lr"], epoch)

        for k2, v2 in val_metrics.items():
            if isinstance(v2, (int, float)) and k2 not in ("tp", "tn", "fp", "fn"):
                tb.add_scalar(f"val/{k2}", float(v2), epoch)
        for k2, v2 in test_metrics.items():
            if isinstance(v2, (int, float)) and k2 not in ("tp", "tn", "fp", "fn"):
                tb.add_scalar(f"test/{k2}", float(v2), epoch)
        for k2, v2 in test2_metrics.items():
            if isinstance(v2, (int, float)) and k2 not in ("tp", "tn", "fp", "fn"):
                tb.add_scalar(f"test2/{k2}", float(v2), epoch)

        # metrics.csv
        import pandas as pd
        row = {"epoch": epoch, "global_step": global_step, **{f"val_{k}": v for k, v in val_metrics.items()}}
        row.update({f"test_{k}": v for k, v in test_metrics.items()})
        row.update({f"test2_{k}": v for k, v in test2_metrics.items()})
        df_row = pd.DataFrame([row])
        write_header = (not metrics_path.exists()) or (metrics_path.stat().st_size == 0)
        df_row.to_csv(metrics_path, mode="a", header=write_header, index=False)

        # checkpoint / early stop
        if improved:
            best_val = float(val_score)
            bad_epochs = 0
            ckpt = out_dir / "checkpoints" / ("best_cached_xattn.pt" if cfg.use_cross_attn else "best_cached.pt")
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "epoch": epoch, "best_val": best_val}, ckpt)
        else:
            bad_epochs += 1

        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} val_{key}={val_score:.4f} "
            f"val_auprc={val_metrics.get('auprc', np.nan):.4f} val_mcc={val_metrics.get('mcc', np.nan):.4f} "
            f"{'(improved)' if improved else ''}"
        )

        if bad_epochs >= int(cfg.patience):
            print(f"Early stopping after {cfg.patience} bad epochs.")
            break

    tb.close()


if __name__ == "__main__":
    main()
