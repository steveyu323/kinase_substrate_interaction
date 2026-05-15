#!/usr/bin/env python3
"""
Train kinase–substrate interaction predictor from a YAML config.

Usage:
  python train_pair_interaction.py --config configs/exp1_esmc_frozen.yml

Config supports:
  - train/val/test CSV paths + optional test2 (cold kinase)
  - backbone: esmc_large | esm2_t12
  - freeze_backbone
  - use_cross_attn
  - use_egnn (PDB dir uses sha1_12(kinase_seq).pdb)
  - optimization + metrics + logging (TensorBoard only)

Requires: pyyaml, biopython, transformers, torch, pandas, numpy, tqdm
"""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import warnings
warnings.filterwarnings("ignore")

import argparse
import hashlib
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

import yaml  # pip install pyyaml

from transformers import AutoModel
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

from Bio.PDB import PDBParser


# ----------------------------
# utils
# ----------------------------

WHITESPACE_RE = re.compile(r"\s+")
VALID_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZUOJ]+$")


def sanitize_seq(s: str) -> str:
    if s is None:
        return ""
    return WHITESPACE_RE.sub("", str(s).upper())


def sha1_12(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom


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

    auroc = np.nan
    auprc = np.nan
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        auroc = float(roc_auc_score(y_true, y_prob))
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


def load_and_filter(csv_path: str, kinase_max_len: int, substrate_max_len: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for c in ["kinase_seq", "substrate_seq", "label"]:
        if c not in df.columns:
            raise KeyError(f"Missing column {c} in {csv_path}. Found: {list(df.columns)}")

    df["kinase_seq"] = df["kinase_seq"].map(sanitize_seq)
    df["substrate_seq"] = df["substrate_seq"].map(sanitize_seq)

    ok = (
        df["kinase_seq"].str.len().between(1, kinase_max_len)
        & df["substrate_seq"].str.len().between(1, substrate_max_len)
        & df["kinase_seq"].str.match(VALID_AA_RE)
        & df["substrate_seq"].str.match(VALID_AA_RE)
    )
    return df[ok].reset_index(drop=True)


def load_and_filter_optional(csv_path: Optional[str], kinase_max_len: int, substrate_max_len: int) -> Optional[pd.DataFrame]:
    """
    Optional CSV loader:
      - returns None if csv_path is None/"" or doesn't exist
      - if it exists but ends up empty after filtering, returns None
      - never raises for missing/invalid test2_csv; prints a warning instead
    """
    if csv_path is None:
        return None
    csv_path = str(csv_path).strip()
    if csv_path == "":
        return None
    if csv_path.lower() in ("none", "null", "na"):
        return None

    p = Path(csv_path)
    if not p.exists():
        print(f"[warn] test2_csv not found: {csv_path} (skipping test2 eval)")
        return None

    try:
        df = load_and_filter(csv_path, kinase_max_len, substrate_max_len)
        if len(df) == 0:
            print(f"[warn] test2_csv empty after filtering: {csv_path} (skipping test2 eval)")
            return None
        return df
    except Exception as e:
        print(f"[warn] failed to load test2_csv={csv_path}: {e} (skipping test2 eval)")
        return None


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.kin = df["kinase_seq"].tolist()
        self.sub = df["substrate_seq"].tolist()
        self.y = df["label"].astype(np.float32).values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.kin[i], self.sub[i], float(self.y[i])


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int):
    def collate(batch):
        kin, sub, y = zip(*batch)
        return list(kin), list(sub), torch.tensor(y, dtype=torch.float32)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )


# ----------------------------
# model
# ----------------------------

class HFSequenceEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer = self.model.tokenizer  # Synthyra models expose tokenizer here

    def forward_tokens(self, seqs: List[str], max_len: int, device: torch.device):
        tok = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        input_ids = tok["input_ids"].to(device)
        attention_mask = tok.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device).bool()
        special = tok.get("special_tokens_mask", None)
        if special is not None:
            special = special.to(device).bool()

        out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        h = out.last_hidden_state  # (B,T,H)

        keep = attention_mask if attention_mask is not None else torch.ones(h.shape[:2], device=device, dtype=torch.bool)
        if special is not None:
            keep = keep & (~special)
        return h, keep


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, q_mask: torch.Tensor, k_mask: torch.Tensor):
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


class EGNNLayer(nn.Module):
    def __init__(self, feat_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2 + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim + hidden, feat_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.coord_mlp = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())
        self.ln = nn.LayerNorm(feat_dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor, knn_idx: torch.Tensor):
        B, N, F = x.shape
        K = knn_idx.shape[-1]

        idx_x = knn_idx.unsqueeze(-1).expand(B, N, K, F)
        xj = torch.gather(x.unsqueeze(1).expand(B, N, N, F), 2, idx_x)

        idx_c = knn_idx.unsqueeze(-1).expand(B, N, K, 3)
        cj = torch.gather(c.unsqueeze(1).expand(B, N, N, 3), 2, idx_c)

        xi = x.unsqueeze(2).expand(B, N, K, F)
        ci = c.unsqueeze(2).expand(B, N, K, 3)
        rij = cj - ci
        dij2 = (rij ** 2).sum(dim=-1, keepdim=True)

        m = self.edge_mlp(torch.cat([xi, xj, dij2], dim=-1))
        w = self.coord_mlp(m)
        c = c + (w * rij).sum(dim=2) / (K + 1e-6)

        m_agg = m.sum(dim=2) / (K + 1e-6)
        x2 = self.feat_mlp(torch.cat([x, m_agg], dim=-1))
        x = self.ln(x + x2)
        return x, c


class KinaseEGNN(nn.Module):
    def __init__(self, feat_dim: int, layers: int, hidden: int, knn: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([EGNNLayer(feat_dim, hidden, dropout) for _ in range(layers)])
        self.knn = knn

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        with torch.no_grad():
            dist = torch.cdist(c, c)
            eye = torch.eye(dist.shape[-1], device=dist.device).unsqueeze(0)
            dist = dist + eye * 1e6
            knn_idx = dist.topk(k=self.knn, largest=False).indices
        for layer in self.layers:
            x, c = layer(x, c, knn_idx)
        return x, c


def load_ca_coords(pdb_path: Path) -> Optional[np.ndarray]:
    if not pdb_path.exists():
        return None
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure("x", str(pdb_path))
        for model in struct:
            for chain in model:
                coords = []
                for res in chain:
                    if "CA" in res:
                        coords.append(res["CA"].get_coord())
                if coords:
                    return np.asarray(coords, dtype=np.float32)
            break
    except Exception:
        return None
    return None


@dataclass
class Config:
    # data
    train_csv: str
    val_csv: str
    test_csv: str
    test2_csv: Optional[str] = None

    # run/logging (TensorBoard only)
    run_name: str = "run"
    out_dir: str = "./runs"

    # model
    backbone: str = "esmc_large"     # esmc_large | esm2_t12
    freeze_backbone: bool = True

    use_cross_attn: bool = False
    xattn_layers: int = 1
    xattn_heads: int = 8

    use_egnn: bool = False
    pdb_dir: str = "./esmfold_out/pdb_cache"
    coord_noise_std: float = 0.0
    egnn_layers: int = 3
    egnn_hidden: int = 128
    egnn_knn: int = 16
    egnn_dropout: float = 0.1

    kinase_max_len: int = 384
    substrate_max_len: int = 32

    # training
    epochs: int = 20
    batch_size: int = 64
    grad_accum: int = 1
    num_workers: int = 4

    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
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
    threshold_policy: str = "val_max_mcc"  # fixed_0.5 | val_max_mcc | val_max_f1
    ks: Tuple[int, ...] = (50, 100, 200)
    early_stop_metric: str = "auprc"       # auprc | mcc | f1
    patience: int = 3
    test_on_val_improve: bool = True



class InteractionModel(nn.Module):
    def __init__(self, cfg: Config, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        if cfg.backbone == "esmc_large":
            self.encoder = HFSequenceEncoder("Synthyra/ESMplusplus_large")
        elif cfg.backbone == "esm2_t12":
            self.encoder = HFSequenceEncoder("Synthyra/ESM2-35M")
        else:
            raise ValueError(cfg.backbone)

        if cfg.freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False

        with torch.no_grad():
            h, _ = self.encoder.forward_tokens(["ACDE"], max_len=16, device=torch.device("cpu"))
            dim = h.shape[-1]
        self.dim = dim

        self.xattn = None
        if cfg.use_cross_attn:
            self.xattn = nn.ModuleList([
                CrossAttentionBlock(dim, cfg.xattn_heads, cfg.dropout)
                for _ in range(cfg.xattn_layers)
            ])

        self.egnn = None
        if cfg.use_egnn:
            self.egnn = KinaseEGNN(dim, cfg.egnn_layers, cfg.egnn_hidden, cfg.egnn_knn, cfg.egnn_dropout)

        self.head = PairHead(dim, cfg.dropout)

    def forward(self, kinase_seqs: List[str], substrate_seqs: List[str]) -> torch.Tensor:
        hk, mk = self.encoder.forward_tokens(kinase_seqs, self.cfg.kinase_max_len, self.device)
        hs, ms = self.encoder.forward_tokens(substrate_seqs, self.cfg.substrate_max_len, self.device)

        if self.egnn is not None:
            pdb_dir = Path(self.cfg.pdb_dir)
            B, _, H = hk.shape

            new_hk, new_mk, coord_t = [], [], []
            for i, s in enumerate(kinase_seqs):
                sid = sha1_12(sanitize_seq(s))
                ca = load_ca_coords(pdb_dir / f"{sid}.pdb")
                if ca is None:
                    ca = np.zeros((1, 3), dtype=np.float32)

                keep_idx = torch.where(mk[i])[0]
                Ltok = int(keep_idx.numel())
                Lca = int(ca.shape[0])
                L = max(1, min(Ltok, Lca))

                sel = keep_idx[:L]
                x_i = hk[i, sel, :]
                c_i = torch.tensor(ca[:L], device=self.device, dtype=torch.float32)
                if self.cfg.coord_noise_std > 0:
                    c_i = c_i + torch.randn_like(c_i) * float(self.cfg.coord_noise_std)

                new_hk.append(x_i)
                new_mk.append(torch.ones((L,), device=self.device, dtype=torch.bool))
                coord_t.append(c_i)

            Lmax = max(x.shape[0] for x in new_hk)
            x_pad = torch.zeros((B, Lmax, H), device=self.device)
            m_pad = torch.zeros((B, Lmax), device=self.device, dtype=torch.bool)
            c_pad = torch.zeros((B, Lmax, 3), device=self.device)

            for i in range(B):
                L = new_hk[i].shape[0]
                x_pad[i, :L] = new_hk[i]
                m_pad[i, :L] = new_mk[i]
                c_pad[i, :L] = coord_t[i]

            x_e, _ = self.egnn(x_pad, c_pad)
            hk, mk = x_e, m_pad

        if self.xattn is not None:
            qs = hs
            for blk in self.xattn:
                qs = blk(qs, hk, ms, mk)
            ps = masked_mean_pool(qs, ms)
            pk = masked_mean_pool(hk, mk)
        else:
            pk = masked_mean_pool(hk, mk)
            ps = masked_mean_pool(hs, ms)

        return self.head(pk, ps)


@torch.no_grad()
def run_eval(model: InteractionModel, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ys, ps = [], []
    loss_sum, n = 0.0, 0
    for kin, sub, y in loader:
        y = y.to(device)
        logits = model(kin, sub)
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        loss_sum += float(loss.item())
        n += int(y.numel())
        ys.append(y.detach().cpu().numpy())
        ps.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(1, n)


def dict_to_config(d: Dict[str, Any]) -> Config:
    # allow ks as list in YAML
    if "ks" in d and isinstance(d["ks"], list):
        d["ks"] = tuple(int(x) for x in d["ks"])

    # allow nested scheduler block:
    # scheduler:
    #   type: plateau
    #   monitor: val_loss
    #   mode: min
    #   factor: 0.5
    #   patience: 2
    #   threshold: 0.0
    #   threshold_mode: rel
    #   cooldown: 0
    #   min_lr: 1e-6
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



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = dict_to_config(raw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device('cuda:1')
    amp_enabled = (device.type == "cuda") and bool(cfg.bf16)

    out_dir = Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    tb = SummaryWriter(log_dir=str(out_dir / "tb"))

    # load data
    df_tr = load_and_filter(cfg.train_csv, cfg.kinase_max_len, cfg.substrate_max_len)
    df_va = load_and_filter(cfg.val_csv, cfg.kinase_max_len, cfg.substrate_max_len)
    df_te = load_and_filter(cfg.test_csv, cfg.kinase_max_len, cfg.substrate_max_len)
    df_te2 = load_and_filter_optional(cfg.test2_csv, cfg.kinase_max_len, cfg.substrate_max_len)

    train_loader = make_loader(PairDataset(df_tr), cfg.batch_size, shuffle=True,  num_workers=cfg.num_workers)
    val_loader   = make_loader(PairDataset(df_va), cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader  = make_loader(PairDataset(df_te), cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test2_loader = make_loader(PairDataset(df_te2), cfg.batch_size, shuffle=False, num_workers=cfg.num_workers) if df_te2 is not None else None

    model = InteractionModel(cfg, device=device).to(device)

    # pos_weight from TRAIN only
    pos_weight = None
    if cfg.use_pos_weight:
        ytr = df_tr["label"].values.astype(np.float32)
        n_pos = float((ytr == 1).sum())
        n_neg = float((ytr == 0).sum())
        if n_pos > 0:
            pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], device=device)

    # optimizer param groups
    head_params, backbone_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.lr_backbone})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr_head})
    #comment manually depending on the config currently running
    # opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    opt = torch.optim.SGD(param_groups,momentum=0.9, nesterov=True)

    # scheduler: ReduceLROnPlateau (epoch-level)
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
    best_val = -1e9
    bad_epochs = 0
    global_step = 0

    metrics_path = out_dir / "metrics.csv"
    # if not metrics_path.exists():
    #     pd.DataFrame().to_csv(metrics_path, index=False)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)

        opt.zero_grad(set_to_none=True)
        running_loss, n_seen = 0.0, 0

        for step, (kin, sub, y) in enumerate(pbar, start=1):
            y = y.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(kin, sub)
                loss = F.binary_cross_entropy_with_logits(
                    logits, y,
                    pos_weight=pos_weight if pos_weight is not None else None,
                    reduction="mean"
                )
                loss = loss / max(1, cfg.grad_accum)

            loss.backward()
            running_loss += float(loss.item()) * y.numel() * max(1, cfg.grad_accum)
            n_seen += int(y.numel())

            if step % cfg.grad_accum == 0:
                if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                                # log learning rates for all param groups
                for gi, pg in enumerate(opt.param_groups):
                    tb.add_scalar(f"train/lr_group{gi}", pg["lr"], global_step)
                tb.add_scalar("train/loss_step", float(loss.item()) * max(1, cfg.grad_accum), global_step)

            pbar.set_postfix(loss=float(loss.item()) * max(1, cfg.grad_accum))

        train_loss = running_loss / max(1, n_seen)

        # val
        yv, pv, val_loss = run_eval(model, val_loader, device=device)
        thr = choose_threshold_on_val(yv, pv, policy=cfg.threshold_policy)
        val_metrics = compute_metrics(yv, pv, threshold=thr, ks=cfg.ks)
        val_metrics["loss"] = float(val_loss)
        val_metrics["train_loss"] = float(train_loss)


        # step ReduceLROnPlateau scheduler once per epoch (after validation)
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
            yt, pt, test_loss = run_eval(model, test_loader, device=device)
            test_metrics = compute_metrics(yt, pt, threshold=thr, ks=cfg.ks)
            test_metrics["loss"] = float(test_loss)

            if test2_loader is not None:
                y2, p2, t2_loss = run_eval(model, test2_loader, device=device)
                test2_metrics = compute_metrics(y2, p2, threshold=thr, ks=cfg.ks)
                test2_metrics["loss"] = float(t2_loss)

        # tensorboard
        tb.add_scalar("train/loss_epoch", train_loss, epoch)
        tb.add_scalar("val/loss", val_loss, epoch)

        # epoch-level LR logging (after scheduler step)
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
            ckpt = out_dir / "checkpoints" / "best.pt"
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(),
                        "epoch": epoch, "best_val": best_val}, ckpt)
        else:
            bad_epochs += 1

        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} val_{key}={val_score:.4f} "
            f"val_auprc={val_metrics.get('auprc', np.nan):.4f} val_mcc={val_metrics.get('mcc', np.nan):.4f} "
            f"{'(improved)' if improved else ''}"
        )

        if bad_epochs >= cfg.patience:
            print(f"Early stopping after {cfg.patience} bad epochs.")
            break

    tb.close()


if __name__ == "__main__":
    main()
