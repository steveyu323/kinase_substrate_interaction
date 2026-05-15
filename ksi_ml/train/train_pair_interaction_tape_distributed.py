#!/usr/bin/env python3
"""
Train a kinase–substrate interaction classifier using a TAPE ProteinBert backbone,
driven by a YAML config.

DISTRIBUTED TRAINING VERSION:
- Supports multi-GPU training using PyTorch DistributedDataParallel (DDP)
- Launch with: torchrun --nproc_per_node=N train_pair_interaction_tape_distributed.py --config config.yml
  or python -m torch.distributed.launch --nproc_per_node=N train_pair_interaction_tape_distributed.py --config config.yml
- Automatically handles gradient synchronization across GPUs
- Uses DistributedSampler for proper data distribution
- Only rank 0 performs logging and checkpointing

UPDATED (speed-focused):
- Pre-encodes each (kinase_seq, substrate_seq) pair into input_ids ONCE in the Dataset
- DataLoader: persistent_workers + prefetch_factor when num_workers>0
- Optional TF32 for faster matmul on Ampere+ GPUs (safe for transformers)
- Keeps the same pair encoding scheme:
    toks = tokenize(kin) + ['<sep>'] + tokenize(sub); add_special_tokens(toks)

Input CSVs must contain columns: kinase_seq, substrate_seq, label

Usage:
  Single GPU: python train_pair_interaction_tape_distributed.py --config config.yml
  Multi GPU:  torchrun --nproc_per_node=4 train_pair_interaction_tape_distributed.py --config config.yml
"""

from __future__ import annotations

import os
# Set environment variables before importing torch to avoid warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Suppress OMP threads warning
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # Updated env var name

# CRITICAL: Disable NVML in NCCL to prevent device index issues with CUDA_VISIBLE_DEVICES
os.environ.setdefault("NCCL_NVML_DISABLE", "1")  # Disable NVML queries
os.environ.setdefault("NCCL_IGNORE_DISABLED_P2P", "1")  # Ignore P2P capability detection

import argparse
import math
import re
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Suppress NVML warnings that occur with CUDA_VISIBLE_DEVICES
warnings.filterwarnings("ignore", message="Can't initialize NVML")
warnings.filterwarnings("ignore", message="PYTORCH_CUDA_ALLOC_CONF is deprecated")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import yaml
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from tape import ProteinBertForSequenceClassification, TAPETokenizer


WHITESPACE_RE = re.compile(r"\s+")
VALID_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZUOJ]+$")


def is_distributed():
    """Check if distributed training is initialized"""
    return dist.is_available() and dist.is_initialized()


def get_rank():
    """Get the rank of the current process"""
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size():
    """Get the total number of processes"""
    if is_distributed():
        return dist.get_world_size()
    return 1


def is_main_process():
    """Check if this is the main process (rank 0)"""
    return get_rank() == 0


def setup_distributed():
    """Initialize distributed training with proper NCCL configuration"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        # Set the device BEFORE initializing process group
        # This is critical when using CUDA_VISIBLE_DEVICES
        torch.cuda.set_device(local_rank)
        
        # Check if user wants to force Gloo backend
        force_gloo = os.environ.get('FORCE_GLOO', '0') == '1'
        
        if force_gloo:
            if rank == 0:  # Check rank directly since dist not initialized yet
                print("Forcing Gloo backend (bypassing NCCL/NVML)")
            backend = 'gloo'
        else:
            backend = 'nccl'
            # Additional NCCL environment variables for stability with CUDA_VISIBLE_DEVICES
            if 'NCCL_NVML_DISABLE' not in os.environ:
                os.environ['NCCL_NVML_DISABLE'] = '1'
        
        try:
            # Initialize the process group with explicit configuration
            # Using 'env://' init_method and explicit rank/world_size
            dist.init_process_group(
                backend=backend,
                init_method='env://',
                world_size=world_size,
                rank=rank,
            )
            
            if rank == 0:
                print(f"Distributed training initialized: world_size={world_size}, rank={rank}, local_rank={local_rank}")
                print(f"Using GPU: {torch.cuda.current_device()} (torch.cuda.device_count()={torch.cuda.device_count()})")
                print(f"Backend: {backend}")
                if backend == 'nccl':
                    print(f"NCCL version: {torch.cuda.nccl.version()}")
        except Exception as e:
            if backend == 'nccl':
                if rank == 0:
                    print(f"Failed to initialize NCCL backend: {e}")
                    print("Attempting to use Gloo backend as fallback...")
                try:
                    dist.init_process_group(
                        backend='gloo',
                        init_method='env://',
                        world_size=world_size,
                        rank=rank,
                    )
                    if rank == 0:
                        print(f"WARNING: Using Gloo backend (slower but more stable)")
                        print(f"Distributed training initialized: world_size={world_size}, rank={rank}")
                except Exception as e2:
                    if rank == 0:
                        print(f"Failed to initialize distributed training: {e2}")
                    raise
            else:
                if rank == 0:
                    print(f"Failed to initialize Gloo backend: {e}")
                raise
    else:
        print("Running in single-GPU mode")


def cleanup_distributed():
    """Clean up distributed training"""
    if is_distributed():
        dist.destroy_process_group()


def sanitize_seq(s: str) -> str:
    if s is None:
        return ""
    return WHITESPACE_RE.sub("", str(s).upper())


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


def load_and_filter(csv_path: str, max_len: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for c in ["kinase_seq", "substrate_seq", "label"]:
        if c not in df.columns:
            raise KeyError(f"Missing column {c} in {csv_path}. Found: {list(df.columns)}")

    df["kinase_seq"] = df["kinase_seq"].map(sanitize_seq)
    df["substrate_seq"] = df["substrate_seq"].map(sanitize_seq)

    ok = (
        df["kinase_seq"].str.len().between(1, max_len)
        & df["substrate_seq"].str.len().between(1, max_len)
        & df["kinase_seq"].str.match(VALID_AA_RE)
        & df["substrate_seq"].str.match(VALID_AA_RE)
        & df["label"].isin([0, 1, 0.0, 1.0, "0", "1"])
    )
    df = df[ok].copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def load_and_filter_optional(csv_path: Optional[str], max_len: int) -> Optional[pd.DataFrame]:
    if csv_path is None:
        return None
    csv_path = str(csv_path).strip()
    if csv_path == "" or csv_path.lower() in ("none", "null", "na"):
        return None
    p = Path(csv_path)
    if not p.exists():
        if is_main_process():
            print(f"[warn] test2_csv not found: {csv_path} (skipping test2 eval)")
        return None
    try:
        df = load_and_filter(csv_path, max_len=max_len)
        if len(df) == 0:
            if is_main_process():
                print(f"[warn] test2_csv empty after filtering: {csv_path} (skipping test2 eval)")
            return None
        return df
    except Exception as e:
        if is_main_process():
            print(f"[warn] failed to load test2_csv={csv_path}: {e} (skipping test2 eval)")
        return None


class PairEncodedDataset(Dataset):
    """
    Pre-encode each (kinase_seq, substrate_seq) pair into input_ids once.
    This replaces per-batch tokenization in collate (a major bottleneck in the original).
    """
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: TAPETokenizer,
        max_len: int,
        with_sep: bool = True,
    ):
        self.with_sep = bool(with_sep)
        self.max_len = int(max_len)
        self.pad_id = tokenizer.vocab.get("<pad>", 0)

        if is_main_process():
            print(f"[PairEncodedDataset] Pre-encoding {len(df)} examples (max_len={max_len}, with_sep={with_sep})...")

        self.records = []
        for idx, row in df.iterrows():
            kin_seq = row["kinase_seq"]
            sub_seq = row["substrate_seq"]
            label = int(row["label"])

            # Tokenize each sequence individually
            kin_ids = tokenizer.encode(kin_seq).tolist()
            sub_ids = tokenizer.encode(sub_seq).tolist()

            # Build pair: kin_ids + [<sep>] + sub_ids (matching original logic)
            if self.with_sep:
                sep_id = tokenizer.vocab.get("<sep>", tokenizer.vocab.get("[SEP]", 4))
                pair_ids = kin_ids + [sep_id] + sub_ids
            else:
                pair_ids = kin_ids + sub_ids

            # Truncate
            if len(pair_ids) > self.max_len:
                pair_ids = pair_ids[:self.max_len]

            # Pad
            n_pad = max(0, self.max_len - len(pair_ids))
            pair_ids = pair_ids + [self.pad_id] * n_pad

            # Mask: 1 where not pad
            mask = [1 if tid != self.pad_id else 0 for tid in pair_ids]

            self.records.append({
                "input_ids": pair_ids,
                "input_mask": mask,
                "label": label,
            })

        if is_main_process():
            print(f"[PairEncodedDataset] Done pre-encoding {len(self.records)} examples.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        return {
            "input_ids": torch.tensor(rec["input_ids"], dtype=torch.long),
            "input_mask": torch.tensor(rec["input_mask"], dtype=torch.long),
            "label": torch.tensor(rec["label"], dtype=torch.long),
        }


def collate_encoded(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Simple collate since everything is already encoded & padded.
    """
    input_ids = torch.stack([x["input_ids"] for x in batch], dim=0)
    input_mask = torch.stack([x["input_mask"] for x in batch], dim=0)
    labels = torch.stack([x["label"] for x in batch], dim=0)
    return {"input_ids": input_ids, "input_mask": input_mask, "label": labels}


def make_loader_encoded(
    dataset: Optional[Dataset],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    distributed: bool = False,
) -> Optional[DataLoader]:
    """
    Create DataLoader with optional DistributedSampler for multi-GPU training.
    """
    if dataset is None:
        return None

    sampler = None
    if distributed and is_distributed():
        sampler = DistributedSampler(
            dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=shuffle,
        )
        # When using DistributedSampler, shuffle must be False in DataLoader
        shuffle = False

    persistent = num_workers > 0
    prefetch = 2 if num_workers > 0 else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_encoded,
        pin_memory=True,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )


@dataclass
class Config:
    # paths
    train_csv: str = ""
    val_csv: str = ""
    test_csv: str = ""
    test2_csv: Optional[str] = None
    out_dir: str = "output"
    run_name: str = "default_run"  # Run name for organizing experiments

    # model
    tape_model_name: str = "bert-base"
    max_len: int = 1024
    with_sep: bool = True
    freeze_backbone: bool = False
    dropout: float = 0.1

    # training
    batch_size: int = 16
    epochs: int = 20
    lr: float = 2e-5
    weight_decay: float = 0.01
    grad_accum: int = 1
    num_workers: int = 4

    # optimizer - support both flat and nested configs
    optimizer_type: str = "adamw"  # 'adamw' or 'sgd'
    sgd_momentum: float = 0.9
    sgd_nesterov: bool = True
    adamw_betas: Tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8

    # loss
    use_pos_weight: bool = False

    # scheduler - support both flat and nested configs
    scheduler_type: Optional[str] = None
    plateau_mode: str = "min"
    plateau_factor: float = 0.5
    plateau_patience: int = 3
    plateau_threshold: float = 1e-4
    plateau_threshold_mode: str = "rel"
    plateau_cooldown: int = 0
    plateau_min_lr: float = 1e-7
    plateau_monitor: str = "val_loss"

    # early stopping
    patience: int = 5
    early_stop_metric: str = "auprc"
    test_on_val_improve: bool = True

    # eval
    threshold_policy: str = "val_max_mcc"
    ks: Tuple[int, ...] = (50, 100, 200)

    # precision
    use_amp: bool = True
    bf16: bool = True  # Alternative name for AMP
    use_tf32: bool = True
    allow_tf32: bool = True  # Alternative name for TF32

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        
        # Handle nested optimizer config
        if "optimizer" in data and isinstance(data["optimizer"], dict):
            opt_config = data.pop("optimizer")
            # Map nested optimizer config to flat structure
            if "type" in opt_config:
                data["optimizer_type"] = opt_config["type"]
            if "lr" in opt_config:
                data["lr"] = opt_config["lr"]
            if "momentum" in opt_config:
                data["sgd_momentum"] = opt_config["momentum"]
            if "nesterov" in opt_config:
                data["sgd_nesterov"] = opt_config["nesterov"]
            if "betas" in opt_config:
                data["adamw_betas"] = tuple(opt_config["betas"])
            if "eps" in opt_config:
                data["adamw_eps"] = opt_config["eps"]
        
        # Handle nested scheduler config
        if "scheduler" in data and isinstance(data["scheduler"], dict):
            sched_config = data.pop("scheduler")
            # Map nested scheduler config to flat structure
            if "type" in sched_config:
                data["scheduler_type"] = sched_config["type"]
            if "monitor" in sched_config:
                data["plateau_monitor"] = sched_config["monitor"]
            if "mode" in sched_config:
                data["plateau_mode"] = sched_config["mode"]
            if "factor" in sched_config:
                data["plateau_factor"] = sched_config["factor"]
            if "patience" in sched_config:
                data["plateau_patience"] = sched_config["patience"]
            if "min_lr" in sched_config:
                data["plateau_min_lr"] = sched_config["min_lr"]
            if "threshold" in sched_config:
                data["plateau_threshold"] = sched_config["threshold"]
            if "threshold_mode" in sched_config:
                data["plateau_threshold_mode"] = sched_config["threshold_mode"]
            if "cooldown" in sched_config:
                data["plateau_cooldown"] = sched_config["cooldown"]
        
        # Get valid field names for this dataclass
        valid_fields = {field.name for field in cls.__dataclass_fields__.values()}
        
        # Filter out any keys that aren't valid fields and warn about them
        filtered_data = {}
        ignored_keys = []
        for key, value in data.items():
            if key in valid_fields:
                filtered_data[key] = value
            else:
                ignored_keys.append(key)
        
        # Warn about ignored keys only on main process
        if ignored_keys and is_main_process():
            print(f"[Warning] Ignoring unknown config parameters: {ignored_keys}")
        
        return cls(**filtered_data)


def build_optimizer(cfg: Config, params) -> torch.optim.Optimizer:
    opt_type = (cfg.optimizer_type or "adamw").lower()
    
    if opt_type == "sgd":
        return torch.optim.SGD(
            params,
            lr=float(cfg.lr),
            momentum=float(cfg.sgd_momentum),
            nesterov=bool(cfg.sgd_nesterov),
            weight_decay=float(cfg.weight_decay),
        )
    elif opt_type == "adamw":
        b0, b1 = cfg.adamw_betas
        return torch.optim.AdamW(
            params,
            lr=float(cfg.lr),
            betas=(float(b0), float(b1)),
            eps=float(cfg.adamw_eps),
            weight_decay=float(cfg.weight_decay),
        )
    else:
        raise ValueError(f"Unknown optimizer_type={cfg.optimizer_type!r}. Use 'sgd' or 'adamw'.")


def run_eval(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluation loop - simplified to avoid distributed gathering bottleneck.
    Each GPU evaluates its own data subset (via DistributedSampler).
    This is sufficient for validation metrics and much faster.
    """
    model.eval()
    all_y, all_p = [], []
    total_loss = 0.0
    n_seen = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            input_mask = batch["input_mask"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                (loss, _metrics), logits = model(input_ids=input_ids, input_mask=input_mask, targets=y)

            probs = F.softmax(logits, dim=-1)[:, 1]

            # Convert to float32 before numpy (bfloat16 not supported by numpy)
            all_y.append(y.cpu().numpy())
            all_p.append(probs.float().cpu().numpy())
            total_loss += float(loss.item()) * int(y.numel())
            n_seen += int(y.numel())

    y_arr = np.concatenate(all_y, axis=0)
    p_arr = np.concatenate(all_p, axis=0)
    avg_loss = total_loss / max(1, n_seen)
    
    return y_arr, p_arr, avg_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    args = parser.parse_args()

    # Setup distributed training
    try:
        setup_distributed()
    except Exception as e:
        print(f"Failed to initialize distributed training: {e}")
        print("Falling back to single GPU mode")

    cfg = Config.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / cfg.run_name
    
    # Only main process creates directories
    if is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "checkpoints").mkdir(exist_ok=True)

    # Wait for main process to create directories
    if is_distributed():
        try:
            dist.barrier()
        except Exception as e:
            if is_main_process():
                print(f"Warning: barrier() failed with error: {e}")
                print("Continuing anyway...")

    # Set device
    if is_distributed():
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        device = torch.device(f'cuda:{local_rank}')
        # Explicitly set device to avoid NCCL trying to query NVML
        torch.cuda.set_device(device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    if is_main_process():
        print(f"Device: {device} (cuda:{torch.cuda.current_device() if torch.cuda.is_available() else 'N/A'})")
        print(f"Visible GPUs: {torch.cuda.device_count()}")
        print(f"Config: {asdict(cfg)}")

    # TensorBoard only on main process
    tb = None
    if is_main_process():
        tb = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    # AMP / TF32 configuration
    # Support both naming conventions: use_amp/bf16 and use_tf32/allow_tf32
    amp_enabled = (device.type == "cuda") and (cfg.use_amp or cfg.bf16)
    if device.type == "cuda" and (cfg.use_tf32 or cfg.allow_tf32):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if is_main_process():
            print("[INFO] TF32 enabled for faster training on Ampere+ GPUs")

    # Tokenizer
    tokenizer = TAPETokenizer(vocab="iupac")

    # Model
    model = ProteinBertForSequenceClassification.from_pretrained(
        cfg.tape_model_name,
        num_labels=2,
    ).to(device)

    if cfg.freeze_backbone:
        for n, p in model.named_parameters():
            if "classifier" not in n:
                p.requires_grad = False

    # Wrap model with DDP
    if is_distributed():
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        # Use local_rank directly instead of device.index for better compatibility
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False
        )
        if is_main_process():
            print(f"Model wrapped with DistributedDataParallel on local_rank={local_rank}")

    # Data - all processes load data
    df_tr = load_and_filter(cfg.train_csv, max_len=cfg.max_len)
    df_va = load_and_filter(cfg.val_csv, max_len=cfg.max_len)
    df_te = load_and_filter(cfg.test_csv, max_len=cfg.max_len)
    df_te2 = load_and_filter_optional(cfg.test2_csv, max_len=cfg.max_len)

    # Pre-encode datasets
    train_ds = PairEncodedDataset(df_tr, tokenizer, max_len=cfg.max_len, with_sep=cfg.with_sep)
    val_ds = PairEncodedDataset(df_va, tokenizer, max_len=cfg.max_len, with_sep=cfg.with_sep)
    test_ds = PairEncodedDataset(df_te, tokenizer, max_len=cfg.max_len, with_sep=cfg.with_sep)
    test2_ds = PairEncodedDataset(df_te2, tokenizer, max_len=cfg.max_len, with_sep=cfg.with_sep) if df_te2 is not None else None

    # Create data loaders with distributed samplers
    train_loader = make_loader_encoded(train_ds, cfg.batch_size, True, cfg.num_workers, distributed=True)
    val_loader = make_loader_encoded(val_ds, cfg.batch_size, False, cfg.num_workers, distributed=True)
    test_loader = make_loader_encoded(test_ds, cfg.batch_size, False, cfg.num_workers, distributed=True)
    test2_loader = make_loader_encoded(test2_ds, cfg.batch_size, False, cfg.num_workers, distributed=True) if test2_ds is not None else None

    # pos_weight from TRAIN (optional)
    pos_weight = None
    if cfg.use_pos_weight:
        ytr = df_tr["label"].values.astype(np.float32)
        n_pos = float((ytr == 1).sum())
        n_neg = float((ytr == 0).sum())
        if n_pos > 0:
            pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], device=device)

    # Optimizer - only optimize parameters that require gradients
    opt = build_optimizer(cfg, [p for p in model.parameters() if p.requires_grad])

    # Scheduler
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

    # Early stopping
    if cfg.early_stop_metric != 'loss':
        best_val = -1e9
    else:
        best_val = 1e9

    bad_epochs = 0
    global_step = 0
    metrics_path = out_dir / "metrics.csv"

    # Training loop
    for epoch in range(1, cfg.epochs + 1):
        # Set epoch for DistributedSampler
        if is_distributed() and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        
        # Only show progress bar on main process
        if is_main_process():
            pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        else:
            pbar = train_loader
            
        opt.zero_grad(set_to_none=True)

        running_loss, n_seen = 0.0, 0

        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            input_mask = batch["input_mask"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                (loss, _metrics), logits = model(input_ids=input_ids, input_mask=input_mask, targets=y)

                # Override loss (optional) to match newer code's pos_weight behavior
                if pos_weight is not None:
                    logit1 = logits[:, 1]
                    loss = F.binary_cross_entropy_with_logits(
                        logit1, y.float(), pos_weight=pos_weight, reduction="mean"
                    )

                loss = loss / max(1, cfg.grad_accum)

            loss.backward()
            running_loss += float(loss.item()) * int(y.numel()) * max(1, cfg.grad_accum)
            n_seen += int(y.numel())

            if step % cfg.grad_accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                # Logging only on main process
                if is_main_process() and tb is not None:
                    for gi, pg in enumerate(opt.param_groups):
                        tb.add_scalar(f"train/lr_group{gi}", pg["lr"], global_step)
                    tb.add_scalar("train/loss_step", float(loss.item()) * max(1, cfg.grad_accum), global_step)

            if is_main_process() and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix(loss=float(loss.item()) * max(1, cfg.grad_accum))

        # Synchronize running_loss and n_seen across all processes
        if is_distributed():
            running_loss_tensor = torch.tensor([running_loss], device=device)
            n_seen_tensor = torch.tensor([n_seen], device=device)
            dist.all_reduce(running_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_seen_tensor, op=dist.ReduceOp.SUM)
            running_loss = running_loss_tensor.item()
            n_seen = n_seen_tensor.item()

        train_loss = running_loss / max(1, n_seen)

        # Validation - all processes participate
        yv, pv, val_loss = run_eval(model, val_loader, device=device, amp_enabled=amp_enabled)
        
        # Only main process computes metrics and makes decisions
        if is_main_process():
            thr = choose_threshold_on_val(yv, pv, policy=cfg.threshold_policy)
            val_metrics = compute_metrics(yv, pv, threshold=thr, ks=cfg.ks)
            val_metrics["loss"] = float(val_loss)
            val_metrics["train_loss"] = float(train_loss)

            # Scheduler step (guard NaN)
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
                if monitor_value == monitor_value:
                    sched.step(monitor_value)

            key = cfg.early_stop_metric
            val_score = val_metrics.get(key, np.nan)

            if key != 'loss':
                improved = (val_score == val_score) and (val_score > best_val)
            else:
                improved = (val_score == val_score) and (val_score < best_val)

            # Test/test2 only when val improves unless disabled
            test_metrics, test2_metrics = {}, {}
            if (not cfg.test_on_val_improve) or improved:
                yt, pt, test_loss = run_eval(model, test_loader, device=device, amp_enabled=amp_enabled)
                test_metrics = compute_metrics(yt, pt, threshold=thr, ks=cfg.ks)
                test_metrics["loss"] = float(test_loss)

                if test2_loader is not None:
                    y2, p2, t2_loss = run_eval(model, test2_loader, device=device, amp_enabled=amp_enabled)
                    test2_metrics = compute_metrics(y2, p2, threshold=thr, ks=cfg.ks)
                    test2_metrics["loss"] = float(t2_loss)

            # TensorBoard logging
            if tb is not None:
                tb.add_scalar("train/loss_epoch", train_loss, epoch)
                tb.add_scalar("val/loss", val_loss, epoch)

                # Epoch-level LR logging (after scheduler step)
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

            # Metrics CSV
            row = {"epoch": epoch, "global_step": global_step, **{f"val_{k}": v for k, v in val_metrics.items()}}
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
            row.update({f"test2_{k}": v for k, v in test2_metrics.items()})
            df_row = pd.DataFrame([row])
            write_header = (not metrics_path.exists()) or (metrics_path.stat().st_size == 0)
            df_row.to_csv(metrics_path, mode="a", header=write_header, index=False)

            # Checkpoint / early stop
            if improved:
                best_val = float(val_score)
                bad_epochs = 0
                ckpt = out_dir / "checkpoints" / "best.pt"
                
                # Save the model without DDP wrapper
                model_to_save = model.module if isinstance(model, DDP) else model
                torch.save(
                    {
                        "cfg": asdict(cfg),
                        "state_dict": model_to_save.state_dict(),
                        "epoch": epoch,
                        "best_val": best_val,
                        "threshold": thr
                    },
                    ckpt,
                )
            else:
                bad_epochs += 1

            print(
                f"[epoch {epoch}] train_loss={train_loss:.4f} val_{key}={val_score:.4f} "
                f"val_auprc={val_metrics.get('auprc', np.nan):.4f} val_mcc={val_metrics.get('mcc', np.nan):.4f} "
                f"{'(improved)' if improved else ''}"
            )

            # Check early stopping
            should_stop = bad_epochs >= cfg.patience
        else:
            should_stop = False

        # Broadcast early stopping decision to all processes
        if is_distributed():
            should_stop_tensor = torch.tensor([1 if should_stop else 0], device=device)
            dist.broadcast(should_stop_tensor, src=0)
            should_stop = bool(should_stop_tensor.item())

        if should_stop:
            if is_main_process():
                print(f"Early stopping after {cfg.patience} bad epochs.")
            break

        # Synchronize all processes at the end of each epoch
        if is_distributed():
            dist.barrier()

    # Cleanup
    if is_main_process() and tb is not None:
        tb.close()
    
    cleanup_distributed()


if __name__ == "__main__":
    main()
