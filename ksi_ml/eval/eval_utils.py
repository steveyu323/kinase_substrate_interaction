#!/usr/bin/env python3
"""
eval_utils.py

Utilities:
1) load_best_checkpoint_model(...): load best checkpoint -> model.eval()
2) run_eval_from_eval_yaml(...): parse eval config -> run logits on eval sets -> pickle outputs

Supports:
- train_pair_interaction.py  (InteractionModel; sigmoid(logits) prob)
- train_pair_interaction_cached.py (CachedInteractionModel; on-the-fly embedding for eval; supports MLP and xattn)
- train_pair_interaction_esm2_eos.py / train_pair_interaction_esmpp_eos.py (HF SequenceClassification; softmax prob)
- train_pair_interaction_tape.py (TAPE ProteinBertForSequenceClassification; softmax prob)

Notes:
- Cached trainer checkpoints include large embedding buffers in state_dict; for eval we strip those and load weights only.
"""

from __future__ import annotations

import os
import re
import sys
import pickle
import hashlib
import importlib.util
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Small shared helpers
# -----------------------------
WHITESPACE_RE = re.compile(r"\s+")
VALID_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZUOJ]+$")


def sanitize_seq(s: str) -> str:
    if s is None:
        return ""
    return WHITESPACE_RE.sub("", str(s).upper())


def sha1_12(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _device_from_str(device: Optional[str]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _read_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _extract_train_config_path(training_command: str) -> str:
    """
    Parse something like:
      python train_pair_interaction.py --config configs/exp3_esm2t12_unfrozen.yml
    """
    m = re.search(r"--config\s+([^\s]+)", training_command)
    if not m:
        raise ValueError(f"Could not find --config in training_command: {training_command!r}")
    return m.group(1)


def _extract_train_script_path(training_command: str) -> str:
    """
    Parse the training script path from:
      python <script> --config ...
    """
    m = re.search(r"python\s+([^\s]+)\s+--config", training_command)
    if not m:
        # allow "python -u script.py ..."
        m = re.search(r"python\s+-u\s+([^\s]+)\s+--config", training_command)
    if not m:
        raise ValueError(f"Could not parse training script from training_command: {training_command!r}")
    return m.group(1)


def _extract_arg(training_command: str, flag: str, default: str | None = None) -> str | None:
    """
    Extracts CLI args like: --cache_root cache_v1
    """
    m = re.search(rf"{re.escape(flag)}\s+([^\s]+)", training_command)
    return m.group(1) if m else default


def _ensure_parent_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _import_script_module(py_path: str) -> Any:
    """
    Robust dynamic import that works with @dataclass definitions.
    """
    py_path = str(py_path)
    module_name = f"_dyn_{Path(py_path).stem}_{sha1_12(str(Path(py_path).resolve()))}"
    spec = importlib.util.spec_from_file_location(module_name, py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import training script: {py_path}")
    mod = importlib.util.module_from_spec(spec)
    # Critical for dataclasses: register before exec_module
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)  # type: ignore
    return mod


def _dataclass_from_dict(dc_cls: Any, d: Dict[str, Any]) -> Any:
    """
    Instantiate a dataclass from dict, ignoring unknown keys.
    """
    if not is_dataclass(dc_cls):
        return dc_cls(**d)
    allowed = {f.name for f in fields(dc_cls)}
    filtered = {k: v for k, v in d.items() if k in allowed}
    return dc_cls(**filtered)


def _best_ckpt_path(training_command: str) -> Path:
    """
    Standard scripts:
      out_dir/run_name/checkpoints/best.pt

    Cached trainer:
      out_dir/run_name/checkpoints/best_cached.pt
      out_dir/run_name/checkpoints/best_cached_xattn.pt
    """
    train_yaml = _extract_train_config_path(training_command)
    train_script = _extract_train_script_path(training_command)
    script_base = Path(train_script).name

    d = _read_yaml(train_yaml)
    out_dir = Path(d.get("out_dir", "./runs"))
    run_name = d.get("run_name", "run")
    ckpt_dir = out_dir / run_name / "checkpoints"

    if script_base == "train_pair_interaction_cached.py":
        use_cross_attn = bool(d.get("use_cross_attn", False))
        name = "best_cached_xattn.pt" if use_cross_attn else "best_cached.pt"
        return ckpt_dir / name

    return ckpt_dir / "best.pt"


# -----------------------------
# Dataset loaders (seq eval side)
# -----------------------------
class PairDatasetSimple(Dataset):
    """For train_pair_interaction.py style: yields (kin_seq, sub_seq, y)."""
    def __init__(self, df: pd.DataFrame):
        self.kin = df["kinase_seq"].tolist()
        self.sub = df["substrate_seq"].tolist()
        self.y = df["label"].astype(np.float32).values

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.kin[i], self.sub[i], float(self.y[i])


def make_loader_simple(df: pd.DataFrame, batch_size: int, num_workers: int) -> DataLoader:
    ds = PairDatasetSimple(df)

    def collate(batch):
        kin, sub, y = zip(*batch)
        return list(kin), list(sub), torch.tensor(y, dtype=torch.float32)

    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        collate_fn=collate,
        pin_memory=True,
    )


def load_eval_csv(csv_path: str, kinase_max_len: int, substrate_max_len: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for c in ["kinase_seq", "substrate_seq", "label"]:
        if c not in df.columns:
            raise KeyError(f"Missing column {c} in {csv_path}. Found: {list(df.columns)}")

    df["kinase_seq"] = df["kinase_seq"].map(sanitize_seq)
    df["substrate_seq"] = df["substrate_seq"].map(sanitize_seq)

    ok = (
        df["kinase_seq"].str.len().between(1, int(kinase_max_len))
        & df["substrate_seq"].str.len().between(1, int(substrate_max_len))
        & df["kinase_seq"].str.match(VALID_AA_RE)
        & df["substrate_seq"].str.match(VALID_AA_RE)
        & df["label"].isin([0, 1, 0.0, 1.0, "0", "1"])
    )
    df = df[ok].copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


# -----------------------------
# Model loading: best checkpoint -> eval()
# -----------------------------
def load_best_checkpoint_model(
    training_command: str,
    device: Optional[str] = None,
    override_ckpt_path: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any], Path]:
    """
    Returns:
      model (eval mode), ckpt_dict, ckpt_path

    NOTE: For train_pair_interaction_cached.py, the model depends on eval datasets
          (buffers are embeddings). Use run_eval_from_eval_yaml (cached branch).
    """
    device_t = _device_from_str(device)

    train_script = _extract_train_script_path(training_command)
    script_base = Path(train_script).name

    if script_base == "train_pair_interaction_cached.py":
        raise RuntimeError(
            "Cached trainer requires on-the-fly embedding per eval dataset. "
            "Use run_eval_from_eval_yaml() which handles cached models."
        )

    ckpt_path = Path(override_ckpt_path) if override_ckpt_path else _best_ckpt_path(training_command)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_d = ckpt.get("cfg", {})
    state_dict = ckpt["state_dict"]

    # ---- Case A: train_pair_interaction.py (custom InteractionModel) ----
    if script_base == "train_pair_interaction.py":
        mod = _import_script_module(train_script)
        cfg_obj = _dataclass_from_dict(mod.Config, cfg_d)
        model = mod.InteractionModel(cfg_obj, device=device_t).to(device_t)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, ckpt, ckpt_path

    # ---- Case B: HF EOS scripts (esm2/esmpp eos) ----
    if script_base in ("train_pair_interaction_esm2_eos.py", "train_pair_interaction_esmpp_eos.py"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_name = cfg_d.get("model_name") or cfg_d.get("backbone") or cfg_d.get("model")  # be forgiving
        if model_name is None:
            raise ValueError(f"Could not infer model_name from checkpoint cfg keys: {list(cfg_d.keys())}")

        trust_rc = bool(cfg_d.get("trust_remote_code", False)) or str(model_name).startswith("Synthyra/ESMplusplus_")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            trust_remote_code=trust_rc,
        ).to(device_t)

        tok = getattr(model, "tokenizer", None)
        if tok is None:
            _ = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_rc)

        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, ckpt, ckpt_path

    # ---- Case C: TAPE script ----
    if script_base == "train_pair_interaction_tape.py":
        from tape import ProteinBertForSequenceClassification

        tape_model_name = cfg_d.get("tape_model_name", "bert-base")
        model = ProteinBertForSequenceClassification.from_pretrained(
            f"tape/{tape_model_name}",
            num_labels=2,
        ).to(device_t)

        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, ckpt, ckpt_path

    raise NotImplementedError(
        f"Unsupported training script {script_base}. "
        f"Add a loader branch in load_best_checkpoint_model()."
    )


# -----------------------------
# Inference runners (logits)
# -----------------------------
@torch.no_grad()
def predict_logits_train_pair_interaction_py(
    model,
    df: pd.DataFrame,
    batch_size: int = 64,
    num_workers: int = 4,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    For InteractionModel in train_pair_interaction.py:
      logits = model(kin_list, sub_list)
      prob   = sigmoid(logits)
    """
    device_t = _device_from_str(device)
    loader = make_loader_simple(df, batch_size=batch_size, num_workers=num_workers)

    all_logits: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    model.eval()

    for kin, sub, y in loader:
        y = y.to(device_t)
        logits = model(kin, sub)  # (B,)
        probs = torch.sigmoid(logits)

        all_logits.append(logits.detach().cpu().float().numpy())
        all_probs.append(probs.detach().cpu().float().numpy())
        all_y.append(y.detach().cpu().float().numpy())

    return {
        "logits": np.concatenate(all_logits),
        "probs": np.concatenate(all_probs),
        "labels": np.concatenate(all_y).astype(int),
    }


# -----------------------------
# Cached-model eval (on-the-fly embedding)
# -----------------------------
def backbone_to_model_name(backbone: str) -> str:
    # Match precompute_cache_embeddings.py
    if backbone == "esmc_large":
        return "Synthyra/ESMplusplus_large"
    if backbone == "esm2_t12":
        return "Synthyra/ESM2-35M"
    raise ValueError(backbone)


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom


class HFSequenceEncoder(nn.Module):
    """
    Matches precompute_cache_embeddings.py: uses model.tokenizer and returns last_hidden_state + keep mask.
    """
    def __init__(self, model_name: str):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer = self.model.tokenizer

    @torch.no_grad()
    def forward_tokens(self, seqs: List[str], max_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = self.tokenizer(
            seqs,
            padding="max_length",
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
        h = out.last_hidden_state  # (B,T,D)

        keep = attention_mask if attention_mask is not None else torch.ones(h.shape[:2], device=device, dtype=torch.bool)
        if special is not None:
            keep = keep & (~special)
        return h, keep


@torch.no_grad()
def encode_unique_seqs_pooled(
    encoder: HFSequenceEncoder,
    seqs: List[str],
    max_len: int,
    device: torch.device,
    batch_size: int,
    amp_enabled: bool,
) -> torch.Tensor:
    outs: List[torch.Tensor] = []
    for i in range(0, len(seqs), int(batch_size)):
        chunk = seqs[i:i + int(batch_size)]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled and device.type == "cuda"):
            h, keep = encoder.forward_tokens(chunk, max_len=max_len, device=device)
            p = masked_mean_pool(h, keep)
        outs.append(p.detach().float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_unique_seqs_tokens(
    encoder: HFSequenceEncoder,
    seqs: List[str],
    max_len: int,
    device: torch.device,
    batch_size: int,
    amp_enabled: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    toks: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    for i in range(0, len(seqs), int(batch_size)):
        chunk = seqs[i:i + int(batch_size)]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled and device.type == "cuda"):
            h, keep = encoder.forward_tokens(chunk, max_len=max_len, device=device)
        toks.append(h.detach().float().cpu())
        masks.append(keep.detach().cpu())
    return torch.cat(toks, dim=0), torch.cat(masks, dim=0)


def _strip_cached_buffers_from_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Cached trainer checkpoints include buffers like kin_emb/sub_emb/kin_tok/... which we don't want to load.
    """
    drop_prefixes = (
        "kin_emb", "sub_emb",
        "kin_tok", "sub_tok",
        "kin_mask", "sub_mask",
    )
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith(drop_prefixes):
            continue
        out[k] = v
    return out


@torch.no_grad()
def predict_logits_cached_on_the_fly(
    cached_train_script: str,
    ckpt: Dict[str, Any],
    train_cfg: Dict[str, Any],
    df: pd.DataFrame,
    device: Optional[str],
    embed_batch_size: int,
) -> Dict[str, Any]:
    """
    Evaluate a train_pair_interaction_cached.py checkpoint on a dataframe of sequences
    by reproducing the frozen embedding method on the fly.

    Supports:
      - use_cross_attn: false -> pooled embeddings (MLP)
      - use_cross_attn: true  -> token embeddings + masks (xattn)
    """
    device_t = _device_from_str(device)
    use_cross_attn = bool(train_cfg.get("use_cross_attn", False))
    dropout = float(train_cfg.get("dropout", 0.1))
    xattn_layers = int(train_cfg.get("xattn_layers", 1))
    xattn_heads = int(train_cfg.get("xattn_heads", 8))
    kinase_max_len = int(train_cfg.get("kinase_max_len", 384))
    substrate_max_len = int(train_cfg.get("substrate_max_len", 32))
    backbone = str(train_cfg.get("backbone", "esmc_large"))
    amp_enabled = bool(train_cfg.get("bf16", True)) and device_t.type == "cuda"

    # unique sequences (build index maps)
    kin_uniq = pd.unique(df["kinase_seq"]).tolist()
    sub_uniq = pd.unique(df["substrate_seq"]).tolist()
    kin_to_i = {s: i for i, s in enumerate(kin_uniq)}
    sub_to_i = {s: i for i, s in enumerate(sub_uniq)}

    # embed
    model_name = backbone_to_model_name(backbone)
    encoder = HFSequenceEncoder(model_name).to(device_t)
    encoder.eval()

    mod = _import_script_module(cached_train_script)
    CachedInteractionModel = getattr(mod, "CachedInteractionModel")

    if use_cross_attn:
        kin_tok, kin_mask = encode_unique_seqs_tokens(
            encoder, kin_uniq, max_len=kinase_max_len, device=device_t,
            batch_size=embed_batch_size, amp_enabled=amp_enabled
        )
        sub_tok, sub_mask = encode_unique_seqs_tokens(
            encoder, sub_uniq, max_len=substrate_max_len, device=device_t,
            batch_size=embed_batch_size, amp_enabled=amp_enabled
        )
        dim = int(kin_tok.shape[-1])
        model = CachedInteractionModel(
            use_cross_attn=True,
            dim=dim,
            dropout=dropout,
            xattn_layers=xattn_layers,
            xattn_heads=xattn_heads,
            kin_tok=kin_tok.to(device_t),
            kin_mask=kin_mask.to(device_t),
            sub_tok=sub_tok.to(device_t),
            sub_mask=sub_mask.to(device_t),
        ).to(device_t)
    else:
        kin_emb = encode_unique_seqs_pooled(
            encoder, kin_uniq, max_len=kinase_max_len, device=device_t,
            batch_size=embed_batch_size, amp_enabled=amp_enabled
        )
        sub_emb = encode_unique_seqs_pooled(
            encoder, sub_uniq, max_len=substrate_max_len, device=device_t,
            batch_size=embed_batch_size, amp_enabled=amp_enabled
        )
        dim = int(kin_emb.shape[-1])
        model = CachedInteractionModel(
            use_cross_attn=False,
            dim=dim,
            dropout=dropout,
            xattn_layers=0,
            xattn_heads=0,
            kin_emb=kin_emb.to(device_t),
            sub_emb=sub_emb.to(device_t),
        ).to(device_t)

    # load weights (strip buffers from checkpoint state_dict)
    sd = ckpt.get("state_dict", ckpt)
    sd = _strip_cached_buffers_from_state_dict(sd)
    model.load_state_dict(sd, strict=False)
    model.eval()

    # row indices
    kin_idx = torch.tensor([kin_to_i[s] for s in df["kinase_seq"].tolist()], dtype=torch.long, device=device_t)
    sub_idx = torch.tensor([sub_to_i[s] for s in df["substrate_seq"].tolist()], dtype=torch.long, device=device_t)

    # forward in chunks
    bs = 32
    logits_list: List[np.ndarray] = []
    for i in range(0, len(df), bs):
        li = model(kin_idx[i:i+bs], sub_idx[i:i+bs])
        logits_list.append(li.detach().cpu().float().numpy())
    logits = np.concatenate(logits_list)
    probs = 1.0 / (1.0 + np.exp(-logits))

    return {
        "logits": logits,
        "probs": probs,
        "labels": df["label"].astype(int).to_numpy(),
        "meta": {
            "use_cross_attn": use_cross_attn,
            "backbone": backbone,
            "hf_model_name": model_name,
            "kinase_max_len": kinase_max_len,
            "substrate_max_len": substrate_max_len,
            "dropout": dropout,
            "xattn_layers": xattn_layers if use_cross_attn else 0,
            "xattn_heads": xattn_heads if use_cross_attn else 0,
        }
    }


# -----------------------------
# Eval YAML runner -> pickle outputs
# -----------------------------
@dataclass
class EvalDatasetSpec:
    id: str
    csv: str


def run_eval_from_eval_yaml(
    eval_yaml_path: str,
    device: Optional[str] = None,
) -> List[Path]:
    """
    eval YAML schema (example):
      training_command: "python train_pair_interaction.py --config configs/exp3_esm2t12_unfrozen.yml"
      output_dir: "eval_outputs"
      model_id: "exp3_esm2t12_unfrozen"          # optional; default derived from run_name in train yaml
      batch_size: 64
      num_workers: 4
      embed_batch_size: 128                      # used for cached trainer embedding batches
      datasets:
        - id: "testA"
          csv: "eval_sets/testA.csv"
        - id: "testB"
          csv: "eval_sets/testB.csv"

    Writes:
      <output_dir>/<model_data_id>.pkl  (one per dataset)
    """
    cfg = _read_yaml(eval_yaml_path)

    training_command = cfg["training_command"]
    out_dir = Path(cfg.get("output_dir", "./eval_outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 4))
    embed_batch_size = int(cfg.get("embed_batch_size", 128))

    train_yaml = _extract_train_config_path(training_command)
    train_d = _read_yaml(train_yaml)

    # derive model_id: prefer explicit; else from training YAML run_name
    model_id = cfg.get("model_id")
    if model_id is None:
        model_id = str(train_d.get("run_name", "run"))

    # parse datasets
    ds_specs = [EvalDatasetSpec(**d) for d in cfg["datasets"]]

    written: List[Path] = []
    script_base = Path(_extract_train_script_path(training_command)).name

    # load checkpoint (script-specific path)
    ckpt_path = _best_ckpt_path(training_command)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # decide max lens (prefer ckpt cfg, else train yaml)
    ckpt_cfg = ckpt.get("cfg", {})
    kinase_max_len = int(ckpt_cfg.get("kinase_max_len", train_d.get("kinase_max_len", ckpt_cfg.get("max_len", 384))))
    substrate_max_len = int(ckpt_cfg.get("substrate_max_len", train_d.get("substrate_max_len", ckpt_cfg.get("max_len", 32))))

    if script_base == "train_pair_interaction.py":
        model, ckpt_loaded, ckpt_path_loaded = load_best_checkpoint_model(training_command, device=device)
        ckpt = ckpt_loaded
        ckpt_path = ckpt_path_loaded
        ckpt_cfg = ckpt.get("cfg", {})

        for ds in ds_specs:
            df = load_eval_csv(ds.csv, kinase_max_len=kinase_max_len, substrate_max_len=substrate_max_len)
            pred = predict_logits_train_pair_interaction_py(
                model,
                df,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
            )

            ckpt_tag = sha1_12(str(ckpt_path.resolve()))
            model_data_id = f"{model_id}__{ds.id}__{ckpt_tag}"

            payload = {
                "model_id": model_id,
                "dataset_id": ds.id,
                "model_data_id": model_data_id,
                "training_command": training_command,
                "best_ckpt_path": str(ckpt_path),
                "best_epoch": ckpt.get("epoch", None),
                "best_val": ckpt.get("best_val", None),
                "threshold": ckpt.get("threshold", None),
                "ckpt_cfg": ckpt_cfg,
                "kinase_seq": df["kinase_seq"].tolist(),
                "substrate_seq": df["substrate_seq"].tolist(),
                "label": df["label"].astype(int).to_numpy(),
                "logits": pred["logits"],
                "probs": pred["probs"],
            }

            out_path = out_dir / f"{model_data_id}.pkl"
            _ensure_parent_dir(out_path)
            with open(out_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            written.append(out_path)

        return written

    if script_base == "train_pair_interaction_cached.py":
        cached_train_script = _extract_train_script_path(training_command)

        for ds in ds_specs:
            df = load_eval_csv(ds.csv, kinase_max_len=kinase_max_len, substrate_max_len=substrate_max_len)
            pred = predict_logits_cached_on_the_fly(
                cached_train_script=cached_train_script,
                ckpt=ckpt,
                train_cfg={**train_d, **ckpt_cfg},  # allow ckpt cfg to override
                df=df,
                device=device,
                embed_batch_size=embed_batch_size,
            )

            ckpt_tag = sha1_12(str(ckpt_path.resolve()))
            model_data_id = f"{model_id}__{ds.id}__{ckpt_tag}"

            payload = {
                "model_id": model_id,
                "dataset_id": ds.id,
                "model_data_id": model_data_id,
                "training_command": training_command,
                "best_ckpt_path": str(ckpt_path),
                "best_epoch": ckpt.get("epoch", None),
                "best_val": ckpt.get("best_val", None),
                "threshold": ckpt.get("threshold", None),
                "ckpt_cfg": ckpt_cfg,
                "embed_meta": pred["meta"],
                "kinase_seq": df["kinase_seq"].tolist(),
                "substrate_seq": df["substrate_seq"].tolist(),
                "label": df["label"].astype(int).to_numpy(),
                "logits": pred["logits"],
                "probs": pred["probs"],
            }

            out_path = out_dir / f"{model_data_id}.pkl"
            _ensure_parent_dir(out_path)
            with open(out_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            written.append(out_path)

        return written

    raise NotImplementedError(
        f"run_eval_from_eval_yaml does not yet support {script_base}. "
        f"Currently supports train_pair_interaction.py and train_pair_interaction_cached.py."
    )
