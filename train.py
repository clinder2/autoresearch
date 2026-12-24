"""
Muon scaling study: standard Muon (orthogonalize each matrix as a whole, i.e. across heads) vs
ortho-within-head Muon (split q/k/v into heads, orthogonalize each head separately).
Follows "Fantastic Pretraining Optimizers" (arXiv 2509.02046): Phase I coordinate-descent sweeps over
coarse hyperparameter grids at several (model size N, Chinchilla ratio D) regimes.

Every run trains for at most TIME_BUDGET seconds of timed training (the first WARMUP_STEPS steps are
untimed so compilation is not counted) or until the regime's token budget (ratio * 20 * N) is reached,
whichever comes first. The LR schedule follows max(time progress, token progress) so it always completes.
The optimizers live in optim.py. Single GPU (target: Colab T4).

Usage:
  python train.py --smoke                                  # tiny end-to-end check
  python train.py --calibrate                              # throughput per size/variant -> feasible ratios
  python train.py --phase1 --variants default within --regimes S_1x S_2x M_1x
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
import contextlib
import csv
import gc
import json
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from optim import MuonAdamW
from prepare import TIME_BUDGET, Tokenizer, _document_batches, get_token_bytes

torch._dynamo.config.cache_size_limit = 64

# ---------------------------------------------------------------------------
# Device / precision
# ---------------------------------------------------------------------------

def get_device():
    forced = os.environ.get("AUTORESEARCH_DEVICE")  # e.g. "cpu" for local debugging (optim.py needs CUDA/CPU)
    if forced:
        return forced, torch.device(forced)
    if torch.cuda.is_available():
        return "cuda", torch.device("cuda")
    if torch.backends.mps.is_available():
        return "mps", torch.device("mps")
    return "cpu", torch.device("cpu")


def amp_dtype(device_type):
    """bf16 where supported; fp16 (+GradScaler) on pre-Ampere GPUs such as the T4; None = no autocast."""
    if device_type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if device_type == "cpu":
        return torch.bfloat16
    return None

# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 1024
    vocab_size: int = 8192
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 4
    n_embd: int = 128
    window_pattern: str = "L"


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + (gate.unsqueeze(-1) * ve).to(v.dtype)

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
        v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        window = window_size[0]
        if window > 0 and window < T:
            mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
            mask = mask.triu(diagonal=1 - window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self, embed_dtype=torch.float32):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        self.transformer.wte.to(dtype=embed_dtype)
        for ve in self.value_embeds.values():
            ve.to(dtype=embed_dtype)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = [char_to_window[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def setup_optimizer(self, variant="default", matrix_lr=0.02, weight_decay=0.2, momentum=0.95,
                        adam_lr_mult=1.0, unembedding_lr=0.004, embedding_lr=0.6, scalar_lr=0.5,
                        adam_betas=(0.8, 0.95)):
        """
        variant 'default': every block matrix gets standard Muon (orthogonalized as a whole).
        variant 'within':  c_q/c_k/c_v are split into heads and each head is orthogonalized separately;
                           every other block matrix (c_proj, MLP, ve_gate) gets standard Muon.
        Embeddings, lm_head and scalars always use AdamW.
        """
        assert variant in ("default", "within")
        model_dim = self.config.n_embd
        embedding_params = list(self.transformer.wte.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        matrix_params, qkv_params = [], []
        for block in self.transformer.h:
            for n, p in block.named_parameters():
                if variant == "within" and ("c_q" in n or "c_k" in n or "c_v" in n):
                    qkv_params.append(p)
                else:
                    matrix_params.append(p)
        assert len(list(self.parameters())) == (len(matrix_params) + len(qkv_params) + len(embedding_params) +
            len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params))

        dmodel_lr_scale = (model_dim / 768) ** -0.5  # AdamW LRs tuned at 768 dim
        m = adam_lr_mult * dmodel_lr_scale
        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * m, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * m, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * m, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01 * adam_lr_mult, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=scalar_lr * adam_lr_mult, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        muon_kw = dict(lr=matrix_lr, momentum=momentum, ns_steps=5, beta2=0.95, weight_decay=weight_decay)
        for shape in sorted({p.shape for p in matrix_params}):
            param_groups.append(dict(kind='muon', params=[p for p in matrix_params if p.shape == shape], **muon_kw))
        if qkv_params:
            param_groups.append(dict(kind='muon-ortho-within', params=qkv_params, h=self.config.n_head,
                                     d=self.config.n_embd // self.config.n_head, qk_together=False, **muon_kw))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, reduction='mean'):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = norm(self.transformer.wte(idx))
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        x = norm(x)

        softcap = 15
        logits = self.lm_head(x).float()
        logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=reduction)
        return logits

# ---------------------------------------------------------------------------
# Data (device-agnostic copy of prepare.make_dataloader, which is hardcoded to MPS)
# ---------------------------------------------------------------------------

def make_loader(tokenizer, B, T, split, device, buffer_size=1000):
    """BOS-aligned best-fit packing dataloader (same packing as prepare.make_dataloader)."""
    row_capacity = T + 1
    batches = _document_batches(split)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        doc_buffer.extend(tokenizer.encode(doc_batch, prepend=bos_token))

    pin = device.type == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=pin)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    cpu_inputs, cpu_targets = cpu_buffer[:B * T].view(B, T), cpu_buffer[B * T:].view(B, T)
    inputs, targets = gpu_buffer[:B * T].view(B, T), gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()
                remaining = row_capacity - pos
                best_idx, best_len = -1, 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx, best_len = i, doc_len
                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, epoch


_VAL_CACHE = {}

@torch.no_grad()
def evaluate(model, tokenizer, device, autocast_ctx, B, T, eval_tokens):
    """Fixed validation subset (same tokens every call). Returns (val_loss nats/token, val_bpb)."""
    key = (B, T, eval_tokens, str(device))
    if key not in _VAL_CACHE:
        loader = make_loader(tokenizer, B, T, "val", device)
        _VAL_CACHE[key] = [tuple(t.clone() for t in next(loader)[:2]) for _ in range(max(1, eval_tokens // (B * T)))]
    token_bytes = get_token_bytes(device="cpu").to(device)
    total_nats, total_bytes, total_tokens = 0.0, 0, 0
    for x, y in _VAL_CACHE[key]:
        with autocast_ctx:
            loss_flat = model(x, y, reduction='none').view(-1)
        nbytes = token_bytes[y.view(-1)]
        mask = nbytes > 0
        total_nats += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()
        total_tokens += mask.sum().item()
    return total_nats / total_tokens, total_nats / (math.log(2) * total_bytes)

# ---------------------------------------------------------------------------
# Regimes and hyperparameter grids
# ---------------------------------------------------------------------------

HEAD_DIM = 32           # small heads so even the smallest model has several heads to split
SEQ_LEN = 1024
DEVICE_BATCH_SIZE = 16  # sequences per micro-batch (reduce on OOM)
WARMUP_STEPS = 10       # untimed steps (torch.compile / cuda warmup) before the clock starts
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0
CHINCHILLA = 20         # tokens per non-embedding (transformer block) parameter at 1x
EVAL_TOKENS = 2**21

# size -> (n_layer, n_embd). Non-embedding params ~ 12 * n_layer * n_embd^2.
SIZES = {"S": (4, 128), "M": (4, 192), "L": (6, 256)}
RATIOS = [1, 2, 4, 8]
# Phase I regimes mirror the paper's design: all sizes at 1x, smallest size at higher ratios.
DEFAULT_REGIMES = ["S_1x", "M_1x", "L_1x", "S_2x", "S_4x", "S_8x"]

# Coarse grids for Muon. The init is a standard nanochat-style Muon config.
INIT_HPARAMS = dict(matrix_lr=0.02, weight_decay=0.2, momentum=0.95, warmup_ratio=0.05,
                    batch_size=2**16, adam_lr_mult=1.0)
GRIDS = dict(
    matrix_lr=[0.005, 0.01, 0.02, 0.04, 0.08],
    batch_size=[2**15, 2**16, 2**17],
    momentum=[0.9, 0.95, 0.98],
    weight_decay=[0.0, 0.1, 0.2, 0.4],
    warmup_ratio=[0.0, 0.05, 0.1],
    adam_lr_mult=[0.5, 1.0, 2.0],
)
HP_NAMES = list(GRIDS)

RESULT_FIELDS = [
    "phase", "variant", "regime", "size", "ratio", "n_layer", "n_embd", "n_head", "head_dim",
    "n_params_nonemb_M", "n_params_total_M", "token_budget_M", "batch_size", "matrix_lr", "weight_decay",
    "momentum", "warmup_ratio", "adam_lr_mult", "seed", "val_loss", "val_bpb", "train_loss", "tokens_M",
    "num_steps", "training_seconds", "total_seconds", "tok_per_s", "peak_vram_mb", "truncated", "diverged",
]


def parse_regime(name):
    size, ratio = name.split("_")
    return size, float(ratio.rstrip("x"))

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(config, device_type=None, device=None, tokenizer=None, verbose=True):
    """
    config keys: size, ratio, variant, seed + the HP_NAMES hyperparameters. Optional: max_steps
    (stop early, used for throughput calibration), do_eval (default True).
    Returns a dict with RESULT_FIELDS.
    """
    if device_type is None:
        device_type, device = get_device()
    size, ratio, variant = config["size"], config["ratio"], config["variant"]
    seed = config.get("seed", 42)
    n_layer, n_embd = SIZES[size]
    batch_size = int(config["batch_size"])
    max_steps = config.get("max_steps")
    adt = amp_dtype(device_type)
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=adt) if adt is not None else contextlib.nullcontext()
    use_scaler = device_type == "cuda" and adt == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    t_start = time.time()
    torch.manual_seed(seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("high")

    tokenizer = tokenizer or Tokenizer.from_directory()
    model_config = GPTConfig(sequence_len=SEQ_LEN, vocab_size=tokenizer.get_vocab_size(), n_layer=n_layer,
                             n_head=n_embd // HEAD_DIM, n_kv_head=n_embd // HEAD_DIM, n_embd=n_embd)
    with torch.device("meta"):
        model = GPT(model_config)
    model.to_empty(device=device)
    model.init_weights(embed_dtype=torch.bfloat16 if adt == torch.bfloat16 and device_type == "cuda" else torch.float32)

    param_counts = model.num_scaling_params()
    n_nonemb = param_counts['transformer_matrices']
    token_budget = int(CHINCHILLA * ratio * n_nonemb)

    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * SEQ_LEN
    assert batch_size % tokens_per_fwdbwd == 0, f"batch_size must be a multiple of {tokens_per_fwdbwd}"
    grad_accum_steps = batch_size // tokens_per_fwdbwd

    optimizer = model.setup_optimizer(
        variant=variant, matrix_lr=config["matrix_lr"], weight_decay=config["weight_decay"],
        momentum=config["momentum"], adam_lr_mult=config["adam_lr_mult"])
    warmup_ratio, weight_decay = config["warmup_ratio"], config["weight_decay"]
    final_momentum = config["momentum"]

    eager_model = model
    if device_type == "cuda":
        model = torch.compile(model, dynamic=False)

    train_loader = make_loader(tokenizer, DEVICE_BATCH_SIZE, SEQ_LEN, "train", device)
    x, y, epoch = next(train_loader)

    expected_steps = max(1, token_budget // batch_size)
    momentum_ramp_steps = max(1, min(300, expected_steps // 10))

    def get_lr_multiplier(progress):
        if progress < warmup_ratio:
            return progress / warmup_ratio
        if progress < 1.0 - WARMDOWN_RATIO:
            return 1.0
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown + (1 - cooldown) * FINAL_LR_FRAC

    def get_muon_momentum(step):
        frac = min(step / momentum_ramp_steps, 1)
        return (1 - frac) * 0.85 + frac * final_momentum

    def sync():
        if device_type == "cuda":
            torch.cuda.synchronize()
        elif device_type == "mps":
            torch.mps.synchronize()

    smooth_train_loss = 0.0
    debiased = float("nan")
    total_training_time = 0.0
    timed_tokens = 0
    step = 0
    diverged = False
    truncated = False
    gc_was_enabled = gc.isenabled()

    while True:
        sync()
        t0 = time.time()
        tokens_done = step * batch_size
        progress = min(max(total_training_time / TIME_BUDGET, tokens_done / token_budget), 1.0)
        lrm = get_lr_multiplier(progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group['kind'].startswith('muon'):
                group["momentum"] = get_muon_momentum(step)
                group["weight_decay"] = weight_decay * (1 - progress)

        for _ in range(grad_accum_steps):
            with autocast_ctx:
                loss = model(x, y)
            train_loss = loss.detach()
            loss = loss / grad_accum_steps
            (scaler.scale(loss) if use_scaler else loss).backward()
            x, y, epoch = next(train_loader)

        if use_scaler:
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        model.zero_grad(set_to_none=True)

        train_loss_f = train_loss.item()
        if not math.isfinite(train_loss_f) or train_loss_f > 100:
            diverged = True
            break

        sync()
        dt = time.time() - t0
        if step >= WARMUP_STEPS:
            total_training_time += dt
            timed_tokens += batch_size

        smooth_train_loss = 0.9 * smooth_train_loss + 0.1 * train_loss_f
        debiased = smooth_train_loss / (1 - 0.9**(step + 1))

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1

        if verbose and step % 25 == 0:
            print(f"\r[{variant} {size}_{ratio:g}x] step {step:5d} loss {debiased:.4f} lrm {lrm:.2f} "
                  f"{batch_size/dt/1e3:.0f}k tok/s  t={total_training_time:.0f}s", end="", flush=True)

        if max_steps is not None and step >= max_steps:
            break
        time_up = total_training_time >= TIME_BUDGET
        token_done = step * batch_size >= token_budget
        if step > WARMUP_STEPS and (time_up or token_done):
            truncated = time_up and not token_done
            break

    if verbose:
        print()
    if gc_was_enabled:
        gc.unfreeze()
        gc.enable()
        gc.collect()

    val_loss = val_bpb = float("nan")
    if not diverged and config.get("do_eval", True):
        eager_model.eval()
        val_loss, val_bpb = evaluate(model, tokenizer, device, autocast_ctx, DEVICE_BATCH_SIZE, SEQ_LEN, EVAL_TOKENS)
        if not math.isfinite(val_loss):
            diverged = True

    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device_type == "cuda" else 0.0
    result = {
        "phase": config.get("phase", 1), "variant": variant, "regime": f"{size}_{ratio:g}x", "size": size,
        "ratio": ratio, "n_layer": n_layer, "n_embd": n_embd, "n_head": n_embd // HEAD_DIM, "head_dim": HEAD_DIM,
        "n_params_nonemb_M": n_nonemb / 1e6, "n_params_total_M": param_counts['total'] / 1e6,
        "token_budget_M": token_budget / 1e6,
        **{k: config[k] for k in HP_NAMES}, "seed": seed,
        "val_loss": val_loss, "val_bpb": val_bpb, "train_loss": debiased,
        "tokens_M": step * batch_size / 1e6, "num_steps": step, "training_seconds": total_training_time,
        "total_seconds": time.time() - t_start,
        "tok_per_s": timed_tokens / total_training_time if total_training_time > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb, "truncated": truncated, "diverged": diverged,
    }
    del model, eager_model, optimizer, train_loader
    if device_type == "cuda":
        torch.cuda.empty_cache()
    return result

# ---------------------------------------------------------------------------
# Phase I: coordinate descent over the coarse grids
# ---------------------------------------------------------------------------

def run_key(variant, regime, hp, seed):
    return (variant, regime, seed) + tuple(f"{float(hp[k]):.8g}" for k in HP_NAMES)


def load_results(path):
    """Existing results keyed by full config -> val_loss (inf for diverged runs), so sweeps can resume."""
    if not os.path.exists(path):
        return {}
    cache = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            hp = {k: float(r[k]) for k in HP_NAMES}
            loss = float("inf") if r["diverged"] == "True" else float(r["val_loss"])
            cache[run_key(r["variant"], r["regime"], hp, int(r["seed"]))] = loss
    return cache


def append_result(path, row):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in RESULT_FIELDS})


def coordinate_descent(variant, regime, results_path, init=None, grids=GRIDS, delta=3e-3, max_passes=2,
                       seed=42, runner=train, **runner_kw):
    """
    Paper Phase I: hold all but one hyperparameter fixed, sweep that hyperparameter's whole grid, accept the
    best value if it improves val loss by more than `delta`; repeat passes until nothing changes.
    Results are appended to `results_path` and reused on restart (a run is identified by its full config).
    """
    size, ratio = parse_regime(regime)
    regime = f"{size}_{ratio:g}x"
    best = dict(init or INIT_HPARAMS)
    cache = load_results(results_path)

    def evaluate_cfg(hp):
        key = run_key(variant, regime, hp, seed)
        if key in cache:
            return cache[key]
        res = runner(dict(size=size, ratio=ratio, variant=variant, seed=seed, **hp), **runner_kw)
        append_result(results_path, res)
        loss = float("inf") if res["diverged"] else res["val_loss"]
        cache[key] = loss
        flag = " DIVERGED" if res["diverged"] else (" TRUNCATED (time cap hit before token budget)" if res["truncated"] else "")
        print(f"  {variant} {regime} {hp} -> val_loss {res['val_loss']:.4f}{flag}")
        return loss

    best_loss = evaluate_cfg(best)
    for p in range(max_passes):
        changed = False
        for name in grids:
            losses = {v: evaluate_cfg({**best, name: v}) for v in grids[name]}
            v_best = min(losses, key=losses.get)
            if v_best != best[name] and losses[v_best] < best_loss - delta:
                print(f"[{variant} {regime}] pass {p}: {name} {best[name]} -> {v_best} ({best_loss:.4f} -> {losses[v_best]:.4f})")
                best[name], best_loss, changed = v_best, losses[v_best], True
        if not changed:
            break
    print(f"[{variant} {regime}] best val_loss {best_loss:.4f} with {best}")
    return best, best_loss


def run_phase1(variants, regimes, results_path, max_passes=2, delta=3e-3, seed=42):
    device_type, device = get_device()
    tokenizer = Tokenizer.from_directory()
    summary = {}
    for regime in regimes:
        for variant in variants:
            summary[(variant, regime)] = coordinate_descent(
                variant, regime, results_path, max_passes=max_passes, delta=delta, seed=seed,
                device_type=device_type, device=device, tokenizer=tokenizer)
    return summary

# ---------------------------------------------------------------------------
# Throughput calibration: which (size, ratio) regimes fit in the 5 minute budget?
# ---------------------------------------------------------------------------

def calibrate(out_path=None, steps=WARMUP_STEPS + 30, batch_size=2**16):
    device_type, device = get_device()
    tokenizer = Tokenizer.from_directory()
    table = {}
    for size in SIZES:
        for variant in ("default", "within"):
            cfg = dict(size=size, ratio=1, variant=variant, **{**INIT_HPARAMS, "batch_size": batch_size},
                       max_steps=steps, do_eval=False)
            res = train(cfg, device_type, device, tokenizer)
            table[f"{size}_{variant}"] = dict(tok_per_s=res["tok_per_s"], n_nonemb=res["n_params_nonemb_M"] * 1e6,
                                              peak_vram_mb=res["peak_vram_mb"])
    print(f"\n{'size':>4} {'N(M)':>6} {'default tok/s':>14} {'within tok/s':>13} {'VRAM MB':>8}  max Chinchilla ratio in {TIME_BUDGET}s (x0.85 margin)")
    for size in SIZES:
        d, w = table[f"{size}_default"], table[f"{size}_within"]
        slow = min(d["tok_per_s"], w["tok_per_s"])
        max_ratio = 0.85 * TIME_BUDGET * slow / (CHINCHILLA * d["n_nonemb"])
        feasible = [r for r in RATIOS if r <= max_ratio]
        table[size] = dict(max_ratio=max_ratio, feasible_ratios=feasible)
        print(f"{size:>4} {d['n_nonemb']/1e6:>6.2f} {d['tok_per_s']:>14,.0f} {w['tok_per_s']:>13,.0f} "
              f"{max(d['peak_vram_mb'], w['peak_vram_mb']):>8.0f}  {max_ratio:.2f}x -> feasible {feasible}")
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(table, f, indent=2)
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run of both variants")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--variants", nargs="+", default=["default", "within"], choices=["default", "within"])
    ap.add_argument("--regimes", nargs="+", default=DEFAULT_REGIMES)
    ap.add_argument("--results", default="data/muon_phase1_large.csv")
    ap.add_argument("--calibration", default="data/muon_calibration_large.json")
    ap.add_argument("--max_passes", type=int, default=2)
    ap.add_argument("--delta", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke:
        device_type, device = get_device()
        tok = Tokenizer.from_directory()
        for variant in ("default", "within"):
            r = train(dict(size="S", ratio=0.05, variant=variant, seed=args.seed, **INIT_HPARAMS), device_type, device, tok)
            print({k: r[k] for k in ("variant", "val_loss", "val_bpb", "num_steps", "tok_per_s", "truncated", "diverged")})
    elif args.calibrate:
        calibrate(args.calibration)
    elif args.phase1:
        run_phase1(args.variants, args.regimes, args.results, args.max_passes, args.delta, args.seed)
    else:
        ap.print_help()
