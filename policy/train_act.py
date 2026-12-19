"""Train ACT-grasp / ACT-place on our LeRobot v0.5.1 datasets (docs/act_data_spec.md).

Thin wrapper around LeRobot's own pieces (LeRobotDataset, ACTConfig/ACTPolicy, make_pre_post_processors).
It does not use lerobot-train, because these steps need per-key control:
  - masks: threshold > 0.5 (= >127) after decoding (AV1 is lossy), keep 3 channels, never color-jittered;
    train only: mask noise (random dilate/erode by a few px + a small shift) for HSV-mask errors at run time
  - RGB: light color jitter (train only)
  - episodes with success=False (meta/air_pnp_episodes.jsonl) are dropped; a few successful ones are held out for val
  - output = a LeRobot pretrained_model dir (config.json, model.safetensors, policy_{pre,post}processor*),
    which main/policies.py ACTPolicyRunner loads.

Images: cfg.image_hw (default [480, 640] = recorded size, no resize). The saved config's image features carry that
size; main/run_pipeline.py renders the sim cameras at it (ACTPolicyRunner.image_hw).
The saved config has pretrained_backbone_weights = None: the trained backbone is in model.safetensors, so loading a
checkpoint (ACTPolicy.from_pretrained) never fetches ImageNet weights, whatever TORCH_HOME is.

Usage (repo root, env air-pnp-train):
  python policy/train_act.py --config policy/configs/grasp.yaml
  python policy/train_act.py --config policy/configs/grasp.yaml --set steps=300 batch_size=8 \
      --output-dir /tmp/x/grasp --run-dir /tmp/x/run          # smoke test, not the real checkpoint path
  python policy/train_act.py --config policy/configs/grasp.yaml --resume   # continue from run_dir/last

Outputs: output_dir/ = last step (what main/ loads), output_dir/best/ = lowest val_l1 (keep_best),
run_dir/NNNNNN/pretrained_model = periodic, run_dir/last/training_state.pt = resume, run_dir/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Offline ImageNet backbone (checkpoints/act/README.md). Must be set before torchvision looks up weights.
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints" / "torch_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never reach the hub for a local dataset

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402
import yaml                                           # noqa: E402
from torchvision.transforms import v2 as T            # noqa: E402

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature   # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset                          # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig                         # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy                              # noqa: E402
from lerobot.policies.factory import make_pre_post_processors                        # noqa: E402

RGB_KEYS = ["observation.images.overview", "observation.images.wrist"]
MASK_KEYS = ["observation.images.overview_mask", "observation.images.wrist_mask"]
STATE_KEY, ACTION_KEY = "observation.state", "action"


def image_keys(cfg: dict) -> tuple[list[str], list[str]]:
    """cfg.cameras (default ["overview", "wrist"] = all four image inputs) -> (RGB keys, mask keys) the policy sees.
    Each camera brings its RGB and its mask."""
    cams = list(cfg.get("cameras") or ["overview", "wrist"])
    bad = [c for c in cams if f"observation.images.{c}" not in RGB_KEYS]
    if bad or not cams:
        raise SystemExit(f"cameras must be a non-empty subset of overview, wrist; got {cams}")
    return [f"observation.images.{c}" for c in cams], [f"observation.images.{c}_mask" for c in cams]


# ---------------------------------------------------------------------------------------------- config
def load_cfg(path: str, sets: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for s in sets or []:                               # --set a.b=value (value parsed as YAML)
        k, v = s.split("=", 1)
        d = cfg
        *head, last = k.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = yaml.safe_load(v)
    return cfg


def rpath(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------------------------- episodes
def split_episodes(root: Path, cfg: dict) -> tuple[list[int], list[int], dict]:
    """Successful episodes from meta/air_pnp_episodes.jsonl -> (train, val). Val = val_fraction of them
    (at least val_min, never all), chosen with val_seed so the split is reproducible."""
    side = root / "meta" / "air_pnp_episodes.jsonl"
    info = json.loads((root / "meta" / "info.json").read_text())
    n_total = info["total_episodes"]
    ok, failed = [], []
    if side.exists():
        seen = {}
        for line in side.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                seen[int(r["episode_index"])] = bool(r["success"])
        for e in range(n_total):
            (ok if seen.get(e, False) else failed).append(e)   # missing from the side file = not trusted
    else:
        print(f"WARNING: {side} missing; using all {n_total} episodes", file=sys.stderr)
        ok = list(range(n_total))
    if len(ok) < 2:
        raise SystemExit(f"need >= 2 successful episodes in {root}, got {len(ok)}")
    n_val = min(len(ok) - 1, max(int(cfg.get("val_min", 1)), round(len(ok) * float(cfg.get("val_fraction", 0.05)))))
    rng = random.Random(int(cfg.get("val_seed", 0)))
    val = sorted(rng.sample(ok, n_val))
    train = [e for e in ok if e not in set(val)]
    return train, val, {"total": n_total, "success": len(ok), "failed": failed}


# ---------------------------------------------------------------------------------------------- policy
def make_act_config(cfg: dict, state_dim: int, action_dim: int, device: str) -> ACTConfig:
    h, w = cfg["image_hw"]
    rgb, msk = image_keys(cfg)
    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)) for k in rgb + msk}
    feats[STATE_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))
    a = cfg["act"]
    return ACTConfig(
        input_features=feats,
        output_features={ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        device=device,
        chunk_size=a["chunk_size"],
        n_action_steps=a["n_action_steps"],
        temporal_ensemble_coeff=a.get("temporal_ensemble_coeff"),
        vision_backbone=a.get("vision_backbone", "resnet18"),
        pretrained_backbone_weights=a.get("pretrained_backbone_weights", "ResNet18_Weights.IMAGENET1K_V1"),
        dim_model=a.get("dim_model", 512),
        n_heads=a.get("n_heads", 8),
        dim_feedforward=a.get("dim_feedforward", 3200),
        n_encoder_layers=a.get("n_encoder_layers", 4),
        n_decoder_layers=a.get("n_decoder_layers", 1),
        use_vae=a.get("use_vae", True),
        latent_dim=a.get("latent_dim", 32),
        n_vae_encoder_layers=a.get("n_vae_encoder_layers", 4),
        dropout=a.get("dropout", 0.1),
        kl_weight=a.get("kl_weight", 10.0),
        optimizer_lr=cfg["lr"],
        optimizer_lr_backbone=cfg["lr_backbone"],
        optimizer_weight_decay=cfg["weight_decay"],
        normalization_mapping={"VISUAL": NormalizationMode.MEAN_STD, "STATE": NormalizationMode.MEAN_STD,
                               "ACTION": NormalizationMode.MEAN_STD},
    )


def resized_stats(stats: dict, keys: list[str]) -> dict:
    """The dataset's own stats for the policy keys. Image stats are per channel, so they do not depend on
    resolution; the mask stats come from the 0/255 AV1 stream, which is already near-binary."""
    keep = keys + [STATE_KEY, ACTION_KEY]
    return {k: v for k, v in stats.items() if k in keep}


REL_DIMS = 5                                  # relative_actions: the 5 arm joints; dim 5 (gripper) stays absolute


def to_relative(action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """(B, chunk, A) absolute targets, (B, S) state at the chunk start -> arm dims minus the state (raw units)."""
    a = action.clone()
    a[..., :REL_DIMS] -= state[:, None, :REL_DIMS].to(a.dtype)
    return a


def relative_action_stats(ds, chunk: int) -> dict:
    """Action stats in the relative frame over every (t, t+i) pair of the SAME episode, i < chunk (padded steps
    excluded, as in the loss): arm a[t+i] - s[t], gripper a[t+i]. Same keys as LeRobot's stats (mean/std/min/max)."""
    hf = ds.hf_dataset
    a = np.stack([np.asarray(x, np.float64) for x in hf[ACTION_KEY]])
    s = np.stack([np.asarray(x, np.float64) for x in hf[STATE_KEY]])
    ep = np.asarray(hf["episode_index"]).reshape(-1)
    n, d = a.shape
    tot, sq, cnt = np.zeros(d), np.zeros(d), 0
    lo, hi = np.full(d, np.inf), np.full(d, -np.inf)
    for i in range(chunk):
        t = np.arange(n - i)
        t = t[ep[t] == ep[t + i]]
        v = a[t + i].copy()
        v[:, :REL_DIMS] -= s[t, :REL_DIMS]
        tot += v.sum(0); sq += (v ** 2).sum(0); cnt += len(v)
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    mean = tot / cnt
    std = np.sqrt(np.maximum(sq / cnt - mean ** 2, 1e-12))
    f = lambda x: x.astype(np.float32)
    return {"mean": f(mean), "std": f(std), "min": f(lo), "max": f(hi), "count": np.array([cnt])}


# ---------------------------------------------------------------------------------------------- batch prep
def _morph(m: torch.Tensor, r: int) -> torch.Tensor:
    """Binary (1,H,W) mask: r > 0 dilate, r < 0 erode, by |r| px (square kernel)."""
    if r == 0:
        return m
    k = 2 * abs(r) + 1
    if r > 0:
        return F.max_pool2d(m[None], k, stride=1, padding=abs(r))[0]
    return -F.max_pool2d(-m[None], k, stride=1, padding=abs(r))[0]


def _shift(m: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift (C,H,W) by (dy, dx) px, zero fill (no wrap-around)."""
    if dy == 0 and dx == 0:
        return m
    _, h, w = m.shape
    out = torch.zeros_like(m)
    out[:, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        m[:, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


class Prep:
    """Decoded float [0,1] (B,3,H,W) -> binary masks (+ mask noise), RGB (+ color jitter), optional resize."""

    def __init__(self, cfg: dict, device: torch.device):
        self.hw = tuple(cfg["image_hw"])
        self.rgb, self.msk = image_keys(cfg)
        self.rel = bool(cfg.get("relative_actions", False))
        self.pad_hold = bool(cfg.get("pad_as_hold", False))
        self.device = device
        j = cfg.get("color_jitter") or {}
        self.jitter = T.ColorJitter(brightness=j.get("brightness", 0), contrast=j.get("contrast", 0),
                                    saturation=j.get("saturation", 0), hue=j.get("hue", 0)) if j else None
        self.jitter_p = float(j.get("p", 1.0)) if j else 0.0
        mn = cfg.get("mask_noise") or {}
        self.mn_p = float(mn.get("p", 0.0))
        self.mn_r = int(mn.get("max_morph_px", 0))
        self.mn_s = int(mn.get("max_shift_px", 0))

    def _mask_noise(self, m: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) binary. Per sample: dilate/erode by r in [-R, R] px and shift by up to S px.
        Channels are identical, so the op runs on channel 0 and is repeated."""
        out = []
        for mi in m:
            if random.random() < self.mn_p:
                c = _morph(mi[:1], random.randint(-self.mn_r, self.mn_r))
                c = _shift(c, random.randint(-self.mn_s, self.mn_s), random.randint(-self.mn_s, self.mn_s))
                mi = c.expand(3, -1, -1)
            out.append(mi)
        return torch.stack(out)

    def __call__(self, batch: dict, train: bool) -> dict:
        out = {}
        for k, v in batch.items():
            out[k] = v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
        for k in self.msk:
            m = (out[k] > 0.5).float()                                     # AV1 noise -> 0/1 (>127)
            if tuple(m.shape[-2:]) != self.hw:
                m = (F.interpolate(m, size=self.hw, mode="area") > 0.5).float()
            if train and self.mn_p > 0:
                m = self._mask_noise(m)
            out[k] = m
        for k in self.rgb:
            x = out[k]
            if tuple(x.shape[-2:]) != self.hw:
                x = F.interpolate(x, size=self.hw, mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
            if train and self.jitter is not None:
                x = torch.stack([self.jitter(xi) if random.random() < self.jitter_p else xi for xi in x])
            out[k] = x
        if self.pad_hold and "action_is_pad" in out:
            # pad_as_hold: LeRobot clamps out-of-episode actions to the episode's last frame (= hold); train on them
            # instead of masking (the loss, the VAE encoder and val_l1 all read action_is_pad)
            out["action_is_pad"] = torch.zeros_like(out["action_is_pad"])
        if self.rel and ACTION_KEY in out:    # arm targets relative to the chunk-start state; gripper absolute
            out[ACTION_KEY] = to_relative(out[ACTION_KEY], out[STATE_KEY])
        return out


class Downscaled(torch.utils.data.Dataset):
    """Wraps a LeRobotDataset and resizes the 4 image keys to hw inside the DataLoader workers, with the same math
    Prep uses on the GPU (masks: > 0.5, area, > 0.5; RGB: antialiased bilinear). Only used when hw is smaller than
    the recorded size: decoded 480x640 float frames are what fills worker RAM (and pinned memory), so this cuts both
    ~4x at 240x320. Prep then sees the target size and skips its own resize."""

    def __init__(self, ds, hw, rgb=RGB_KEYS, msk=MASK_KEYS):
        self.ds, self.hw, self.rgb, self.msk = ds, tuple(hw), list(rgb), list(msk)
        self.drop = [k for k in RGB_KEYS + MASK_KEYS if k not in self.rgb + self.msk]   # unused cameras

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        for k in self.drop:                  # not fed to the policy: drop before collate (RAM, pinned memory)
            item.pop(k, None)
        for k in self.msk:
            m = (item[k] > 0.5).float()
            if tuple(m.shape[-2:]) != self.hw:
                item[k] = (F.interpolate(m[None], size=self.hw, mode="area")[0] > 0.5).float()
        for k in self.rgb:
            x = item[k]
            if tuple(x.shape[-2:]) != self.hw:
                item[k] = F.interpolate(x[None], size=self.hw, mode="bilinear", antialias=True,
                                        align_corners=False)[0].clamp(0, 1)
        return item


SEAM_KEYS = RGB_KEYS + MASK_KEYS + [STATE_KEY]


class SeamPairs(torch.utils.data.Dataset):
    """Chunk-seam loss pairs. Item i (time t of some episode) gets the observation at t+k of the SAME episode under
    "seam_next.<key>" (images, masks, state), plus "seam_k" and "seam_valid". k: drawn per sample from ks (train), or
    ks[i % len(ks)] (deterministic, val). t+k past the episode end -> seam_valid False and the t observation repeated
    as a placeholder (masked out; the episode/frame check reads the parquet columns, no video decode)."""

    def __init__(self, ds, ks, deterministic: bool, keys=SEAM_KEYS):
        self.ds, self.ks, self.det, self.keys = ds, [int(k) for k in ks], deterministic, list(keys)
        base = getattr(ds, "ds", ds)                     # unwrap Downscaled
        hf = base.hf_dataset
        self.ep = np.asarray(hf["episode_index"]).reshape(-1)
        self.fr = np.asarray(hf["frame_index"]).reshape(-1)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        k = self.ks[i % len(self.ks)] if self.det else random.choice(self.ks)
        j = i + k
        valid = j < len(self.ds) and self.ep[j] == self.ep[i] and self.fr[j] == self.fr[i] + k
        nxt = self.ds[j] if valid else item
        for key in self.keys:
            item[f"seam_next.{key}"] = nxt[key]
        item["seam_k"] = torch.tensor(k)
        item["seam_valid"] = torch.tensor(bool(valid))
        return item


def split_seam(b: dict):
    """Raw collated batch -> (batch without seam keys, next-observation batch or None, k (B,), valid (B,))."""
    if "seam_k" not in b:
        return b, None, None, None
    nxt = {key[len("seam_next."):]: b.pop(key) for key in [k for k in b if k.startswith("seam_next.")]}
    return b, nxt, b.pop("seam_k"), b.pop("seam_valid")


def seam_distance(policy, cur: dict, nxt: dict, k, valid, sc: dict, use_amp: bool):
    """Per-sample seam distance in normalized action space, VAE latent 0 (= deployment):
    d = mean_j |chunk(t)[k-1] - chunk(t+k)[0]|_j  (L1; norm l2: mean squared), or chunk(t)[k] with same_time.
    cur / nxt: preprocessed (normalized, on device) observation batches. Runs the model in eval mode (no dropout,
    no VAE posterior) with whatever grad mode the caller has. Returns (d (B,), valid (B,) bool)."""
    feats = list(policy.config.image_features)
    both = {STATE_KEY: torch.cat([cur[STATE_KEY], nxt[STATE_KEY]]),
            "observation.images": [torch.cat([cur[key], nxt[key]]) for key in feats]}
    was = policy.training
    policy.eval()
    try:
        with torch.autocast(cur[STATE_KEY].device.type, dtype=torch.bfloat16, enabled=use_amp):
            a_hat, _ = policy.model(both)
    finally:
        policy.train(was)
    a_hat = a_hat.float()
    B = cur[STATE_KEY].shape[0]
    a_cur, a_nxt = a_hat[:B], a_hat[B:]
    k = k.to(a_hat.device).long()
    idx = (k if sc.get("same_time", False) else k - 1).clamp(0, a_hat.shape[1] - 1)
    prev = a_cur[torch.arange(B, device=a_hat.device), idx]
    if sc.get("detach_prev", False):
        prev = prev.detach()
    diff = prev - a_nxt[:, 0]
    d = diff.pow(2).mean(-1) if sc.get("norm", "l1") == "l2" else diff.abs().mean(-1)
    return d, valid.to(a_hat.device).bool()


def masked_mean(d, valid):
    v = valid.float()
    return (d * v).sum() / v.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------------------------- save / log
def save_pretrained(dst: Path, policy, pre, post, meta: dict) -> None:
    """Write a LeRobot pretrained_model dir at dst. Files are swapped in from a temp dir; sub-directories of dst
    (e.g. output_dir/best) are kept."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    w = policy.config.pretrained_backbone_weights
    policy.config.pretrained_backbone_weights = None     # weights are in model.safetensors; loading must not download
    try:
        policy.save_pretrained(tmp)
    finally:
        policy.config.pretrained_backbone_weights = w
    pre.save_pretrained(tmp)
    post.save_pretrained(tmp)
    (tmp / "air_pnp_train.json").write_text(json.dumps(meta, indent=2))
    dst.mkdir(parents=True, exist_ok=True)
    for f in dst.iterdir():                   # old model files only; keep sub-dirs such as best/
        if f.is_file():
            f.unlink()
    for f in tmp.iterdir():
        f.rename(dst / f.name)
    tmp.rmdir()


def val_loss(policy, pre, prep, loader, max_batches: int | None, sc: dict | None = None) -> dict:
    """L1 on the action chunk in eval mode (VAE latent = 0, as at deployment), padded steps zeroed as in
    ACTPolicy.forward. Sample-weighted mean. max_batches None = the whole loader. Eval mode has no dropout,
    no VAE sampling and no augmentation, so with an unshuffled loader the value is deterministic.
    If the loader yields seam pairs (SeamPairs, deterministic k): also val_seam (mean seam distance over valid pairs,
    same definition as the training term) and val_seam_k<k> per k. val_l1 is computed from the t items only."""
    policy.eval()
    tot, n = 0.0, 0
    s_tot, s_n, per_k = 0.0, 0, {}
    with torch.no_grad():
        for i, b in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            b, nxt, sk, sv = split_seam(b)
            b = pre(prep(b, train=False))
            if nxt is not None:
                nb = pre(prep(nxt, train=False))
                d, v = seam_distance(policy, b, nb, sk, sv, sc or {}, use_amp=False)
                policy.eval()
                s_tot += float((d * v.float()).sum())
                s_n += int(v.sum())
                for kk in sk.unique().tolist():
                    m = (sk.to(v.device) == kk) & v
                    a, c = per_k.get(kk, (0.0, 0))
                    per_k[kk] = (a + float(d[m].sum()), c + int(m.sum()))
            b = dict(b)
            b["observation.images"] = [b[k] for k in policy.config.image_features]
            a_hat, _ = policy.model(b)
            l1 = (F.l1_loss(b[ACTION_KEY], a_hat, reduction="none") * ~b["action_is_pad"].unsqueeze(-1)).mean()
            bs = b[ACTION_KEY].shape[0]
            tot += l1.item() * bs
            n += bs
    policy.train()
    out = {"val_l1": tot / max(n, 1), "val_samples": n}
    if s_n:
        out["val_seam"] = s_tot / s_n
        out.update({f"val_seam_k{kk}": a / max(c, 1) for kk, (a, c) in sorted(per_k.items())})
    return out


def cycle(loader):
    while True:
        yield from loader


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. steps=300 act.chunk_size=60")
    ap.add_argument("--dataset", help="override cfg.dataset (dataset root)")
    ap.add_argument("--output-dir", help="override cfg.output_dir (final pretrained_model dir main/ loads)")
    ap.add_argument("--run-dir", help="override cfg.run_dir (step checkpoints, logs)")
    ap.add_argument("--resume", action="store_true", help="continue from run_dir/last")
    args = ap.parse_args()

    cfg = load_cfg(args.config, args.set)
    for k in ("dataset", "output_dir", "run_dir"):
        v = getattr(args, k)
        if v:
            cfg[k] = v
    root, out_dir, run_dir = rpath(cfg["dataset"]), rpath(cfg["output_dir"]), rpath(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_eps, val_eps, ep_info = split_episodes(root, cfg)
    fps = json.loads((root / "meta" / "info.json").read_text())["fps"]
    chunk = int(cfg["act"]["chunk_size"])
    delta = {ACTION_KEY: [i / fps for i in range(chunk)]}
    repo_id = cfg.get("repo_id", f"local/{root.name}")
    backend = cfg.get("video_backend", "torchcodec")
    ds_kw = dict(repo_id=repo_id, root=root, delta_timestamps=delta, video_backend=backend)
    ds_train = LeRobotDataset(episodes=train_eps, **ds_kw)
    ds_val = LeRobotDataset(episodes=val_eps, **ds_kw)

    feats = ds_train.meta.features
    rgb_keys, mask_keys = image_keys(cfg)
    missing = [k for k in rgb_keys + mask_keys + [STATE_KEY, ACTION_KEY] if k not in feats]
    if missing:
        raise SystemExit(f"dataset {root} lacks features {missing}")
    act_cfg = make_act_config(cfg, feats[STATE_KEY]["shape"][0], feats[ACTION_KEY]["shape"][0], device.type)
    policy = ACTPolicy(act_cfg).to(device)
    if cfg.get("init_from"):                 # start from a pretrained_model dir's weights (fine-tune probes); not --resume
        from safetensors.torch import load_file as _load_st
        sd = _load_st(str(rpath(cfg["init_from"]) / "model.safetensors"), device=str(device))
        missing, unexpected = policy.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(f"init_from {cfg['init_from']}: missing {missing[:5]} unexpected {unexpected[:5]}")
        print(f"init weights from {cfg['init_from']}")
    stats = resized_stats(ds_train.meta.stats, rgb_keys + mask_keys)
    rel = bool(cfg.get("relative_actions", False))
    if rel:        # normalizer stats of the relative targets (the policy outputs relative arm targets)
        stats[ACTION_KEY] = relative_action_stats(ds_train, chunk)
        print(f"relative_actions: arm dims 0..{REL_DIMS - 1} = action - chunk-start state; action mean "
              f"{np.round(stats[ACTION_KEY]['mean'], 4).tolist()} std {np.round(stats[ACTION_KEY]['std'], 4).tolist()}")
    pre, post = make_pre_post_processors(act_cfg, dataset_stats=stats)

    groups = policy.get_optim_params()          # [non-backbone, backbone(lr=lr_backbone)]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    step = 0
    best_val = math.inf
    last = run_dir / "last"
    if args.resume:
        st = torch.load(last / "training_state.pt", map_location=device, weights_only=False)
        policy.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        step = st["step"]
        best_val = st.get("best_val", math.inf)
        print(f"resumed from {last} at step {step} (best val_l1 {best_val:.4g})")

    # smaller image_hw than recorded -> resize in the workers (RAM); same size -> no wrapper (480x640 unchanged)
    # a camera subset also goes through the wrapper (it drops the unused image keys); all cameras at the recorded
    # size -> no wrapper, as before
    rec_hw = tuple(feats[rgb_keys[0]]["shape"][:2])
    small = tuple(cfg["image_hw"]) != rec_hw
    subset = len(rgb_keys) < len(RGB_KEYS)
    src_train, src_val = (Downscaled(ds_train, cfg["image_hw"], rgb_keys, mask_keys),
                          Downscaled(ds_val, cfg["image_hw"], rgb_keys, mask_keys)) if small or subset \
        else (ds_train, ds_val)
    # chunk-seam loss (default off). Train pairs only when weight > 0, so weight 0 = the plain path exactly.
    sc = dict(cfg.get("seam_loss") or {})
    seam_w = float(sc.get("weight", 0.0))
    if rel:            # chunk(t) and chunk(t+k) would be relative to different states: seam distance undefined
        if seam_w > 0:
            raise SystemExit("seam_loss.weight > 0 is not supported with relative_actions")
        sc["val"] = False
    if "ks" in sc:
        seam_ks = [int(k) for k in sc["ks"]]
        if any(not 1 <= k < chunk for k in seam_ks):
            raise SystemExit(f"seam_loss.ks must be in 1..chunk_size-1 ({chunk - 1}), got {seam_ks}")
    else:
        seam_ks = [k for k in (10, 15, 20, 30) if k < chunk]
    if seam_w > 0:
        src_train = SeamPairs(src_train, seam_ks, deterministic=False, keys=rgb_keys + mask_keys + [STATE_KEY])
    if sc.get("val", True):                  # val seam distance for every run (baseline included): deterministic k
        src_val = SeamPairs(src_val, seam_ks, deterministic=True, keys=rgb_keys + mask_keys + [STATE_KEY])
    nw = int(cfg.get("num_workers", 4))
    pf = int(cfg.get("prefetch_factor", 2))
    dl_train = torch.utils.data.DataLoader(src_train, shuffle=True, drop_last=True, batch_size=int(cfg["batch_size"]),
                                           num_workers=nw, pin_memory=device.type == "cuda",
                                           persistent_workers=nw > 0, prefetch_factor=pf if nw > 0 else None)
    # val: its own few workers, NOT persistent (they exit after each pass). Sharing the train settings started a
    # second full set of persistent prefetching workers at the first val and doubled RAM (killed 240x320 b32 runs).
    vnw = int(cfg.get("val_num_workers", 2))
    vl_kw = dict(batch_size=int(cfg["batch_size"]), num_workers=vnw, pin_memory=device.type == "cuda",
                 persistent_workers=False, prefetch_factor=pf if vnw > 0 else None)
    val_full = bool(cfg.get("val_full", True))
    if val_full:      # every val frame, dataset order -> deterministic, comparable across steps and runs
        dl_val = torch.utils.data.DataLoader(src_val, shuffle=False, drop_last=False, **vl_kw)
    else:             # quick estimate: val_batches random batches
        dl_val = torch.utils.data.DataLoader(src_val, shuffle=True, drop_last=False,
                                             generator=torch.Generator().manual_seed(seed), **vl_kw)
    prep = Prep(cfg, device)

    steps, log_every = int(cfg["steps"]), int(cfg.get("log_every", 50))
    val_every, save_every = int(cfg.get("val_every", 500)), int(cfg.get("save_every", 5000))
    val_batches = None if val_full else int(cfg.get("val_batches", 20))
    clip = float(cfg.get("grad_clip_norm", 10.0))
    use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"

    meta = {"config": cfg, "dataset": str(root), "fps": fps, "train_episodes": train_eps,
            "val_episodes": val_eps, "episodes": ep_info, "train_frames": ds_train.num_frames,
            "val_frames": ds_val.num_frames, "video_backend": backend}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"dataset {root.name}: {ep_info['success']}/{ep_info['total']} successful episodes "
          f"(dropped {ep_info['failed']}); train {len(train_eps)} eps / {ds_train.num_frames} frames, "
          f"val {len(val_eps)} eps {val_eps} / {ds_val.num_frames} frames")
    print(f"ACT {n_params / 1e6:.1f}M params, chunk {chunk}, n_action_steps {act_cfg.n_action_steps}, "
          f"images {tuple(cfg['image_hw'])} {[k.split('.')[-1] for k in rgb_keys + mask_keys]}, batch {cfg['batch_size']}, steps {steps}, device {device}")

    log_f = (run_dir / "train_log.jsonl").open("a")
    policy.train()
    it = cycle(dl_train)
    t0, t_data, t_win = time.time(), 0.0, time.time()
    agg = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0, "seam": 0.0, "n": 0}
    while step < steps:
        td = time.time()
        b = next(it)
        t_data += time.time() - td
        b, nxt, sk, sv = split_seam(b)
        b = pre(prep(b, train=True))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, ld = policy.forward(b)
        if nxt is not None:                  # seam_w > 0
            nb = pre(prep(nxt, train=True))
            d, v = seam_distance(policy, b, nb, sk, sv, sc, use_amp)
            seam = masked_mean(d, v)
            loss = loss + seam_w * seam
            agg["seam"] += seam.item()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        agg["loss"] += loss.item()
        agg["l1_loss"] += ld["l1_loss"]
        agg["kld_loss"] += ld.get("kld_loss", 0.0)
        agg["n"] += 1

        rec = None
        if step % log_every == 0 or step == steps:
            n = agg["n"]
            dt = time.time() - t_win
            rec = {"step": step, "loss": agg["loss"] / n, "l1": agg["l1_loss"] / n, "kld": agg["kld_loss"] / n,
                   "grad_norm": float(gn), "s_per_step": dt / n, "data_frac": t_data / max(dt, 1e-9),
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0}
            if seam_w > 0:
                rec["seam"] = agg["seam"] / n          # unweighted seam distance (train batches, z = 0)
            agg = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0, "seam": 0.0, "n": 0}
            t_win, t_data = time.time(), 0.0
        if step % val_every == 0 or step == steps:
            rec = rec or {"step": step}
            rec.update(val_loss(policy, pre, prep, dl_val, val_batches, sc))
            if cfg.get("keep_best", True) and rec["val_l1"] < best_val:
                best_val = rec["val_l1"]
                save_pretrained(out_dir / "best", policy, pre, post,
                                {**meta, "step": step, "val_l1": best_val, "val_full": val_full})
                rec["best"] = True
        if rec:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
        if step % save_every == 0 or step == steps:
            m = {**meta, "step": step}
            save_pretrained(run_dir / f"{step:06d}" / "pretrained_model", policy, pre, post, m)
            last.mkdir(exist_ok=True)
            torch.save({"model": policy.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "best_val": best_val},
                       last / "training_state.pt")
            print(f"saved step {step} -> {run_dir / f'{step:06d}'}", flush=True)

    save_pretrained(out_dir, policy, pre, post, {**meta, "step": step})
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min; last policy -> {out_dir}, "
          f"best (val_l1 {best_val:.4g}) -> {out_dir / 'best'}")


if __name__ == "__main__":
    main()
