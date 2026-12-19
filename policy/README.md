# policy/: ACT training (ACT-grasp, ACT-place)

One script trains both policies; only the config differs.

| Policy | Config | Dataset | Final checkpoint (main/ loads it) |
|---|---|---|---|
| ACT-grasp (flow.md step 3) | `policy/configs/grasp.yaml` | `data/act_grasp` | `checkpoints/act/grasp/` |
| ACT-place (flow.md step 6) | `policy/configs/place.yaml` | `data/act_place` | `checkpoints/act/place/` |

Settings: `private/model.md` (user decisions). Data format: `docs/act_data_spec.md`. Env: `air-pnp-train` (README "학습 환경").

## Commands

Run from the repo root.

```bash
PY=~/miniconda3/envs/air-pnp-train/bin/python

# full runs
$PY policy/train_act.py --config policy/configs/grasp.yaml
$PY policy/train_act.py --config policy/configs/place.yaml

# continue an interrupted run (from run_dir/last/training_state.pt)
$PY policy/train_act.py --config policy/configs/grasp.yaml --resume

# smoke test on the 10-episode test set; keep it OUT of checkpoints/act/grasp
$PY policy/train_act.py --config policy/configs/grasp.yaml --dataset data/act_grasp_test \
    --output-dir /tmp/act_smoke/grasp --run-dir /tmp/act_smoke/run \
    --set steps=300 batch_size=8 num_workers=4 log_every=25 val_every=50 val_batches=10 save_every=300

# use the trained policies in the pipeline
$PY main/run_pipeline.py --color red --policy-mode act
```

`--set key=value ...` overrides any config key; nested keys use dots, e.g. `act.n_action_steps=1 act.temporal_ensemble_coeff=0.01`.
`--dataset`, `--output-dir` and `--run-dir` override the paths.
`TORCH_HOME` defaults to `checkpoints/torch_home`, so the ImageNet ResNet18 loads offline, and `HF_HUB_OFFLINE=1` is set.

## What the script does

1. **Episodes.** It reads `meta/air_pnp_episodes.jsonl` and keeps only `success: true`. An episode missing from that file is dropped too. It holds out `val_fraction` (5%, at least `val_min`) of the successful episodes for validation, using `val_seed`. The split is written to `run_dir/run_meta.json`.
2. **Inputs.** `observation.images.{overview, wrist, overview_mask, wrist_mask}` and `observation.state` (6) go in; `action` (6) comes out, as a chunk of `act.chunk_size` steps: grasp 60 (2 s at 30 fps; n_action_steps 30), place 30 (1 s; n_action_steps 15, must be ≤ 30). The chunk runs past the episode end on the last frames; those targets are padding (`action_is_pad`), excluded from the loss: grasp 23.4% (126-frame episodes, chunk 60), place 25.4% (57 frames, chunk 30; it was 51.7% at chunk 60). `debug.*` keys are ignored.
3. **Per batch, on the GPU:**
   - Images stay at the recorded 480×640 (`image_hw: [480, 640]`, as `private/model.md` requires). A smaller `image_hw` resizes them inside the DataLoader workers (`Downscaled`): masks > 0.5 → area → > 0.5, RGB antialiased bilinear. Resizing in the workers keeps worker RAM and pinned memory ~4× smaller at 240×320.
   - Masks are thresholded > 0.5 (> 127; AV1 is lossy) and stay 3-channel. They never get color jitter.
   - Mask noise (training only, per sample, p 0.5): dilate or erode by up to `max_morph_px` = 3 px, then shift by up to `max_shift_px` = 2 px in x and y, with zero fill. This prepares the policy for HSV mask errors at run time.
   - RGB, training only: `color_jitter` per sample with p 0.8 (brightness, contrast, saturation ±0.15; no hue).
   - Then LeRobot's ACT preprocessor normalizes everything with mean/std from the dataset's `meta/stats.json`.
4. **Model.** LeRobot `ACTPolicy` (ResNet18 ImageNet backbone, VAE, 51.6M parameters). AdamW with `lr` 1e-4, and `lr_backbone` 1e-5 for the ResNet. Gradients are clipped at 10.
5. **Logging.** `run_dir/train_log.jsonl` and stdout. Every `log_every` steps: train loss (L1 + kl_weight·KL), l1, kld, grad_norm, s/step, the fraction of time spent waiting for data, and peak GPU memory. Every `val_every` steps: `val_l1`, the chunk L1 on the held-out episodes in eval mode (VAE latent = 0, as at deployment, no augmentation).
   - With `val_full: true` (the default), it covers every val frame in dataset order, so the number is deterministic and comparable across steps and runs. A reload of the same checkpoint gives the identical value.
   - With `val_full: false`, it uses `val_batches` random batches.
6. **Saving.**
   - Every `save_every` steps: `run_dir/NNNNNN/pretrained_model/`, and `run_dir/last/training_state.pt` for `--resume`.
   - `keep_best: true`: whenever `val_l1` hits a new low, that model is written to `output_dir/best/`.
   - At the end: the last-step model goes to `output_dir` itself (`checkpoints/act/grasp` or `checkpoints/act/place`; this is what `main/` loads), and `best/` is kept. To deploy the best one instead, copy `best/*` over it.
   - A pretrained_model dir has the LeRobot layout: `config.json`, `model.safetensors`, `policy_preprocessor.json` + `.safetensors`, `policy_postprocessor.json` + `.safetensors`, plus `air_pnp_train.json` (our config, split and step).
   - The saved config gives the image size, (3, 480, 640). `main/policies.py` `ACTPolicyRunner.image_hw` reads it, and `run_pipeline` renders the cameras at that size.
   - The saved config has `pretrained_backbone_weights: null`, because the trained backbone is in `model.safetensors`. So loading a checkpoint (ACTPolicyRunner, any env, any `TORCH_HOME`) never tries to fetch ImageNet weights. Only training builds the backbone from `checkpoints/torch_home`.

## GPU budget (480×640, fp32, measured on the 10-episode test set)

| batch | peak allocated | s/step |
|---|---|---|
| 4 | 4.75 GB (bf16 autocast: 4.60) | ~0.13 |
| 8 | 8.80 GB | ~0.21–0.32 |

- Memory is about 0.7 GB plus 1.0 GB per sample. Batch 16 ran out of memory while the recording processes were rendering.
- On a free 16 GB GPU, the most that fits is about batch 12.
- The configs use batch 8: 100k steps for grasp (~7.5 h) and 60k for place (~4.5 h). `private/model.md` has the final numbers.

## DataLoader RAM

Workers decode 4 AV1 streams per sample at 480×640 (float32, ~3.7 MB per image). RAM ≈ `num_workers` × `prefetch_factor` × batch × 4 images, before the worker resize. The val loader has its own `val_num_workers` (2), which are not persistent: when it shared the train settings, the first val started a second full set of persistent workers, doubled RAM, and the 240×320 b32 runs were killed.

## Video decoding

`video_backend: torchcodec` (default). In `air-pnp-train`, torchcodec is the **CPU** build `0.10.0` from PyPI, which uses the system FFmpeg 6.1 (libavutil 58).
The CUDA build `0.10.0+cu128` needs NVIDIA NPP (`libnppicc.so.12`), which is not installed, so every `libtorchcodec_core*.so` failed to load.
Decoding runs in the DataLoader workers on the CPU either way.
`video_backend: pyav` also works (tested): 109 ms vs 74 ms per sample (4 streams, one worker). With 8 workers either backend keeps up with batch 8 (~31 samples/s), so falling back costs no training speed.

## Not done here

- No `lerobot-train` CLI. Its `image_transforms` would jitter the masks too, and it has no success filter or held-out split.
- No rollout evaluation during training. Run `main/run_pipeline.py --policy-mode act` on the final checkpoint.
