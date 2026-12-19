"""Merge record_demos.py shards into one LeRobot dataset (+ our side files).

    ~/miniconda3/envs/air-pnp-train/bin/python scripts/merge_demos.py --out data/act_grasp data/shards/act_grasp_s{0,1,2,3}

LeRobot part: lerobot.datasets.aggregate.aggregate_datasets (v0.5.1); episodes keep the shard order, so the merged
episode_index = shard offset + shard episode_index.
Side files:
  meta/air_pnp_episodes.jsonl  rows re-indexed (episode_index), plus "shard" and "shard_episode_index"
  meta/air_pnp_info.json       shard 0's info + shard list, summed skipped_setups (all shards must share policy, fps
                               and env.yaml hash)
  meta/air_pnp_env.yaml        copied from shard 0
Refuses to merge shards with overlapping scene seeds.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help="shard dataset dirs, in order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    shards = [Path(s) for s in args.shards]
    out = Path(args.out)
    infos = [json.loads((s / "meta" / "air_pnp_info.json").read_text()) for s in shards]
    rows = [[json.loads(l) for l in (s / "meta" / "air_pnp_episodes.jsonl").read_text().splitlines()] for s in shards]

    # --- compatibility
    for k in ("policy", "fps", "env_yaml_sha256", "config_overrides", "mask_storage"):
        vals = {json.dumps(i.get(k)) for i in infos}
        if len(vals) != 1:
            sys.exit(f"shards differ in {k}: {vals}")
    seeds = [m["seed"] for r in rows for m in r]
    if len(seeds) != len(set(seeds)):
        sys.exit("shards share scene seeds; record them with disjoint --seed ranges")
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists; pass --overwrite")
        shutil.rmtree(out)

    # --- LeRobot data + videos + metadata + stats
    from lerobot.datasets.aggregate import aggregate_datasets
    aggregate_datasets(repo_ids=[f"local/{s.name}" for s in shards], aggr_repo_id=f"local/{out.name}",
                       roots=shards, aggr_root=out)

    # --- side files
    merged, off = [], 0
    for k, (s, r) in enumerate(zip(shards, rows)):
        for m in r:
            m = dict(m)
            m["shard"], m["shard_episode_index"] = s.name, m["episode_index"]
            m["episode_index"] = off + m["shard_episode_index"]
            merged.append(m)
        off += len(r)
    (out / "meta" / "air_pnp_episodes.jsonl").write_text("".join(json.dumps(m) + "\n" for m in merged))
    info = dict(infos[0])
    skips = {}
    for i in infos:
        for why, n in i.get("skipped_setups", {}).items():
            skips[why] = skips.get(why, 0) + n
    info.update(skipped_setups=skips, seed0=None,
                shards=[{"name": s.name, "episodes": len(r), "seed0": i.get("seed0"),
                         "seeds": [min(m["seed"] for m in r), max(m["seed"] for m in r)] if r else None}
                        for s, r, i in zip(shards, rows, infos)])
    (out / "meta" / "air_pnp_info.json").write_text(json.dumps(info, indent=1))
    shutil.copy(shards[0] / "meta" / "air_pnp_env.yaml", out / "meta" / "air_pnp_env.yaml")

    n_ok = sum(m["success"] for m in merged)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"merged {len(shards)} shards -> {out}: {len(merged)} episodes, success {n_ok}/{len(merged)}, "
          f"frames {sum(m['n_frames'] for m in merged)}, {size / 1e6:.1f} MB, skipped setups {skips}")


if __name__ == "__main__":
    main()
