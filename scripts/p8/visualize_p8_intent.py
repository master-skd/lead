"""Offline P8 intent visualization: mode attention over Qwen tokens + gate/swap counterfactuals.

Per frame, runs the trained P8 planner three times on the same TFv6 inputs:
  normal  - the frame's own Qwen hidden states
  gate0   - intent residual removed (query gate forced to ~0)
  swap    - Qwen hidden states of another selected frame (own navigation/speed kept)
and writes <frame>.png (attention on the strip, attention share, K routes, counterfactual routes),
<frame>_modes.png (attention of every mode) and metrics.jsonl.

Run from the repository root, e.g.
  python scripts/p8/visualize_p8_intent.py \
      --checkpoint outputs/local_training/p8_hidden_full_posttrain/model_0030.pth \
      --out-dir outputs/p8_intent_viz
"""
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lead.data_loader.carla_dataset import CARLAData
from lead.inference.qwendrive_intent_client import NAV_COMMANDS
from lead.tfv6.hidden_state_cache import HiddenStateCache
from lead.tfv6.semantic_intent_cache import image_key
from lead.training.config_training import TrainingConfig
from lead.training.mixed_training_utils import mixed_data_collate_fn
from lead.training.training_utils import create_model

VIEW_NAMES = ["front", "left", "right", "text"]
# Strip layout is left | front | right; view ids are 0=front, 1=left, 2=right (split_views order).
VIEW_COLUMN = {0: 1, 1: 0, 2: 2}
GRID = 12  # 384 px view / 32 px per merged Qwen token


def pick_frames(manifest, per_scenario, seed):
    """One mid-route frame for `per_scenario` random routes of every scenario."""
    routes = defaultdict(list)
    with open(manifest) as stream:
        for line in stream:
            key = json.loads(line)["image_key"]
            scenario, route = key.split("/")[:2]
            routes[(scenario, route)].append(key)
    by_scenario = defaultdict(list)
    for (scenario, route), keys in routes.items():
        by_scenario[scenario].append(sorted(keys))
    rng = random.Random(seed)
    frames = []
    for scenario in sorted(by_scenario):
        for keys in rng.sample(by_scenario[scenario], min(per_scenario, len(by_scenario[scenario]))):
            frames.append(keys[len(keys) // 2])
    return frames


def capture_attention(encoder):
    """Return a list that receives [B, heads, K, L] attention weights on every encoder call."""
    store = []

    def pre_hook(_module, args, kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        return args, kwargs

    def hook(_module, _args, output):
        store.append(output[1].detach().float().cpu())

    encoder.cross_attention.register_forward_pre_hook(pre_hook, with_kwargs=True)
    encoder.cross_attention.register_forward_hook(hook)
    return store


def run(model, batch, hidden, config):
    data = dict(batch)
    data.update({k: torch.from_numpy(v).to(config.device) for k, v in hidden.items()})
    data["iteration"] = 0
    data["training_step"] = 0
    # Same mixed precision as training: the backbone casts inputs to config.torch_float_type.
    with torch.no_grad(), torch.autocast(device_type=config.device.type, dtype=config.torch_float_type,
                                         enabled=config.use_mixed_precision_training):
        model(data=data)
    conf = data["route_conf"][0].float().softmax(-1).cpu().numpy()
    pick = int(conf.argmax())
    return dict(routes=data["route_multimodal"][0].float().cpu().numpy(), conf=conf, pick=pick,
                speeds=data["target_speed_multimodal_scalar"][0].float().cpu().numpy())


def attention_maps(weights, view_ids):
    """weights [K, L] -> per-mode 12x36 strip maps and front/left/right/text shares."""
    maps, shares = [], []
    for w in weights:
        strip = np.zeros((GRID, 3 * GRID))
        for view, column in VIEW_COLUMN.items():
            values = w[view_ids == view]
            strip[:, column * GRID:(column + 1) * GRID] = values.reshape(GRID, GRID)
        maps.append(strip)
        shares.append([float(w[view_ids == v].sum()) for v in range(4)])
    return np.stack(maps), np.asarray(shares)


def route_shift(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean())


def plot_routes(ax, result, gt, title):
    cmap = plt.get_cmap("viridis")
    for k, route in enumerate(result["routes"]):
        selected = k == result["pick"]
        ax.plot(route[:, 1], route[:, 0], color=cmap(result["conf"][k] / result["conf"].max()),
                lw=3 if selected else 1.2, alpha=1 if selected else 0.6,
                label=f"mode {k}: p={result['conf'][k]:.2f}, v={result['speeds'][k]:.1f} m/s" + (" *" if selected else ""))
    ax.plot(gt[:, 1], gt[:, 0], "k--", lw=1.2, label="GT route")
    ax.set_title(title)
    ax.set_xlabel("y (m)")
    ax.set_ylabel("x forward (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7, loc="upper left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--hidden-cache", default="data/p8/hidden_cache_full")
    ap.add_argument("--manifest", default="data/p8/hidden_manifest_full.jsonl")
    ap.add_argument("--frames", type=Path, help="text file of image keys; default picks frames per scenario")
    ap.add_argument("--per-scenario", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/p8_intent_viz"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = (args.frames.read_text().split() if args.frames
              else pick_frames(args.manifest, args.per_scenario, args.seed))
    frame_file = args.out_dir / "frames.txt"
    frame_file.write_text("\n".join(frames) + "\n")

    os.environ.pop("LEAD_TRAINING_CONFIG", None)
    loaded = json.loads((args.checkpoint.parent / "config.json").read_text())
    loaded.update(logdir=str(args.out_dir), load_file=None, planner_frame_manifest=str(frame_file),
                  use_sensor_perburtation=False, hidden_intent_cache=None, hidden_intent_cache_perturbated=None)
    config = TrainingConfig(loaded)
    device = config.device

    model = create_model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True), strict=True)
    model.eval()
    decoder = model.planning_decoder
    attention = capture_attention(decoder.hidden_intent_encoder)
    gate_logit = decoder.semantic_query_gate_logit.data.clone()
    print(f"learned intent gate = {float(gate_logit.sigmoid()):.3f}")

    print("building dataset index ...", flush=True)
    # random=True is required: CARLAData applies planner_frame_manifest only in its shuffled path.
    dataset = CARLAData(root=config.carla_data, config=config, random=True)
    dataset.image_augmenter_func = lambda image: image  # evaluation view: no color augmentation
    cache = HiddenStateCache(args.hidden_cache)
    print(f"dataset entries for selected frames: {len(dataset)}", flush=True)

    wanted = set(frames)
    samples = {}
    for i in range(len(dataset)):
        key = image_key(os.fsdecode(dataset.images[i]))
        if key in wanted and key not in samples:
            samples[key] = dataset[i]
    order = [key for key in frames if key in samples]
    print(f"loaded {len(order)}/{len(frames)} frames", flush=True)

    hidden = {}
    for key in order:
        sample = samples[key]
        hidden[key] = cache.generate_batch([key], [NAV_COMMANDS[int(np.argmax(sample["command"]))]],
                                           [float(sample["speed"])])

    with open(args.out_dir / "metrics.jsonl", "w") as metrics:
        for index, key in enumerate(order):
            sample = samples[key]
            batch = mixed_data_collate_fn([sample])
            donor = order[(index + 1) % len(order)]

            attention.clear()
            normal = run(model, batch, hidden[key], config)
            weights = attention[0][0].mean(0).numpy()  # heads averaged -> [K, L]
            view_ids = hidden[key]["qwen_view_ids"][0]
            valid = hidden[key]["qwen_token_mask"][0]
            maps, shares = attention_maps(weights[:, valid], view_ids[valid])

            decoder.semantic_query_gate_logit.data.fill_(-1e4)
            gate0 = run(model, batch, hidden[key], config)
            decoder.semantic_query_gate_logit.data.copy_(gate_logit)
            swap = run(model, batch, hidden[donor], config)

            gt = batch["route"][0].float().numpy()
            sel = normal["pick"]
            record = dict(
                frame=key, navigation=NAV_COMMANDS[int(np.argmax(sample["command"]))], speed=float(sample["speed"]),
                picked_mode=sel, conf=normal["conf"].round(3).tolist(), mode_speeds=normal["speeds"].round(2).tolist(),
                attention_share=dict(zip(VIEW_NAMES, shares[sel].round(3).tolist())),
                route_error_to_gt=route_shift(normal["routes"][sel], gt),
                gate0=dict(picked_mode=gate0["pick"], route_shift=route_shift(normal["routes"][sel], gate0["routes"][gate0["pick"]]),
                           speed_change=float(gate0["speeds"][gate0["pick"]] - normal["speeds"][sel])),
                swap=dict(donor=donor, picked_mode=swap["pick"],
                          route_shift=route_shift(normal["routes"][sel], swap["routes"][swap["pick"]]),
                          speed_change=float(swap["speeds"][swap["pick"]] - normal["speeds"][sel])),
                mode_spread=float(np.mean([route_shift(a, b) for a in normal["routes"] for b in normal["routes"]])),
            )
            metrics.write(json.dumps(record) + "\n")

            strip = np.asarray(Image.open(Path(config.carla_data) / key).convert("RGB"))
            name = key.replace("/", "__").removesuffix(".jpg")

            fig = plt.figure(figsize=(18, 11))
            grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.4])
            ax = fig.add_subplot(grid[0, :])
            ax.imshow(strip)
            ax.imshow(maps[sel], cmap="jet", alpha=0.45, extent=(0, strip.shape[1], strip.shape[0], 0),
                      interpolation="bilinear")
            ax.set_title(f"{key} | nav={record['navigation']} v={record['speed']:.1f} m/s | "
                         f"mode {sel} attention (image tokens; text share {shares[sel][3]:.2f})")
            ax.axis("off")
            ax = fig.add_subplot(grid[1, 0])
            bottom = np.zeros(len(shares))
            for v, label in enumerate(VIEW_NAMES):
                ax.bar(range(len(shares)), shares[:, v], bottom=bottom, label=label)
                bottom += shares[:, v]
            ax.set_xticks(range(len(shares)), [f"{k}{'*' if k == sel else ''}" for k in range(len(shares))])
            ax.set_xlabel("mode (* = selected)")
            ax.set_ylabel("attention share")
            ax.legend(fontsize=8)
            plot_routes(fig.add_subplot(grid[1, 1]), normal, gt, "K routes (color = confidence)")
            ax = fig.add_subplot(grid[1, 2])
            for result, style, label in ((normal, "-", "normal"), (gate0, "--", "gate = 0"), (swap, ":", "swapped Qwen")):
                route = result["routes"][result["pick"]]
                ax.plot(route[:, 1], route[:, 0], style, lw=2,
                        label=f"{label}: mode {result['pick']}, v={result['speeds'][result['pick']]:.1f} m/s")
            ax.plot(gt[:, 1], gt[:, 0], "k--", lw=1, alpha=0.5, label="GT route")
            ax.set_title(f"counterfactual (shift gate0 {record['gate0']['route_shift']:.2f} m, "
                         f"swap {record['swap']['route_shift']:.2f} m)")
            ax.set_xlabel("y (m)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(fontsize=7, loc="upper left")
            fig.tight_layout()
            fig.savefig(args.out_dir / f"{name}.png", dpi=110)
            plt.close(fig)

            fig, axes = plt.subplots(len(maps), 1, figsize=(12, 2.2 * len(maps)))
            for k, (ax, attention_map) in enumerate(zip(axes, maps, strict=True)):
                ax.imshow(strip)
                ax.imshow(attention_map, cmap="jet", alpha=0.45, extent=(0, strip.shape[1], strip.shape[0], 0),
                          interpolation="bilinear")
                ax.set_title(f"mode {k}{' (selected)' if k == sel else ''}: p={normal['conf'][k]:.2f} "
                             f"v={normal['speeds'][k]:.1f} | share front/left/right/text = "
                             + "/".join(f"{s:.2f}" for s in shares[k]), fontsize=9)
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(args.out_dir / f"{name}_modes.png", dpi=90)
            plt.close(fig)
            print(f"[{index + 1}/{len(order)}] {key} pick={sel} gate0 shift={record['gate0']['route_shift']:.2f} m "
                  f"swap shift={record['swap']['route_shift']:.2f} m")
    cache.close()
    print(f"wrote {len(order)} frames to {args.out_dir}")


if __name__ == "__main__":
    main()
