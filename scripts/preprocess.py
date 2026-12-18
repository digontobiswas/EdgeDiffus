"""nuPlan .db  ->  per-scenario .npz cache, using the teacher's own DataProcessor.

    # training subset (deterministic shuffle, then the first --total scenarios)
    python scripts/preprocess.py --split train --total 200000 --workers 36
    # evaluation scenarios (tokens from the official Val14 / Test14-hard filters)
    python scripts/preprocess.py --split val14
    python scripts/preprocess.py --split test14-hard
    # quick pilot on nuPlan mini
    python scripts/preprocess.py --split mini --total 5000

Paths come from the environment (setup/env.sh): NUPLAN_DATA_ROOT, NUPLAN_MAPS_ROOT,
EDGEDIFFUS_CACHE, DIFFUSION_PLANNER_ROOT, TEACHER_DIR. Existing .npz files are
skipped, so an interrupted job can simply be resubmitted. Large training sets
can be split over a SLURM array with --num-shards / --shard-id.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from types import SimpleNamespace

import yaml

SPLITS = {
    # split: (db sub-folder under NUPLAN_DATA_ROOT, filter yaml, scenario mapping yaml)
    "train": ("nuplan-v1.1/trainval", None, None),
    "val14": ("nuplan-v1.1/trainval", "val14.yaml", "nuplan_scenario_mapping.yaml"),
    "test14-hard": ("nuplan-v1.1/test", "test14-hard.yaml", "nuplan_challenge_scenario_mapping.yaml"),
    "test14-random": ("nuplan-v1.1/test", "test14-random.yaml", "nuplan_challenge_scenario_mapping.yaml"),
    "mini": ("nuplan-v1.1/splits/mini", None, None),
}

_SCENARIOS = []  # filled before forking workers


def env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"environment variable {name} is not set; source setup/env.sh first")
    return value


def processor_config(save_path: str) -> SimpleNamespace:
    with open(os.path.join(env("TEACHER_DIR"), "args.json"), "r", encoding="utf-8") as f:
        a = json.load(f)
    return SimpleNamespace(save_path=save_path, agent_num=a["agent_num"], static_objects_num=a["static_objects_num"],
                           lane_len=a["lane_len"], lane_num=a["lane_num"], route_len=a["route_len"],
                           route_num=a["route_num"])


def load_filter_yaml(name: str) -> dict:
    import diffusion_planner
    path = os.path.join(os.path.dirname(diffusion_planner.__file__), "config", "scenario_filter", name)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_mapping(name: str):
    import nuplan
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
    path = os.path.join(os.path.dirname(nuplan.__file__), "planning", "script", "config", "common",
                        "scenario_builder", "scenario_mapping", name)
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return ScenarioMapping(d["scenario_map"], d.get("subsample_ratio_override"))


def build_filter(split: str, args):
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    _, fyaml, _ = SPLITS[split]
    if fyaml is None:
        log_names = None
        if split == "train":
            lst = os.path.join(env("DIFFUSION_PLANNER_ROOT"), "nuplan_train.json")
            with open(lst, "r", encoding="utf-8") as f:
                log_names = json.load(f)
        return ScenarioFilter(scenario_types=None, scenario_tokens=None, log_names=log_names, map_names=None,
                              num_scenarios_per_type=None, limit_total_scenarios=None, timestamp_threshold_s=None,
                              ego_displacement_minimum_m=None, expand_scenarios=True, remove_invalid_goals=False,
                              shuffle=False)
    y = load_filter_yaml(fyaml)
    return ScenarioFilter(scenario_types=y.get("scenario_types"), scenario_tokens=y.get("scenario_tokens"),
                          log_names=None, map_names=None, num_scenarios_per_type=None,
                          limit_total_scenarios=None, timestamp_threshold_s=y.get("timestamp_threshold_s"),
                          ego_displacement_minimum_m=None, expand_scenarios=False,
                          remove_invalid_goals=bool(y.get("remove_invalid_goals", True)), shuffle=False)


def _work(chunk_ids):
    from diffusion_planner.data_process.data_processor import DataProcessor
    cfg = processor_config(_WORK_DIR)
    proc = DataProcessor(cfg)
    done = failed = 0
    for i in chunk_ids:
        sc = _SCENARIOS[i]
        try:
            proc.work([sc])
            done += 1
        except Exception as exc:  # a few nuPlan scenarios have broken maps/routes
            failed += 1
            print(f"skip {getattr(sc, 'token', '?')}: {exc!r}", flush=True)
    return done, failed


def write_list(out_dir: str) -> int:
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".npz"))
    with open(os.path.join(out_dir, "list.json"), "w", encoding="utf-8") as f:
        json.dump(files, f)
    return len(files)


def main() -> None:
    global _WORK_DIR
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=sorted(SPLITS), required=True)
    p.add_argument("--total", type=int, default=None, help="max scenarios (train/mini)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--out", default=None, help="output dir (default $EDGEDIFFUS_CACHE/<split>)")
    p.add_argument("--list-only", action="store_true", help="only (re)write list.json")
    args = p.parse_args()

    out_dir = args.out or os.path.join(env("EDGEDIFFUS_CACHE"), args.split)
    os.makedirs(out_dir, exist_ok=True)
    _WORK_DIR = out_dir
    if args.list_only:
        print(f"{write_list(out_dir)} scenes listed in {out_dir}/list.json")
        return

    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

    sub, _, mapping_yaml = SPLITS[args.split]
    data_root = os.path.join(env("NUPLAN_DATA_ROOT"), sub)
    if not os.path.isdir(data_root):
        sys.exit(f"{data_root} does not exist; run setup/check_data.sh / download_nuplan.sh first")
    mapping = load_mapping(mapping_yaml) if mapping_yaml else None
    builder = NuPlanScenarioBuilder(data_root, env("NUPLAN_MAPS_ROOT"), None, None, "nuplan-maps-v1.0",
                                    scenario_mapping=mapping)
    t0 = time.time()
    worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=args.workers)
    scenarios = builder.get_scenarios(build_filter(args.split, args), worker)
    del worker
    print(f"{len(scenarios)} scenarios found in {time.time() - t0:.0f}s", flush=True)

    if args.split in ("train", "mini"):
        random.Random(args.seed).shuffle(scenarios)
        if args.total:
            scenarios = scenarios[: args.total]
    scenarios = scenarios[args.shard_id::args.num_shards]
    existing = set(os.listdir(out_dir))
    todo = [s for s in scenarios if f"{getattr(s, '_map_name', '')}_{s.token}.npz" not in existing]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(scenarios)} scenarios, {len(todo)} to process",
          flush=True)

    _SCENARIOS.extend(todo)
    ids = list(range(len(todo)))
    chunks = [ids[i::max(args.workers, 1) * 4] for i in range(max(args.workers, 1) * 4)]
    ctx = mp.get_context("fork")
    done = failed = 0
    with ctx.Pool(args.workers) as pool:
        for d, f in pool.imap_unordered(_work, [c for c in chunks if c]):
            done, failed = done + d, failed + f
            print(f"processed {done}/{len(todo)} (failed {failed}) in {time.time() - t0:.0f}s", flush=True)
    if args.num_shards == 1:
        print(f"{write_list(out_dir)} scenes listed in {out_dir}/list.json")
    else:
        print("sharded run: write the list after all shards with --list-only")


if __name__ == "__main__":
    _WORK_DIR = ""
    main()
