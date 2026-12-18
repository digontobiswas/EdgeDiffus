import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import diffusion_planner  # noqa: F401
    HAVE_TEACHER = True
except ImportError:
    HAVE_TEACHER = False

needs_teacher = pytest.mark.skipif(not HAVE_TEACHER, reason="Diffusion-Planner package not installed")


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """Tiny random teacher + a prepared synthetic batch (CPU)."""
    if not HAVE_TEACHER:
        pytest.skip("Diffusion-Planner package not installed")
    from edgediffus.data.dataset import collate_scenes, prepare_batch
    from edgediffus.data.synthetic import make_scene, tiny_args, write_tiny_teacher
    from edgediffus.teacher import load_teacher

    d = tmp_path_factory.mktemp("teacher")
    paths = write_tiny_teacher(str(d), seed=0)
    model, cfg = load_teacher(paths["args"], paths["ckpt"], torch.device("cpu"))
    rng = np.random.default_rng(0)
    args = tiny_args()
    items = []
    for _ in range(4):
        s = make_scene(rng, args)
        items.append({
            "ego_current_state": s["ego_current_state"], "ego_future": s["ego_agent_future"],
            "neighbor_agents_past": s["neighbor_agents_past"], "neighbors_future": s["neighbor_agents_future"],
            "lanes": s["lanes"], "lanes_speed_limit": s["lanes_speed_limit"],
            "lanes_has_speed_limit": s["lanes_has_speed_limit"], "route_lanes": s["route_lanes"],
            "route_lanes_speed_limit": s["route_lanes_speed_limit"],
            "route_lanes_has_speed_limit": s["route_lanes_has_speed_limit"],
            "static_objects": s["static_objects"], "token": s["token"], "map_name": s["map_name"],
        })
    prep = prepare_batch(collate_scenes(items), cfg.observation_normalizer, torch.device("cpu"))
    return {"model": model, "cfg": cfg, "prep": prep, "paths": paths}
