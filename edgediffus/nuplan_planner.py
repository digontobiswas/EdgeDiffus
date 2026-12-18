"""nuPlan closed-loop planner wrapping the teacher or any (quantised) student.

Used by the official nuPlan simulator (slurm/50_closed_loop.slurm) to get CLS-NR
/ CLS-R on Val14 and Test14-hard. Feature extraction is the teacher's own
``DataProcessor.observation_adapter``, so student and teacher see identical inputs.
"""
from __future__ import annotations

import warnings
from typing import List, Type

import numpy as np
import torch

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from .engine import load_student
from .sampling import SamplerSpec, draw
from .teacher import load_planner_config, load_teacher

warnings.filterwarnings("ignore")


class EdgeDiffusPlanner(AbstractPlanner):
    requires_scenario: bool = False

    def __init__(self, args_file: str, ckpt_path: str, past_trajectory_sampling: TrajectorySampling,
                 future_trajectory_sampling: TrajectorySampling, model_kind: str = "student",
                 teacher_steps: int = 10, device: str = "cuda", seed: int = 0):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self._device = torch.device(device)
        self._args_file = args_file
        self._ckpt_path = ckpt_path
        self._kind = model_kind
        self._teacher_steps = int(teacher_steps)
        self._seed = int(seed)
        self._future_horizon = future_trajectory_sampling.time_horizon
        self._step_interval = future_trajectory_sampling.time_horizon / future_trajectory_sampling.num_poses
        self._model = None

    def name(self) -> str:
        return f"edgediffus_{self._kind}"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        from diffusion_planner.data_process.data_processor import DataProcessor

        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        self._config = load_planner_config(self._args_file)
        self._normalizer = self._config.observation_normalizer
        self._processor = DataProcessor(self._config)
        if self._kind == "teacher":
            self._model, _ = load_teacher(self._args_file, self._ckpt_path, self._device)
            self._spec = SamplerSpec.teacher(self._teacher_steps)
        else:
            self._model, self._spec, _ = load_student(self._ckpt_path, self._args_file, self._device)
        q = getattr(self._model, "_edgediffus_qstate", None)
        self._on_step = (lambda i: setattr(q, "step", i)) if q is not None else None
        self._gen = torch.Generator(device=self._device)
        self._gen.manual_seed(self._seed)

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        history = current_input.history
        inputs = self._processor.observation_adapter(history, list(current_input.traffic_light_data),
                                                     self._map_api, self._route_roadblock_ids, self._device)
        inputs = self._normalizer(inputs)
        out = draw(self._model, inputs, self._spec, k=1, generator=self._gen, on_step=self._on_step)
        pred = out["traj"][0, 0].detach().cpu().numpy().astype(np.float64)   # [T, 4]
        heading = np.arctan2(pred[:, 3], pred[:, 2])[:, None]
        pred = np.concatenate([pred[:, :2], heading], axis=-1)
        states: List = transform_predictions_to_states(pred, history.ego_states, self._future_horizon,
                                                       self._step_interval)
        return InterpolatedTrajectory(trajectory=states)
