import json
import logging
import os
import shutil
import typing
from collections import deque
from copy import deepcopy
from pathlib import Path

import carla
import cv2
import jaxtyping as jt
import matplotlib
import numpy as np
import numpy.typing as npt
import torch
from agents.navigation.local_planner import RoadOption
from beartype import beartype
from leaderboard.autoagents import autonomous_agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from lead.common import common_utils
from lead.common.base_agent import BaseAgent
from lead.common.constants import TransfuserBoundingBoxClass
from lead.common.logging_config import setup_logging
from lead.common.route_planner import RoutePlanner
from lead.common.sensor_setup import av_sensor_setup
from lead.data_loader import carla_dataset_utils, training_cache
from lead.data_loader.carla_dataset_utils import rasterize_lidar
from lead.expert import expert_utils
from lead.inference.closed_loop_inference import (
    ClosedLoopInference,
    ClosedLoopPrediction,
)
from lead.inference.config_closed_loop import ClosedLoopConfig
from lead.inference.infraction_recorder import InfractionRecorder
from lead.inference.vlm_image_preprocess import carla_bgr_to_vlm_rgb
from lead.inference.p6_candidate_diagnostics import (
    build_p6_candidate_record,
    driving_lane_fractions,
)
from lead.inference.route2129_capture import build_route2129_capture_record
from lead.inference.velocity_diagnostics import build_velocity_diagnostic_record
from lead.inference.video_recorder import VideoRecorder
from lead.training.config_training import TrainingConfig
from lead.visualization.visualizer import Visualizer

matplotlib.use("Agg")  # non-GUI backend for headless servers

setup_logging()
LOG = logging.getLogger(__name__)

# Configure pytorch for maximum performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True


def get_entry_point():  # dead: disable
    return "SensorAgent"


class SensorAgent(BaseAgent, autonomous_agent.AutonomousAgent):
    @beartype
    def setup(self, path_to_conf_file: str, _=None, __=None):
        # Set up test time training default parameters
        self.config_closed_loop = ClosedLoopConfig()
        super().setup(sensor_agent=True)
        self.config_path = path_to_conf_file
        self.step = -1
        self.initialized = False
        self.device = torch.device("cuda:0")

        # Load the config saved during training
        if self.config_closed_loop.is_bench2drive:
            path_to_conf_file = path_to_conf_file.split("+")[0]
        with open(
            os.path.join(path_to_conf_file, "config.json"),
            encoding="utf-8",
        ) as f:
            json_config = f.read()
            json_config = json.loads(json_config)

        # Generate new config for the case that it has new variables.
        self.training_config = TrainingConfig(json_config)

        # Store training config in base class for Kalman filter decision
        # This is accessed by BaseAgent._use_kalman_filter()

        # Load model files
        self.closed_loop_inference = ClosedLoopInference(
            config_training=self.training_config,
            config_closed_loop=self.config_closed_loop,
            config_expert=self.config_expert,
            model_path=path_to_conf_file,
            device=self.device,
            prefix="model",
        )

        # P5b: the model consumes a frozen VLM intent whose input (vlm_hidden) is
        # produced offline during training. In closed loop there is no cache, so
        # vlm_hidden must be produced live by Qwen-VL. Qwen3-VL cannot load in the lead
        # env (old transformers), so it runs as a separate service in the qwenvl env and
        # we talk to it over a Unix socket (see vlm_service.py / vlm_client.py).
        self.vlm_client = None
        if self.training_config.use_vlm_intent:
            from lead.inference.vlm_client import VLMServiceClient

            self.vlm_client = VLMServiceClient(
                socket_path=self.training_config.vlm_service_socket
            )

        self.p8_hidden = None
        if (self.training_config.use_hidden_intent_planner
                and not getattr(self.training_config, "hidden_intent_no_qwen", False)):
            if self.vlm_client is not None or len(self.closed_loop_inference.nets) != 1:
                raise ValueError("P8 closed loop requires one hidden planner and no P6 VLM head")
            from lead.inference.qwendrive_hidden_client import QwenDriveHiddenClient
            from lead.inference.p8_closed_loop_intent import P8ClosedLoopIntent
            self.p8_hidden = P8ClosedLoopIntent(
                QwenDriveHiddenClient(self.config_closed_loop.p8_hidden_socket,
                                      timeout=self.config_closed_loop.p8_hidden_timeout),
                jpeg_quality=self.config_closed_loop.vlm_jpeg_quality,
                single_path=self.training_config.hidden_intent_single_path,
            )
        self.p7_intent = None
        self.p7_intent_trace_file = None
        self.p7_intent_trace_failed = False
        if self.training_config.use_semantic_intent_planner:
            if self.vlm_client is not None or len(self.closed_loop_inference.nets) != 1:
                raise ValueError("P7 closed loop requires one semantic planner and no P6 VLM head")
            from lead.inference.qwendrive_intent_client import QwenDriveIntentClient
            from lead.inference.p7_closed_loop_intent import P7ClosedLoopIntent

            self.p7_intent = P7ClosedLoopIntent(
                QwenDriveIntentClient(self.config_closed_loop.p7_intent_socket,
                                      timeout=self.config_closed_loop.p7_intent_timeout),
                capacity=self.training_config.multimodal_planner_k,
                jpeg_quality=self.config_closed_loop.vlm_jpeg_quality,
            )

        # Post-processing heuristics
        self.bb_buffer = deque(maxlen=1)
        self.stop_sign_post_processor = StopSignPostProcessor(
            config=self.training_config,
            config_test_time=self.config_closed_loop,
            bb_buffer=self.bb_buffer,
        )
        self.force_move_post_processor = ForceMovePostProcessor(
            config=self.training_config,
            config_test_time=self.config_closed_loop,
            lidar_queue=self.lidar_pc_queue,
        )
        self.metric_info = {}
        self.meters_travelled = 0.0
        self.velocity_diagnostics_file: typing.TextIO | None = None
        self.velocity_diagnostics_failed = False
        self.local_path_shadow_file: typing.TextIO | None = None
        self.local_path_shadow_failed = False
        self.route2129_capture_file: typing.TextIO | None = None
        self.route2129_capture_failed = False
        self.p6_candidate_trace_file: typing.TextIO | None = None
        self.p6_candidate_trace_failed = False
        self.p6_candidate_trace_map = None
        self.p6_intent_capture_failed = False

        # Infraction tracking
        self.infraction_recorder = InfractionRecorder(
            config_closed_loop=self.config_closed_loop,
            agent_name="SensorAgent",
        )
        # Keep a stable attribute for existing call sites.
        self.infractions_log = self.infraction_recorder.infractions_log

        self.track = autonomous_agent.Track.SENSORS

        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "ffmpeg is not installed or not found in PATH. Please install ffmpeg to use video compression.",
            )

    @beartype
    def set_global_plan(
        self,
        global_plan_gps: typing.Any,
        privileged_org_dense_route_world_coord: list[
            tuple[carla.Transform, RoadOption]
        ],
    ):
        """Store the global plan for privileged logging .
        The dense world-coordinate route is stored as privileged information for
        offline logging and metric computation and must not be
        used by the driving policy. This is expected to be called by the
        leaderboard/runner before the scenario starts and before `_init`
        initialises components that consume the stored plan.

        Args:
            global_plan_gps: Global route waypoints in GPS space as provided by
                the leaderboard.
            privileged_org_dense_route_world_coord: Dense global route in world coordinates.
        """
        self.privileged_org_dense_route_world_coord = (
            privileged_org_dense_route_world_coord
        )
        LOG.info(
            "Set global plan with %d waypoints.",
            len(self.privileged_org_dense_route_world_coord),
        )
        super().set_global_plan(global_plan_gps, privileged_org_dense_route_world_coord)

    def set_scenario(self, scenario):
        """Set the scenario reference to track infractions.

        This should be called by the leaderboard after loading the scenario.
        """
        self.infraction_recorder.set_scenario(scenario)
        LOG.info("[SensorAgent] Scenario reference set for infraction tracking")

    def _init(self):
        # Get the hero vehicle and the CARLA world
        self._vehicle: carla.Actor = CarlaDataProvider.get_hero_actor()
        self._world: carla.World = self._vehicle.get_world()

        # Set up video recorder
        self.video_recorder = VideoRecorder(
            config_closed_loop=self.config_closed_loop,
            vehicle=self._vehicle,
            world=self._world,
            step_counter=self.step,
            training_config=self.training_config,
        )

        self.set_weather()

        self.initialized = True

    def set_weather(self):
        weather_name = None

        if self.config_closed_loop.random_weather:
            weathers = self.config_expert.weather_settings.keys()
            weather_name = np.random.choice(list(weathers))

        if self.config_closed_loop.custom_weather is not None:
            weather_name = self.config_closed_loop.custom_weather

        if weather_name is not None:
            weather = carla.WeatherParameters(
                **self.config_expert.weather_settings[weather_name],
            )
            self._world.set_weather(weather)
            LOG.info(f"Set weather to: {weather_name}")
            # night mode
            vehicles = self._world.get_actors().filter("*vehicle*")
            if expert_utils.get_night_mode(weather):
                for vehicle in vehicles:
                    vehicle.set_light_state(
                        carla.VehicleLightState(
                            carla.VehicleLightState.Position
                            | carla.VehicleLightState.LowBeam,
                        ),
                    )
            else:
                for vehicle in vehicles:
                    vehicle.set_light_state(carla.VehicleLightState.NONE)

    @beartype
    def sensors(self) -> list[dict]:
        return av_sensor_setup(
            config=self.training_config,
            lidar=True,
            radar=True,
            sensor_agent=True,
            perturbate=False,
            perturbation_rotation=0.0,
            perturbation_translation=0.0,
        )

    def check_infractions(self) -> None:
        """Check and record infractions for the current rollout step."""
        self.infraction_recorder.check_infractions(
            step=self.step,
            meters_travelled=self.meters_travelled,
        )

    def save_velocity_diagnostics(
        self,
        prediction: ClosedLoopPrediction,
        current_speed_mps: float,
    ) -> None:
        """Append the velocity scorer's complete decision for the current tick."""

        if self.velocity_diagnostics_failed:
            return
        save_path = self.config_closed_loop.save_path
        if save_path is None:
            return
        try:
            record = build_velocity_diagnostic_record(
                prediction,
                step=self.step,
                current_speed_mps=current_speed_mps,
                safe_threshold=float(
                    self.training_config.route_velocity_safe_threshold
                ),
                selection_mode=(
                    (
                        "predicted_actor_gate_shadow"
                        if self.training_config.route_predicted_actor_velocity_shadow
                        else "predicted_actor_gate"
                    )
                    if self.training_config.route_predicted_actor_velocity_gate
                    else (
                        "baseline_guard_shadow"
                        if self.training_config.route_velocity_selection_mode
                        == "baseline_guard"
                        and self.training_config.route_velocity_baseline_guard_shadow
                        else self.training_config.route_velocity_selection_mode
                    )
                ),
                final_steer=float(self.control.steer),
                final_throttle=float(self.control.throttle),
                final_brake=float(self.control.brake),
                stuck_detector=int(self.force_move_post_processor.stuck_detector),
                force_move_remaining=int(self.force_move_post_processor.force_move),
            )
            if record is None:
                return
            if self.velocity_diagnostics_file is None:
                diagnostic_path = save_path / "velocity_diagnostics.jsonl"
                self.velocity_diagnostics_file = diagnostic_path.open(
                    "w", encoding="utf-8", buffering=1
                )
            self.velocity_diagnostics_file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
        except Exception:
            # Diagnostics must never alter the driving policy or abort a route.
            self.velocity_diagnostics_failed = True
            LOG.exception("Disabling velocity diagnostics after a logging failure")

    def save_route2129_capture(
        self, prediction: ClosedLoopPrediction, current_speed_mps: float
    ) -> None:
        """Read-only, opt-in simulator/model trace around route 2129's hazard."""
        if self.route2129_capture_failed or os.getenv("LEAD_ROUTE2129_CAPTURE") != "1":
            return
        if self.config_closed_loop.route_id != "2129":
            return
        try:
            start = int(os.getenv("LEAD_ROUTE2129_CAPTURE_START", "180"))
            end = int(os.getenv("LEAD_ROUTE2129_CAPTURE_END", "360"))
            if not start <= self.step <= end:
                return
            save_path = self.config_closed_loop.save_path
            if save_path is None:
                return
            record = build_route2129_capture_record(
                step=self.step,
                world=self._world,
                ego=self._vehicle,
                prediction=prediction,
                control=self.control,
                sensor_speed_mps=current_speed_mps,
            )
            if self.route2129_capture_file is None:
                self.route2129_capture_file = (
                    save_path / "route2129_capture.jsonl"
                ).open("w", encoding="utf-8", buffering=1)
            self.route2129_capture_file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
        except Exception:
            self.route2129_capture_failed = True
            LOG.exception("Disabling route 2129 capture after a logging failure")

    def save_local_path_shadow(self, prediction: ClosedLoopPrediction) -> None:
        """Log counterfactual local Paths without changing the executed control."""

        if self.local_path_shadow_failed or prediction.route_path_shadow is None:
            return
        save_path = self.config_closed_loop.save_path
        if save_path is None:
            return
        try:
            if self.local_path_shadow_file is None:
                self.local_path_shadow_file = (
                    save_path / "local_path_shadow.jsonl"
                ).open("w", encoding="utf-8", buffering=1)
            record = dict(prediction.route_path_shadow)
            record.update(
                step=int(self.step),
                final_steer=float(self.control.steer),
                final_throttle=float(self.control.throttle),
                final_brake=float(self.control.brake),
            )
            self.local_path_shadow_file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
        except Exception:
            self.local_path_shadow_failed = True
            LOG.exception("Disabling local-Path shadow logging after failure")

    def save_p6_candidate_trace(
        self, data: dict, prediction: ClosedLoopPrediction, current_speed_mps: float
    ) -> None:
        """Opt-in read-only trace of candidate generation, selection, and control."""
        if os.getenv("P6_B2D_TRACE") != "1" or self.p6_candidate_trace_failed:
            return
        save_path = self.config_closed_loop.save_path
        if save_path is None:
            return
        try:
            every = max(int(os.getenv("P6_B2D_TRACE_EVERY", "1")), 1)
            if self.step % every:
                return
            predictions = self.closed_loop_inference.predictions
            if len(predictions) != 1:
                raise ValueError("P6 candidate trace requires exactly one model")
            raw = predictions[0]
            transform = self._vehicle.get_transform()
            location = transform.location
            pose = (location.x, location.y, location.z, transform.rotation.yaw)
            lane_fraction = None
            map_every = max(int(os.getenv("P6_B2D_TRACE_MAP_EVERY", "5")), 1)
            if self.step % map_every == 0 and raw.pred_route_multimodal is not None:
                try:
                    if self.p6_candidate_trace_map is None:
                        self.p6_candidate_trace_map = self._world.get_map()
                    carla_map = self.p6_candidate_trace_map
                    lane_fraction = driving_lane_fractions(
                        raw.pred_route_multimodal, location.x, location.y,
                        transform.rotation.yaw,
                        lambda x, y: carla_map.get_waypoint(
                            carla.Location(x=x, y=y, z=location.z),
                            project_to_road=False, lane_type=carla.LaneType.Driving,
                        ) is not None,
                    )
                except Exception:
                    # A map diagnostic must never change the agent's route/control.
                    LOG.exception("Skipping P6 driving-lane sample at step %s", self.step)
            record = build_p6_candidate_record(
                step=self.step,
                route_id=str(self.config_closed_loop.route_id),
                game_time_s=self._world.get_snapshot().timestamp.elapsed_seconds,
                ego_world=pose,
                current_speed_mps=current_speed_mps,
                data=data,
                prediction=raw,
                closed_loop_prediction=prediction,
                control=self.control,
                stuck_detector=self.force_move_post_processor.stuck_detector,
                force_move_remaining=self.force_move_post_processor.force_move,
                driving_lane_fraction=lane_fraction,
            )
            if self.p6_candidate_trace_file is None:
                self.p6_candidate_trace_file = (
                    save_path / "p6_candidate_trace.jsonl"
                ).open("w", encoding="utf-8", buffering=1)
            self.p6_candidate_trace_file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
        except Exception:
            self.p6_candidate_trace_failed = True
            LOG.exception("Disabling P6 candidate trace after a logging failure")

    def save_p6_intent_capture(self, rgb: np.ndarray | None, data: dict) -> None:
        """Capture the exact RGB sent to Qwen, its hidden states, and intent logits."""
        requested = os.getenv("P6_INTENT_CAPTURE_STEPS", "")
        if not requested or self.p6_intent_capture_failed or rgb is None:
            return
        try:
            steps = {int(part.strip()) for part in requested.split(",") if part.strip()}
            if self.step not in steps:
                return
            save_path = self.config_closed_loop.save_path
            if save_path is None or "vlm_hidden" not in data:
                return
            predictions = self.closed_loop_inference.predictions
            if len(predictions) != 1 or predictions[0].pred_visual_intent is None:
                return
            destination = save_path / f"p6_intent_step_{self.step:05d}.npz"
            if destination.exists():
                return
            logits = predictions[0].pred_visual_intent.detach().float()[0, 0].cpu().numpy()
            hidden = data["vlm_hidden"].detach()[0].to(torch.float16).cpu().numpy()
            np.savez_compressed(
                destination,
                rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
                vlm_hidden=hidden,
                intent_logits=logits,
                step=np.int64(self.step),
            )
            LOG.info("Saved P6 intent parity capture: %s", destination)
        except Exception:
            self.p6_intent_capture_failed = True
            LOG.exception("Disabling P6 intent capture after a logging failure")

    @beartype
    def set_target_points(self, input_data: dict, pop_distance: float):
        """Defines local planning signals based on the input data.

        Args:
            input_data: The input data containing sensor information and state. Will be fed into model.
            pop_distance: Distance threshold to pop waypoints from the route planner.
        """
        planner: RoutePlanner = self.gps_waypoint_planners_dict[pop_distance]

        @beartype
        def transform(point: list[float]) -> jt.Float[npt.NDArray, " 2"]:
            # Use filtered or noisy position based on training config
            ego_position = (
                self.filtered_state[:2]
                if self.config_closed_loop.use_kalman_filter
                else input_data["noisy_state"][:2]
            )
            return common_utils.inverse_conversion_2d(
                np.array(point),
                np.array(ego_position),
                self.compass,
            )

        next_target_points = [tp[0].tolist() for tp in planner.route]
        next_commands = [int(planner.route[i][1]) for i in range(len(planner.route))]

        # Merge duplicate consecutive target points
        filtered_tp_list = []
        filtered_command_list = []
        for pt, cmd in zip(next_target_points, next_commands, strict=False):
            if (
                len(next_target_points) == 2
                or not filtered_tp_list
                or not np.allclose(pt[:2], filtered_tp_list[-1][:2])
            ):
                filtered_tp_list.append(pt)
                filtered_command_list.append(cmd)
        next_target_points = filtered_tp_list
        next_commands = filtered_command_list

        if len(next_target_points) > 2:
            input_data["target_point_next"] = transform(next_target_points[2][:2])
            input_data["target_point"] = transform(next_target_points[1][:2])
            input_data["target_point_previous"] = transform(next_target_points[0][:2])
        else:
            assert len(next_target_points) == 2
            input_data["target_point_next"] = transform(next_target_points[1][:2])
            input_data["target_point"] = transform(next_target_points[1][:2])
            input_data["target_point_previous"] = transform(next_target_points[0][:2])

        input_data["command"] = carla_dataset_utils.command_to_one_hot(next_commands[0])
        input_data["next_command"] = carla_dataset_utils.command_to_one_hot(
            next_commands[1],
        )

    @beartype
    @torch.inference_mode()
    def tick(self, input_data: dict) -> dict:
        """Pre-processes sensor data"""
        input_data = super().tick(
            input_data,
            use_kalman_filter=self.training_config.use_kalman_filter_for_gps,
        )

        # Simulate JPEG compression to avoid train-test mismatch
        rgb = input_data["rgb"]
        input_data["original_rgb"] = rgb.copy()
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        _, rgb = cv2.imencode(
            ".jpg",
            rgb,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.config_closed_loop.jpeg_quality],
        )
        rgb = cv2.imdecode(rgb, cv2.IMREAD_UNCHANGED)
        rgb = np.transpose(rgb, (2, 0, 1))
        input_data["rgb"] = rgb

        # Horizontal FOV reduction: crop left and right, then resize back
        if self.training_config.horizontal_fov_reduction > 0:
            if input_data["rgb"] is not None:  # (C, H, W)
                input_data["rgb"] = common_utils.fov_crop(
                    input_data["rgb"],
                    self.training_config.horizontal_fov_reduction,
                    chw=True,
                )
            if input_data["original_rgb"] is not None:  # (H, W, C)
                input_data["original_rgb"] = common_utils.fov_crop(
                    input_data["original_rgb"],
                    self.training_config.horizontal_fov_reduction,
                )

        # Cut cameras down to only used cameras
        if (
            self.training_config.num_used_cameras
            != self.training_config.num_available_cameras
        ):
            n = self.training_config.num_available_cameras
            for modality in ["rgb", "original_rgb"]:
                # rgb is (C, H, W), original_rgb is (H, W, C)
                width_axis = 1 if modality == "original_rgb" else 2
                w = input_data[modality].shape[width_axis] // n

                rgb_slices = []
                for i, use in enumerate(self.training_config.used_cameras):
                    if use:
                        s, e = i * w, (i + 1) * w
                        if modality == "original_rgb":
                            rgb_slices.append(input_data[modality][:, s:e])
                        else:
                            rgb_slices.append(input_data[modality][:, :, s:e])

                input_data[modality] = np.concatenate(rgb_slices, axis=width_axis)

        # Plan next target point and command.
        self.set_target_points(
            input_data,
            pop_distance=self.config_closed_loop.route_planner_min_distance,
        )
        if self.config_closed_loop.sensor_agent_pop_distance_adaptive:
            dense_points = (
                np.linalg.norm(
                    input_data["target_point"] - input_data["target_point_next"],
                )
                < 10.0
                and min(
                    np.linalg.norm(input_data["target_point_previous"]),
                    np.linalg.norm(input_data["target_point"]),
                )
                < 10.0
            )
            dense_points = dense_points or (
                np.linalg.norm(
                    input_data["target_point_previous"] - input_data["target_point"],
                )
                < 10.0
                and min(
                    np.linalg.norm(input_data["target_point_previous"]),
                    np.linalg.norm(input_data["target_point"]),
                )
                < 10.0
            )
            if dense_points:
                self.set_target_points(input_data, pop_distance=4.0)

        # Ignore the next target point if it's too far away
        if (
            self.config_closed_loop.sensor_agent_skip_distant_target_point
            and np.linalg.norm(input_data["target_point_next"])
            > self.config_closed_loop.sensor_agent_skip_distant_target_point_threshold
        ):
            # Skip the next target point if it's too far away
            input_data["target_point_next"] = input_data["target_point"]

        # Lidar input
        lidar = self.accumulate_lidar()
        # Use only part of the lidar history we trained on
        lidar = lidar[lidar[:, -1] < self.training_config.training_used_lidar_steps]

        # At inference time, simulate laspy quantization to avoid train-test mismatch
        lidar[:, 0] = (
            np.round(lidar[:, 0] / self.config_expert.point_precision_x)
            * self.config_expert.point_precision_x
        )
        lidar[:, 1] = (
            np.round(lidar[:, 1] / self.config_expert.point_precision_y)
            * self.config_expert.point_precision_y
        )
        lidar[:, 2] = (
            np.round(lidar[:, 2] / self.config_expert.point_precision_z)
            * self.config_expert.point_precision_z
        )

        # Convert to pseudo image
        input_data["rasterized_lidar"] = rasterize_lidar(
            config=self.training_config,
            lidar=lidar[:, :3],
        )[..., None]

        # Simulate training time compression to avoid train-test mismatch
        input_data["rasterized_lidar"] = training_cache.compress_float_image(
            input_data["rasterized_lidar"],
            self.training_config,
        )
        input_data["rasterized_lidar"] = training_cache.decompress_float_image(
            input_data["rasterized_lidar"],
        ).squeeze()[None, None]

        # Radar input preprocessing
        if self.training_config.use_radars:
            # Preprocess radar input using the same function as during training
            input_data["radar"] = np.concatenate(
                carla_dataset_utils.preprocess_radar_input(
                    self.training_config,
                    input_data,
                ),
                axis=0,
            )

        return input_data

    @beartype
    @torch.inference_mode()
    def run_step(self, input_data: dict, timestamp, __=None) -> carla.VehicleControl:
        self.step += 1

        if not self.initialized:
            self._init()
            self.control = carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
            input_data = self.tick(input_data)
            return self.control

        # Update video recorder step and demo cameras
        if hasattr(self, "video_recorder"):
            self.video_recorder.update_step(self.step)
            self.video_recorder.move_demo_cameras_with_ego()

        # Need to run this every step for GPS filtering
        input_data = self.tick(input_data)

        # Transform the data into torch tensor comforting with data loader's format.
        input_data_tensors = {
            "rgb": torch.Tensor(input_data["rgb"]).to(self.device, dtype=torch.float32)[
                None
            ],
            "rasterized_lidar": torch.Tensor(input_data["rasterized_lidar"]).to(
                self.device,
                dtype=torch.float32,
            ),
            "target_point_previous": torch.Tensor(input_data["target_point_previous"])
            .to(self.device, dtype=torch.float32)
            .view(1, 2),
            "target_point": torch.Tensor(input_data["target_point"])
            .to(self.device, dtype=torch.float32)
            .view(1, 2),
            "target_point_next": (
                torch.Tensor(input_data["target_point_next"]).to(
                    self.device,
                    dtype=torch.float32,
                )
            ).view(1, 2),
            "speed": torch.Tensor([input_data["speed"]])
            .to(self.device, dtype=torch.float32)
            .view(1),
            "command": torch.Tensor(input_data["command"])
            .to(self.device, dtype=torch.float32)
            .view(1, 6),
            "next_command": torch.Tensor(input_data["next_command"])
            .to(self.device, dtype=torch.float32)
            .view(1, 6),
            "town": np.array([self._world.get_map().name.split("/")[-1]]),
        }

        # Add radar data if available
        if self.training_config.use_radars and "radar" in input_data:
            input_data_tensors["radar"] = torch.Tensor(input_data["radar"]).to(
                self.device,
                dtype=torch.float32,
            )[None]

        # P5b/P6: training Qwen sees the JPEG saved by expert_data (full BGR
        # strip, cv2.imwrite) and read by PIL as RGB. Reproduce that boundary
        # before sending the image to the Qwen service. The planner's own JPEG
        # path and original_rgb for other consumers are unchanged.
        if self.vlm_client is not None:
            strip_rgb = carla_bgr_to_vlm_rgb(
                input_data["original_rgb"].astype(np.uint8),
                self.config_closed_loop.vlm_jpeg_quality,
            )
            h, w = strip_rgb.shape[:2]
            if getattr(self.training_config, "vlm_3cam", False):
                # P6: feed the full 3-camera strip (service uses 3cam_drivable prompt).
                cam_rgb = strip_rgb
            else:
                f0, f1 = self.training_config.vlm_front_frac
                cam_rgb = strip_rgb[:, int(w * f0) : int(w * f1)]
            vlm_hidden = self.vlm_client.extract(cam_rgb)  # (h', w', D) fp16
            input_data_tensors["vlm_hidden"] = torch.from_numpy(
                vlm_hidden.astype(np.float32)
            ).to(self.device)[None]

        if self.p8_hidden is not None:
            hidden = self.p8_hidden.prepare(
                input_data["original_rgb"], input_data["command"],
                float(np.asarray(input_data["speed"]).reshape(-1)[0]), frame_id=self.step, timestamp=timestamp,
            )
            input_data_tensors.update({key: value.to(self.device) for key, value in hidden.items()})
            if self.step % 50 == 0:
                LOG.info("P8 same-frame hidden: %s", self.p8_hidden.last_trace)
        if self.p7_intent is not None:
            semantic = self.p7_intent.prepare(
                input_data["original_rgb"], input_data["command"],
                float(np.asarray(input_data["speed"]).reshape(-1)[0]),
            )
            input_data_tensors.update({key: value.to(self.device) for key, value in semantic.items()})
            if self.step % 50 == 0:
                LOG.info("P7 live intent: branches=%d fallback=%s seconds=%.2f",
                         self.p7_intent.last_trace["real_valid_branches"],
                         self.p7_intent.last_trace["fallback"], self.p7_intent.last_trace["seconds"])

        # Save input log if need
        if (
            self.config_closed_loop.save_path is not None
            and self.config_closed_loop.produce_input_log
        ):
            torch.save(
                {
                    k: v.to(torch.device("cpu")) if isinstance(v, torch.Tensor) else v
                    for k, v in input_data_tensors.items()
                },
                os.path.join(
                    self.config_closed_loop.input_log_path,
                    str(self.step).zfill(5),
                )
                + ".pth",
            )

        # Forward pass
        closed_loop_prediction: ClosedLoopPrediction = (
            self.closed_loop_inference.forward(data=input_data_tensors)
        )
        if self.p8_hidden is not None:
            self.p8_hidden.validate_prediction(self.closed_loop_inference.predictions[0])
        self.save_p7_intent_trace(input_data_tensors)
        self.save_p6_intent_capture(
            cam_rgb if self.vlm_client is not None else None,
            input_data_tensors,
        )
        # Update bounding boxes
        if (
            closed_loop_prediction.pred_bounding_box_vehicle_system is not None
            and len(closed_loop_prediction.pred_bounding_box_vehicle_system) > 0
        ):
            self.bb_buffer.append(
                closed_loop_prediction.pred_bounding_box_vehicle_system,
            )

        # Post-processing heuristic
        self.stop_sign_post_processor.update_stop_box(
            self.ego_past_positions[-2][0],
            self.ego_past_positions[-2][1],
            self.ego_past_yaws[-2],
            0.0,
            0.0,
            0.0,
        )
        closed_loop_prediction.throttle, closed_loop_prediction.brake = (
            self.force_move_post_processor.adjust(
                input_data["speed"].item(),
                closed_loop_prediction.throttle,
                closed_loop_prediction.brake,
            )
        )
        closed_loop_prediction.throttle, closed_loop_prediction.brake = (
            self.stop_sign_post_processor.adjust(
                input_data["speed"].item(),
                closed_loop_prediction.throttle,
                closed_loop_prediction.brake,
            )
        )
        self.meters_travelled += (
            input_data["speed"].item() * self.config_closed_loop.carla_frame_rate
        )
        input_data["meters_travelled"] = self.meters_travelled

        self.control = carla.VehicleControl(
            steer=float(closed_loop_prediction.steer),
            throttle=float(closed_loop_prediction.throttle),
            brake=float(closed_loop_prediction.brake),
        )

        # CARLA will not let the car drive in the initial frames. This help the filter not get confused.
        if self.step < self.training_config.inital_frames_delay:
            self.control = carla.VehicleControl(0.0, 0.0, 1.0)

        self.save_velocity_diagnostics(
            closed_loop_prediction,
            current_speed_mps=float(input_data["speed"].item()),
        )
        self.save_route2129_capture(
            closed_loop_prediction,
            current_speed_mps=float(input_data["speed"].item()),
        )
        self.save_local_path_shadow(closed_loop_prediction)
        self.save_p6_candidate_trace(
            input_data_tensors,
            closed_loop_prediction,
            current_speed_mps=float(input_data["speed"].item()),
        )

        # Check for infractions at this step
        self.check_infractions()

        # Visualization of prediction for debugging and video recording
        input_data_tensors.update(
            {
                "steer": torch.Tensor([self.control.steer]),
                "throttle": torch.Tensor([self.control.throttle]),
                "brake": torch.Tensor([self.control.brake]).bool(),
                "distance_to_stop_sign": torch.Tensor(
                    [
                        self.stop_sign_post_processor.stop_sign_buffer[0].norm
                        if len(self.stop_sign_post_processor.stop_sign_buffer) > 0
                        else np.inf,
                    ],
                ),
                "stuck_detector": torch.Tensor(
                    [int(self.force_move_post_processor.stuck_detector)],
                ).int(),
                "force_move": torch.Tensor(
                    [int(self.force_move_post_processor.force_move)],
                ).int(),
                "route_curvature": torch.Tensor(
                    [
                        common_utils.waypoints_curvature(
                            closed_loop_prediction.pred_route.squeeze(),
                        ),
                    ],
                ),
                "meters_travelled": torch.Tensor([self.meters_travelled]),
            },
        )

        # Save input images as PNG and video
        if (
            self.config_closed_loop.save_path is not None
            and self.step % self.config_closed_loop.produce_frame_frequency == 0
        ):
            # Get the RGB image for visualization (before JPEG compression)
            input_image = input_data["original_rgb"].copy()
            # Save input image and video using VideoRecorder
            if hasattr(self, "video_recorder"):
                self.video_recorder.save_input_image(input_image)
                self.video_recorder.save_input_video_frame(input_image)

        # Save demo images
        if (
            self.config_closed_loop.save_path is not None
            and self.step % self.config_closed_loop.produce_frame_frequency == 0
        ):
            # Get predicted route and waypoints (if available)
            pred_waypoints = (
                closed_loop_prediction.pred_future_waypoints[0]
                if closed_loop_prediction.pred_future_waypoints is not None
                else None
            )

            # Prepare target points dictionary for BEV visualization
            target_points = {
                "previous": input_data.get("target_point_previous"),
                "current": input_data.get("target_point"),
                "next": input_data.get("target_point_next"),
            }

            # Save demo cameras with visualization using VideoRecorder
            if hasattr(self, "video_recorder"):
                self.video_recorder.save_demo_cameras(pred_waypoints, target_points)
                # Save grid (demo + input stacked vertically) with planning visualization
                self.video_recorder.save_grid_image_and_video(
                    pred_waypoints=pred_waypoints,
                    target_points=target_points,
                )

        # Save abstract debug images
        if (
            self.config_closed_loop.save_path is not None
            and (
                self.config_closed_loop.produce_debug_video
                or self.config_closed_loop.produce_debug_image
            )
            and self.step % self.config_closed_loop.produce_frame_frequency == 0
        ):
            # Produce image
            image = Visualizer(
                config=self.training_config,
                data=input_data_tensors,
                prediction=closed_loop_prediction,
                config_test_time=self.config_closed_loop,
                test_time=True,
            ).visualize_inference_prediction()
            image = np.array(image).astype(np.uint8)

            # Save debug image and video using VideoRecorder
            if hasattr(self, "video_recorder"):
                self.video_recorder.save_debug_video_frame(image)
                self.video_recorder.save_debug_image(image)

        # Save metric info if in Bench2Drive mode
        if self.config_closed_loop.is_bench2drive and hasattr(self, "get_metric_info"):
            metric = self.get_metric_info()
            self.metric_info[self.step] = metric
            with open(
                f"{self.config_closed_loop.save_path}/metric_info.json",
                "w",
            ) as outfile:
                json.dump(self.metric_info, outfile, indent=4)
        return self.control

    def save_p7_intent_trace(self, data):
        bridge = self.p7_intent or self.p8_hidden
        if bridge is None or self.p7_intent_trace_failed or self.config_closed_loop.save_path is None:
            return
        try:
            if self.p7_intent_trace_file is None:
                destination = Path(self.config_closed_loop.save_path) / (
                    "p8_hidden_trace.jsonl" if self.p8_hidden is not None else "p7_intent_trace.jsonl")
                self.p7_intent_trace_file = destination.open("w", encoding="utf-8", buffering=1)
            prediction = self.closed_loop_inference.predictions[0]
            record = {"step": self.step, **bridge.last_trace}
            for key, value in (
                ("selected_idx", prediction.pred_route_selected_idx),
                ("route_conf_logits", prediction.pred_route_conf),
                ("candidate_speeds", prediction.pred_target_speed_multimodal_scalar),
                ("candidate_routes", prediction.pred_route_multimodal),
                ("selected_speed", prediction.pred_target_speed_scalar),
                ("selected_route", prediction.pred_route),
            ):
                record[key] = value.detach().cpu().tolist() if value is not None else None
            self.p7_intent_trace_file.write(json.dumps(record, allow_nan=False) + "\n")
        except Exception:
            self.p7_intent_trace_failed = True
            LOG.exception("Disabling P7 intent trace after a logging failure")

    def destroy(self, results=None):
        LOG.info(results)

        if getattr(self, "p8_hidden", None) is not None:
            self.p8_hidden.close()
            self.p8_hidden = None
        if getattr(self, "p7_intent", None) is not None:
            self.p7_intent.close()
            self.p7_intent = None
        if getattr(self, "p7_intent_trace_file", None) is not None:
            self.p7_intent_trace_file.close()
            self.p7_intent_trace_file = None

        diagnostics_file = getattr(self, "velocity_diagnostics_file", None)
        if diagnostics_file is not None:
            diagnostics_file.close()
            self.velocity_diagnostics_file = None
        shadow_file = getattr(self, "local_path_shadow_file", None)
        if shadow_file is not None:
            shadow_file.close()
            self.local_path_shadow_file = None
        capture_file = getattr(self, "route2129_capture_file", None)
        if capture_file is not None:
            capture_file.close()
            self.route2129_capture_file = None
        p6_trace_file = getattr(self, "p6_candidate_trace_file", None)
        if p6_trace_file is not None:
            p6_trace_file.close()
            self.p6_candidate_trace_file = None

        # Clean up video recorder
        if hasattr(self, "video_recorder"):
            self.video_recorder.cleanup_and_compress()


class StopSignPostProcessor:
    """Heuristics to obey stop sign law."""

    @beartype
    def __init__(
        self,
        config: TrainingConfig,
        config_test_time: ClosedLoopConfig,
        bb_buffer: deque,
    ):
        self.config = config
        self.config_test_time = config_test_time
        self.bb_buffer = bb_buffer
        self.stop_sign_buffer: deque = deque(maxlen=1)
        self.clear_stop_sign_cool_down = 0  # Counter if we recently cleared a stop sign
        self.slower_stop_sign_count = 0
        self.slower_for_stop_sign_cool_down = 0

    @beartype
    def adjust(self, ego_speed: float, current_throttle: float, current_brake: float):
        """Checks whether the car is intersecting with one of the detected stop signs"""
        if not self.config_test_time.slower_for_stop_sign or len(self.bb_buffer) == 0:
            # LOG.info("No bounding box")
            return current_throttle, current_brake

        if self.clear_stop_sign_cool_down > 0:
            self.clear_stop_sign_cool_down -= 1
        if self.slower_for_stop_sign_cool_down > 0:
            self.slower_for_stop_sign_cool_down -= 1
        stop_sign_stop_predicted = False

        for bb in self.bb_buffer[-1]:
            if bb.clazz == TransfuserBoundingBoxClass.STOP_SIGN:  # Stop sign detected
                # LOG.info("Stop sign detected.")
                self.stop_sign_buffer.append(bb)

        if len(self.stop_sign_buffer) > 0:
            # Check if we need to stop
            stop_box = self.stop_sign_buffer[0]
            stop_origin = carla.Location(x=stop_box.x, y=stop_box.y, z=0.0)
            stop_extent = carla.Vector3D(stop_box.w, stop_box.h, 1.0)
            stop_carla_box = carla.BoundingBox(stop_origin, stop_extent)
            stop_carla_box.rotation = carla.Rotation(0.0, np.rad2deg(stop_box.yaw), 0.0)

            stop_sign_distance = np.linalg.norm([stop_box.x, stop_box.y])
            boxes_intersect = (
                stop_sign_distance
                < self.config_test_time.slower_for_stop_sign_dist_threshold
            )
            if boxes_intersect and self.clear_stop_sign_cool_down <= 0:
                if ego_speed > 0.01:
                    # LOG.info("Stop sign intersection detected.")
                    stop_sign_stop_predicted = True
                else:
                    # LOG.info("Stop sign intersection detected but car is already stopped.")
                    # We have cleared the stop sign
                    stop_sign_stop_predicted = False
                    self.stop_sign_buffer.pop()
                    # Stop signs don't come in herds, so we know we don't need to clear one for a while.
                    self.clear_stop_sign_cool_down = (
                        self.config_test_time.slower_for_stop_sign_cool_down
                    )
                    self.slower_stop_sign_count = 0
            elif (
                self.slower_for_stop_sign_cool_down <= 0
                and stop_sign_distance
                < self.config_test_time.slower_for_stop_sign_dist_threshold
            ):
                # LOG.info("Stop sign in range for slower.")
                self.slower_stop_sign_count = (
                    self.config_test_time.slower_for_stop_sign_count
                )
                self.slower_for_stop_sign_cool_down = (
                    self.config_test_time.slower_for_stop_sign_cool_down
                )

        if len(self.stop_sign_buffer) > 0:
            # Remove boxes that are too far away
            if self.stop_sign_buffer[0].norm > abs(self.config.max_x_meter):
                # LOG.info("Stop sign removed")
                self.stop_sign_buffer.pop()

        if stop_sign_stop_predicted:
            # LOG.info("Stopping for stop sign.")
            current_throttle = 0.0
            current_brake = True

        if (
            self.config_test_time.slower_for_stop_sign
            and self.slower_stop_sign_count > 0
        ):
            # LOG.info("Slowing down for stop sign.")
            current_throttle = np.clip(
                current_throttle,
                0.0,
                self.config_test_time.slower_for_stop_sign_throttle_threshold,
            )
            self.slower_stop_sign_count -= 1

        return current_throttle, current_brake

    @beartype
    def update_stop_box(
        self,
        x: float,
        y: float,
        orientation: float,
        x_target: float,
        y_target: float,
        orientation_target: float,
    ):
        if not self.config_test_time.slower_for_stop_sign:
            return
        if len(self.stop_sign_buffer) != 0:
            self.stop_sign_buffer.append(
                self.stop_sign_buffer[0].update(
                    x,
                    y,
                    orientation,
                    x_target,
                    y_target,
                    orientation_target,
                ),
            )


class ForceMovePostProcessor:
    """Forces the agent to move after a certain time of being stuck."""

    @beartype
    def __init__(
        self,
        config: TrainingConfig,
        config_test_time: ClosedLoopConfig,
        lidar_queue: deque,
    ):
        self.config = config
        self.config_test_time = config_test_time
        self.stuck_detector = 0
        self.force_move = 0
        self.lidar_buffer = lidar_queue

    @beartype
    def adjust(
        self,
        ego_speed: float,
        current_throttle: float,
        current_brake: float,
    ) -> tuple[float, float]:
        if not self.config_test_time.sensor_agent_creeping:
            return current_throttle, current_brake
        if (
            ego_speed < 0.1
        ):  # 0.1 is just an arbitrary low number to threshold when the car is stopped
            self.stuck_detector += 1
        else:
            self.stuck_detector = 0

        # If last red light was encountered a long time ago, we can assume it was cleared
        stuck_threshold = self.config_test_time.sensor_agent_stuck_threshold

        if self.stuck_detector > stuck_threshold:
            self.force_move = self.config_test_time.sensor_agent_stuck_move_duration

        if self.force_move > 0:
            emergency_stop = False
            # safety check
            safety_box = deepcopy(self.lidar_buffer[-1])

            # z-axis
            safety_box = safety_box[safety_box[..., 2] > self.config.safety_box_z_min]
            safety_box = safety_box[safety_box[..., 2] < self.config.safety_box_z_max]

            # y-axis
            safety_box = safety_box[safety_box[..., 1] > self.config.safety_box_y_min]
            safety_box = safety_box[safety_box[..., 1] < self.config.safety_box_y_max]

            # x-axis
            safety_box = safety_box[safety_box[..., 0] > self.config.safety_box_x_min]
            safety_box = safety_box[safety_box[..., 0] < self.config.safety_box_x_max]
            if len(safety_box) > 0:  # Checks if the List is empty
                emergency_stop = True
                LOG.info("Creeping overriden by safety box.")
            if not emergency_stop:
                LOG.info("Detected agent being stuck.")
                current_throttle = max(
                    self.config_test_time.sensor_agent_stuck_throttle,
                    current_throttle,
                )
                current_brake = 0.0
                self.force_move -= 1
            else:
                LOG.info("Forced moving stopped by safety box.")
                current_throttle = 0.0
                current_brake = 1.0
                self.force_move = self.config_test_time.sensor_agent_stuck_move_duration
        return current_throttle, current_brake


if __name__ == "__main__":
    sensor_agent = SensorAgent()
