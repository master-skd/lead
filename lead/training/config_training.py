import logging
import os
from typing import Any

import torch
from beartype import beartype

from lead.common.config_base import BaseConfig, overridable_property
from lead.common.constants import (
    SOURCE_DATASET_NAME_MAP,
    CarlaImageCroppingType,
    NavSimBBClass,
    NavSimBEVSemanticClass,
    SourceDataset,
    TargetDataset,
    TransfuserBEVSemanticClass,
    TransfuserBoundingBoxClass,
    TransfuserSemanticSegmentationClass,
)

LOG = logging.getLogger(__name__)


class TrainingConfig(BaseConfig):
    def __init__(
        self,
        loaded_config: dict = None,
        raise_error_on_missing_key: bool = False,
    ):
        """Constructor for training config."""
        super().__init__()
        self.load_from_environment(
            loaded_config=loaded_config,
            env_key="LEAD_TRAINING_CONFIG",
            raise_error_on_missing_key=raise_error_on_missing_key,
        )
        self.load_from_args(
            loaded_config=self._loaded_config,
            raise_error_on_missing_key=raise_error_on_missing_key,
        )

    @property
    def target_dataset(self):
        if self.use_waymo_e2e_data:
            return TargetDataset.WAYMO_E2E_2025_3CAMERAS
        elif self.use_navsim_data:
            return TargetDataset.NAVSIM_4CAMERAS
        elif "carla_leaderboard2" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_3CAMERAS
        elif "carla_leaderboad2_v3" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_3CAMERAS
        elif "carla_leaderboad2_v8" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_3CAMERAS
        elif "carla_leaderboad2_v10" in self.carla_root:
            return TargetDataset.CARLA_LEADERBOARD2_6CAMERAS
        raise ValueError(
            f"Unknown CARLA root path: {self.carla_root}. Please register it in the config.",
        )

    @property
    def num_available_cameras(self):
        """Number of available cameras based on the target dataset."""
        return {
            TargetDataset.CARLA_LEADERBOARD2_3CAMERAS: 3,
            TargetDataset.CARLA_LEADERBOARD2_6CAMERAS: 6,
            TargetDataset.CARLA_LEADERBOARD2_3CAMERAS: 3,
            TargetDataset.NAVSIM_4CAMERAS: 4,
            TargetDataset.WAYMO_E2E_2025_3CAMERAS: 3,
        }[self.target_dataset]

    @overridable_property
    def used_cameras(self):
        """List indicating which cameras are used based on the target dataset.
        Can be overridden, if a camera is false it will be ignored during training."""
        return [True] * self.num_available_cameras

    @property
    def num_used_cameras(self):
        """Number of cameras used during training."""
        return sum(int(use) for use in self.used_cameras)

    # --- Planning Area ---
    # How many pixels make up 1 meter in BEV grids.
    pixels_per_meter = 4.0

    @property
    def min_x_meter(self):
        """Back boundary of the planning area in meters."""
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 0
        return -32

    @property
    def max_x_meter(self):
        """Front boundary of the planning area in meters."""
        if self.carla_leaderboard_mode:
            return 64
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 64
        return 32

    @property
    def min_y_meter(self):
        """Left boundary of the planning area in meters."""
        if self.carla_leaderboard_mode:
            return -40
        return -32

    @property
    def max_y_meter(self):
        """Right boundary of the planning area in meters."""
        if self.carla_leaderboard_mode:
            return 40
        return 32

    @property
    def lidar_width_pixel(self):
        """Width resolution of LiDAR BEV representation in pixels."""
        return int((self.max_x_meter - self.min_x_meter) * self.pixels_per_meter)

    @property
    def lidar_height_pixel(self):
        """Height resolution of LiDAR BEV representation in pixels."""
        return int((self.max_y_meter - self.min_y_meter) * self.pixels_per_meter)

    @property
    def lidar_width_meter(self):
        """Width of LiDAR coverage area in meters."""
        return int(self.max_x_meter - self.min_x_meter)

    @property
    def lidar_height_meter(self):
        """Height of LiDAR coverage area in meters."""
        return int(self.max_y_meter - self.min_y_meter)

    # Model type: "tfv6" (default) or "plant".
    # Drives model creation in training_utils.create_model().
    model_type = "tfv6"

    # Flag to visualize the dataset and deactivate randomization and augmentation.
    visualize_dataset = False
    # Flag to visualize the failed scenarios and deactivate randomization and augmentation.
    visualize_failed_scenarios = False
    # Flag to load the BEV 3rd person images from the dataset for debugging.
    load_bev_3rd_person_images = False

    # --- Training ID, Logging setting ---
    # Training Seed
    seed = 0
    # WandB ID for the experiment. If None, it will be generated automatically.
    wandb_id: str = None
    # must, allow, never
    wandb_resume = "never"

    @property
    def wandb_project_name(self):
        """Name of the WandB project based on the training phase."""
        if self.is_pretraining:
            return "lead_pretrain"
        return "lead_posttrain"

    # Description of the experiment.
    description = "An example experiment description."

    @overridable_property
    def visualize_training(self):
        """If true produce images during training for visualization."""
        return True

    # Unique experiment identifier.
    id = "Experiment 1"
    # File to continue training from
    load_file: str = None
    # If true continue the training from a failed training checkpoint.
    continue_failed_training = False

    @property
    def epoch_checkpoints_keep(self):
        """Number of checkpoints to keep during training."""
        if self.carla_leaderboard_mode and not self.mixed_data_training:
            return []
        return [sum([1 * 2**i for i in range(n)]) for n in range(3, 10)]

    # --- Training cache ---
    # If true use training session cache. This cache reduces data loading time.
    use_training_session_cache = True
    # If true use persistent cache for training. This cache reduces heavy feature building.
    use_persistent_cache = True
    # If true force rebuild the cache for each training run.
    force_rebuild_data_cache = False

    @property
    def carla_cache_path(self):
        """Tuple of cache characteristics used to identify cached data compatibility."""
        return (
            str(self.image_width_before_camera_subselection),
            str(self.final_image_height),
            str(self.min_x_meter),
            str(self.max_x_meter),
            str(self.min_y_meter),
            str(self.max_y_meter),
            str(self.detect_boxes),
            str(self.use_depth),
            str(self.use_semantic),
            str(self.use_bev_semantic),
            str(self.load_bev_3rd_person_images),
            str(self.training_used_lidar_steps),
        )

    @property
    def training_session_cache_path(self):
        """Path to SSD cache directory."""
        tmp_folder = "/scratch/" + str(os.environ.get("SLURM_JOB_ID"))
        if not self.is_on_tcml:
            tmp_folder = str(
                os.environ.get("SCRATCH", f"/tmp/{os.environ.get('USER', 'lead')}")
            )
        return tmp_folder

    # Root directory for CARLA sensor data.
    carla_root = "data/carla_leaderboard2"

    @property
    def carla_data(self):
        """Path to CARLA data directory."""
        return os.path.join(self.carla_root, "data")

    # --- Training ---
    # Directory to log data to.
    logdir = None
    # PNG compression level for storing images
    training_png_compression_level = 6
    # Minimum number of LiDAR points for a vehicle to be considered valid.
    vehicle_min_num_lidar_points = 1
    # Minimum number of visible pixels for a vehicle to be considered valid.
    vehicle_min_num_visible_pixels = 1
    # Minimum number of LiDAR points for a pedestrian to be considered valid.
    pedestrian_min_num_lidar_points = 5
    # Minimum number of visible pixels for a pedestrian to be considered valid.
    pedestrian_min_num_visible_pixels = 15
    # Minimum number of LiDAR points for a parking vehicle to be considered valid.
    parking_vehicle_min_num_lidar_points = 3
    # Minimum number of visible pixels for a parking vehicle to be considered valid.
    parking_vehicle_min_num_visible_pixels = 5
    # First scale we use for the gradient scaler.
    grad_scaler_init_scale = 1024
    # Factor by which we grow the gradient scaler.
    grad_scaler_growth_factor = 2
    # Factor by which we backoff the gradient scaler if the gradients are too large.
    grad_scaler_backoff_factor = 0.5
    # Number of steps after which we grow the gradient scaler.
    grad_scaler_growth_interval = 256
    # Maximum gradient scale we use for the gradient scaler.
    grad_scaler_max_grad_scale = 2**16

    @property
    def sync_batchnorm(self) -> bool:
        """If true synchronize batch normalization across distributed processes."""
        return False

    @overridable_property
    def epochs(self):
        """Total number of training epochs."""
        if self.carla_leaderboard_mode:
            return 31
        if self.target_dataset == TargetDataset.NAVSIM_4CAMERAS:
            return 61
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return 20
        raise ValueError(
            "Unknown target dataset. Not sure how many epochs to train for.",
        )

    @overridable_property
    def batch_size(self):
        """Batch size for training."""
        if self.debug_mode:
            return 2
        return 64

    @property
    def torch_float_type(self):
        """PyTorch float precision type for training."""
        if self.use_mixed_precision_training:
            return torch.bfloat16
        return torch.float32

    # If true use mixed precision training with float16. This can speed up training and reduce memory usage on compatible hardware.
    use_mixed_precision_training = True

    @property
    def need_grad_scaler(self):
        """If true gradient scaling is needed for mixed precision training."""
        return (
            self.use_mixed_precision_training and self.torch_float_type == torch.float16
        )

    # If true use ZeRO redundancy optimizer for distributed training.
    use_zero_redundancy = False

    @property
    def save_model_checkpoint(self):
        """If true save model checkpoints during training."""
        return True

    @property
    def is_pretraining(self):
        """If true indicates pretraining phase."""
        return not self.use_planning_decoder

    # --- Training speed and memory optimization ---
    # Number of data loader workers to prefetch batches.
    prefetch_factor = 16

    @property
    def compile(self):
        """If true compile the model for optimization."""
        return True

    @property
    def channel_last(self):
        """If true use channel last memory format for input tensors."""
        return True

    # --- Learning rate and epochs ---
    # Base learning rate for the model.
    lr = 3e-4

    # --- Model input ---
    @property
    def skip_first(self):
        """Number of frames to skip at the beginning of sequences."""
        if self.is_pretraining and not self.mixed_data_training:
            return 1
        return self.num_way_points_prediction

    @property
    def skip_last(self):
        """Number of frames to skip at the end of sequences."""
        if self.is_pretraining:
            return 1
        if self.carla_leaderboard_mode:
            return self.num_way_points_prediction
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return self.num_way_points_prediction * 2
        raise ValueError(
            "Unknown target dataset. Not sure how many frames to skip at the end of sequences.",
        )

    # --- RaDAR ---
    @overridable_property
    def radar_detection(self):
        """If true use radar points as additional input to the model."""
        return self.carla_leaderboard_mode

    @overridable_property
    def use_radar_detection(self):
        """If true use radar points as additional input to the model."""
        return self.carla_leaderboard_mode

    # Fixed number of radar points per sensor.
    num_radar_points_per_sensor = 75
    # Number of radar queries in the transformer.
    num_radar_queries = 20
    # Hidden dimension for radar tokenizer.
    radar_hidden_dim_tokenizer = 1024
    # Dimension of radar tokens.
    radar_token_dim = 256
    # Feed-forward dimension in radar transformer.
    radar_tf_dim_ff = 1024
    # Dropout rate for radar components.
    radar_dropout = 0.1
    # Number of attention heads in radar transformer.
    radar_num_heads = 8
    # Number of transformer layers for radar processing.
    radar_num_layers = 4
    # Hidden dimension for radar decoder.
    radar_hidden_dim_decoder = 1024
    # Loss weight for radar classification.
    radar_classification_loss_weight = 1.0
    # Loss weight for radar regression.
    radar_regression_loss_weight = 5.0
    # Total number of radar sensors.
    num_radar_sensors = 4

    # --- Data filtering and bucket system ---
    # If true rebuild buckets collection from scratch.
    force_rebuild_bucket = False
    # If true randomize routes in bucket
    randomize_route_order = False
    # If true then we skip Town13 routes during training
    hold_out_town13_routes = False

    @property
    def carla_bucket_collection(self):
        """Name of the bucket collection to use for training data."""
        from lead.data_buckets.failed_bucket_collection import FailedBucketCollection
        from lead.data_buckets.full_posttrain_bucket_collection import (
            FullPosttrainBucketCollection,
        )
        from lead.data_buckets.full_pretrain_bucket_collection import (
            FullPretrainBucketCollection,
        )
        from lead.data_buckets.navsim_bucket_collection import NavSimBucketCollection
        from lead.data_buckets.town13_heldout_posttrain_bucket_collection import (
            Town13HeldoutPosttrainBucketCollection,
        )
        from lead.data_buckets.town13_heldout_pretrain_bucket_collection import (
            Town13HeldOutPretrainBucketCollection,
        )
        from lead.data_buckets.waymo_bucket_collection import WaymoBucketCollection

        if (
            self.use_carla_data
            and self.use_waymo_e2e_data
            and not self.force_rebuild_bucket
            and not self.force_rebuild_data_cache
        ):
            return WaymoBucketCollection
        if (
            self.use_carla_data
            and self.use_navsim_data
            and not self.force_rebuild_bucket
            and not self.force_rebuild_data_cache
        ):
            return NavSimBucketCollection
        if self.visualize_failed_scenarios:
            return FailedBucketCollection
        if self.is_pretraining and self.hold_out_town13_routes:
            return Town13HeldOutPretrainBucketCollection
        if (
            self.is_pretraining
            or self.visualize_dataset
            or self.force_rebuild_data_cache
        ):
            return FullPretrainBucketCollection
        if not self.is_pretraining and self.hold_out_town13_routes:
            return Town13HeldoutPosttrainBucketCollection
        return FullPosttrainBucketCollection

    @property
    def bucket_collection_path(self):
        """Path to bucket collection directory."""
        return os.path.join(self.carla_root, "buckets")

    # --- Training to recover from drift ---
    # If true use rotation and translation perburtation.
    use_sensor_perburtation = True

    # Probability of the perburtated sample being used.
    @overridable_property
    def use_sensor_perburtation_prob(self):
        if not self.use_sensor_perburtation:
            return 0.0
        if not self.carla_leaderboard_mode:
            return 0.8
        return 0.5

    # --- Regularization ---
    @property
    def use_color_aug(self):
        """If true apply image color based augmentations."""
        # If true apply image color based augmentations
        return not self.visualize_dataset and not self.online_joint_validation

    @property
    def use_color_aug_prob(self):
        """Probability to apply the different image color augmentations."""
        if self.carla_leaderboard_mode:
            return 0.2
        return 0.1

    # Weight decay for regularization.
    weight_decay = 0.01

    # If true use cosine learning rate scheduler with restart, else only one cycle
    @overridable_property
    def use_cosine_annealing_with_restarts(self):
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return False
        return True

    # --- RGB ---
    # If true load RGB camera images from disk. Disable for models that don't use RGB (e.g., PlanT).
    use_rgb = True

    # --- Depth ---
    @overridable_property
    def use_depth(self):
        """If true use depth prediction as auxiliary task."""
        return self.carla_leaderboard_mode

    # --- LiDAR setting ---
    # If true load LiDAR points from disk and rasterize to BEV. Disable for models that don't use LiDAR (e.g., PlanT).
    use_lidar = True

    @property
    def training_used_lidar_steps(self):
        """We stack lidar frames for motion cues. Number of past frames we stack for the model input."""
        return 10

    # Minimum Z coordinate for LiDAR points.
    min_z = -4
    # Maximum Z coordinate for LiDAR points.
    max_z = 4
    # Max number of LiDAR points per pixel in voxelized LiDAR.
    hist_max_per_pixel = 5

    @property
    def lidar_vert_anchors(self):
        """Number of vertical anchors for LiDAR feature maps."""
        return self.lidar_height_pixel // 32

    @property
    def lidar_horz_anchors(self):
        """Number of horizontal anchors for LiDAR feature maps."""
        return self.lidar_width_pixel // 32

    # --- Bounding boxes detection ---
    # If true use the bounding box auxiliary task.
    detect_boxes = True
    # List of static object types to include in bounding box detection.
    data_bb_static_types_white_list = [
        "static.prop.constructioncone",
        "static.prop.trafficwarning",
    ]
    # Confidence of a bounding box that is needed for the detection to be accepted.
    bb_confidence_threshold = 0.3
    # Maximum number of bounding boxes our system can detect.
    max_num_bbs = 90
    # Number of direction bins for object orientation.
    num_dir_bins = 12
    # Top K center keypoints to consider during detection.
    top_k_center_keypoints = 100
    # Kernel size for CenterNet max pooling operation.
    center_net_max_pooling_kernel = 3
    # Number of input channels for bounding box detection head.
    bb_input_channel = 64
    # Extra width to add when car doors are open for safety.
    car_open_door_extra_width = 1.2
    # Total number of bounding box classes to detect.
    num_bb_classes = len(TransfuserBoundingBoxClass)

    # --- Context and statuses ---
    @overridable_property
    def use_discrete_command(self):
        """If true use discrete command input to the network."""
        if self.target_dataset == TargetDataset.WAYMO_E2E_2025_3CAMERAS:
            return False
        return True

    @property
    def discrete_command_dim(self):
        """Dimension of discrete command input."""
        if self.carla_leaderboard_mode:
            return 6
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 4
        elif self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]:
            return 4
        raise ValueError(
            "Unknown target dataset. Not sure how many discrete commands there are.",
        )

    # If true train model with noisy target points. The level of noise depends on use_kalman_filter_for_gps.
    use_noisy_tp = False
    # If true, use the Kalman filter for less noisy ego state estimation.
    use_kalman_filter_for_gps = True
    # If true use the velocity as input to the network.
    use_velocity = True

    @property
    def max_speed(self):
        """Maximum speed limit for the vehicle in m/s."""
        if self.carla_leaderboard_mode:
            return 25.0
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 15.0
        if self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]:
            return 33.33
        raise ValueError("Unknown target dataset. Not sure what max speed to use.")

    @property
    def use_acceleration(self):
        """If true use the acceleration as input to the network."""
        return not self.carla_leaderboard_mode and self.target_dataset not in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]

    @property
    def max_acceleration(self):
        """Maximum acceleration for normalization."""
        if self.carla_leaderboard_mode:
            return 10.0
        if self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 4.0

    @property
    def use_previous_tp(self):
        """If true use the previous/visited target point as input to the network."""
        if self.carla_leaderboard_mode:
            return True
        return False

    @property
    def use_next_tp(self):
        """If true use the next/subsequent target point as input to the network."""
        if self.carla_leaderboard_mode:
            return True
        return False

    @property
    def use_tp(self):
        """If true use the current target point as input to the network."""
        if self.carla_leaderboard_mode:
            return True
        return False

    @property
    def target_points_normalization_constants(self):
        """Normalization constants for target points [x_norm, y_norm]."""
        return [[200.0, 50.0]]

    @property
    def tp_pop_distance(self):
        """Distance threshold for popping target points from route."""
        return 3.25

    @overridable_property
    def use_past_positions(self):
        """If true use past positions as input to the network."""
        return not self.carla_leaderboard_mode and self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]

    @overridable_property
    def use_past_speeds(self):
        """If true use past speeds as input to the network."""
        return not self.carla_leaderboard_mode and self.target_dataset in [
            TargetDataset.WAYMO_E2E_2025_3CAMERAS,
        ]

    @overridable_property
    def num_past_samples_used(self):
        """Number of past samples to use as input to the network."""
        if self.use_past_positions or self.use_past_speeds:
            return 6
        return 0

    # --- Planning decoder configuration ---
    # Number of BEV cross-attention layers in TransFuser.
    transfuser_num_bev_cross_attention_layers = 6
    # Number of attention heads in BEV cross-attention.
    transfuser_num_bev_cross_attention_heads = 8
    # Dimension of tokens in the transformer.
    transfuser_token_dim = 256

    @property
    def predict_target_speed(self):
        """If true predict target speed."""
        return self.carla_leaderboard_mode

    @property
    def predict_spatial_path(self):
        """If true predict spatial path."""
        return self.carla_leaderboard_mode

    # If true predict temporal spatial waypoints.
    predict_temporal_spatial_waypoints = True

    # If true model will use the planning decoder.
    use_planning_decoder = False

    @property
    def target_speed_classes(self):
        """Carla target speed prediction classes in m/s."""
        return [
            0.0,
            4.0,
            8.0,
            10.0,
            13.88888888,
            16.0,
            17.77777777,
            20.0,
        ]

    @property
    def target_speeds(self):
        return self.target_speed_classes

    # If true smooth the route points with a spline.
    smooth_route = True
    # Number of route points we use for smoothing.
    num_route_points_smoothing = 20
    # Number of route checkpoints to predict. Needs to be smaller than num_route_points_smoothing!
    num_route_points_prediction = 10
    # Assume maximum distance between two future waypoints in meters.
    max_distance_future_waypoint = 10.0

    # P5 Step A: near/far split for the extended (30m) route loss. route_near_points is
    # the count of near "control" points kept at full weight (PID only uses route[:~8m]);
    # points beyond it are the "intent" segment weighted by route_far_weight. Defaults
    # (None / 1.0) reproduce the original unweighted mean-L1, so P2 and all existing
    # models are unaffected -- Step A sets e.g. route_near_points=10, route_far_weight=0.3.
    route_near_points = None
    route_far_weight = 1.0

    @property
    def num_way_points_prediction(self):
        """Number of waypoints to predict."""
        if self.carla_leaderboard_mode:
            return 8  # 4Hz and 2 seconds
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 8  # 2Hz and 4 seconds
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return 10  # 2Hz and 5 seconds
        raise ValueError(
            "Unknown target dataset. Not sure how long is the planning horizon.",
        )

    @property
    def waypoints_spacing(self):
        """Spacing between predicted waypoints. For example: spacing 5 = 4Hz prediction."""
        if self.carla_leaderboard_mode:
            return 5  # 4Hz
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return 10  # 2Hz
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return 10  # 2Hz
        raise ValueError(
            "Unknown target dataset. Not sure which planning frequency to use.",
        )

    # --- Image config ---
    # Horizontal FOV reduction: number of pixels to crop from each side (left and right)
    horizontal_fov_reduction = 0

    @property
    def crop_height(self):
        """The amount of pixels cropped from the bottom of the image."""
        return (
            self.camera_calibration[1]["height"]
            - self.camera_calibration[1]["cropped_height"]
        )

    @property
    def carla_crop_height_type(self):
        """Type of cropping applied to CARLA images."""
        if self.carla_leaderboard_mode:
            return CarlaImageCroppingType.NONE
        elif self.target_dataset in [
            TargetDataset.NAVSIM_4CAMERAS,
        ]:
            return CarlaImageCroppingType.BOTTOM
        elif self.target_dataset in [TargetDataset.WAYMO_E2E_2025_3CAMERAS]:
            return CarlaImageCroppingType.NONE
        raise ValueError("Unknown target dataset. Not sure how to crop the images.")

    @property
    def image_width_before_camera_subselection(self):
        """Final width of images after loading from disk but before camera sub-selection."""
        return self.num_available_cameras * self.camera_calibration[1]["width"]

    @property
    def final_image_width(self):
        """Final width of images after cropping and camera sub-selection."""
        return self.num_used_cameras * self.camera_calibration[1]["width"]

    @property
    def final_image_height(self):
        """Final height of images after cropping."""
        return self.camera_calibration[1]["cropped_height"]

    @property
    def img_vert_anchors(self):
        """Number of vertical anchors for image feature maps."""
        return self.final_image_height // 32

    @property
    def img_horz_anchors(self):
        """Number of horizontal anchors for image feature maps."""
        return self.num_used_cameras * self.camera_calibration[1]["width"] // 32

    # --- TransFuser backbone ---
    # If true freeze the backbone weights during training.
    freeze_backbone = False
    # Architecture name for image encoder backbone.
    image_architecture = "resnet34"
    # If False, build the image encoder without downloading timm ImageNet weights
    # (they get overwritten by load_file anyway). Use on offline nodes with no HF
    # cache to avoid a hub fetch. Default True preserves original behaviour.
    image_encoder_pretrained = True
    # Architecture name for LiDAR encoder backbone.
    lidar_architecture = "resnet34"
    # Latent TF
    LTF = False

    # GPT Encoder
    # Block expansion factor for GPT layers.
    block_exp = 4
    # Number of transformer layers used in the vision backbone.
    n_layer = 2
    # Number of attention heads in transformer.
    n_head = 4
    # Embedding dropout probability.
    embd_pdrop = 0.1
    # Residual connection dropout probability.
    resid_pdrop = 0.1
    # Attention dropout probability.
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT.
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT.
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    # --- Semantic segmentation ---
    # If true use semantic segmentation as auxiliary loss.
    use_semantic = True
    # Total number of semantic segmentation classes.
    num_semantic_classes = len(TransfuserSemanticSegmentationClass)
    # Resolution at which the perspective auxiliary tasks are predicted
    perspective_downsample_factor = 1
    # Number of channels at the first deconvolution layer
    deconv_channel_num_0 = 128
    # Number of channels at the second deconvolution layer
    deconv_channel_num_1 = 64
    # Number of channels at the third deconvolution layer
    deconv_channel_num_2 = 32
    # Fraction of the down-sampling factor that will be up-sampled in the first Up-sample
    deconv_scale_factor_0 = 4
    # Fraction of the down-sampling factor that will be up-sampled in the second Up-sample.
    deconv_scale_factor_1 = 8

    # --- BEV Semantic ---
    # If true use bev semantic segmentation as auxiliary loss for training.
    use_bev_semantic = True
    # Total number of BEV semantic segmentation classes.
    num_bev_semantic_classes = len(TransfuserBEVSemanticClass)
    # Scale factor for pedestrian BEV semantic size.
    scale_pedestrian_bev_semantic_size = 2.5
    # Minimum extent for pedestrian BEV representation.
    pedestrian_bev_min_extent = 0.4
    # Number of channels for the BEV feature pyramid.
    bev_features_chanels = 64
    # Resolution at which the BEV auxiliary tasks are predicted.
    bev_down_sample_factor = 4
    # Upsampling factor for BEV features.
    bev_upsample_factor = 2

    # --- Mixed data training settings ---
    # If true use CARLA data for training.
    use_carla_data = True
    # Number of CARLA samples to use in mixed data training. -1 = use all data.
    carla_num_samples = -1
    # If true use NavSim data for training.
    use_navsim_data = False
    # NavSim data root directory.
    navsim_data_root = "data/navsim_training_cache/navtrain"
    # Size of NavSim data portion in mixed data training. -1 = use all data.
    navsim_num_samples = -1
    # If true then we also schedule number of samples from CARLA in each batch.
    schedule_carla_num_samples = False
    # If true use Waymo E2E data for training
    use_waymo_e2e_data = False
    # Number of Waymo E2E data from training split
    waymo_e2e_num_training_samples = -1
    # Waymo E2E training data root directory.
    waymo_e2e_training_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_training"
    )
    # Waymo E2E validation data root directory.
    waymo_e2e_val_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_val_rfm"
    )
    # Waymo E2E test data root directory.
    waymo_e2e_test_data_root = (
        "data/waymo_open_dataset_end_to_end_camera_v_1_0_0_test_submission"
    )
    # Waymo E2E subsample factor for training data.
    waymo_e2e_subsample_factor = 5

    @property
    def navsim_num_bev_semantic_classes(self):
        """Number of BEV semantic classes in NavSim data."""
        return len(NavSimBEVSemanticClass)

    @property
    def navsim_num_bb_classes(self):
        """Number of bb classes in NavSim data."""
        return len(NavSimBBClass)

    @property
    def mixed_data_training(self):
        """If true use mixed data for training."""
        return (
            int(self.use_navsim_data)
            + int(self.use_carla_data)
            + int(self.use_waymo_e2e_data)
            > 1
        )

    @property
    def carla_leaderboard_mode(self):
        """If true use CARLA leaderboard mode settings."""
        return (
            self.target_dataset
            in [
                TargetDataset.CARLA_LEADERBOARD2_3CAMERAS,
                TargetDataset.CARLA_LEADERBOARD2_6CAMERAS,
            ]
            and not self.mixed_data_training
        )

    # --- Visual intent head (implicit-intent + reactive-control research) ---
    # If true, add a single-channel soft BEV intent decoder (see intent_decoder.py).
    use_intent_decoder = False
    # P5b: if true, inject a FROZEN VLMIntentDecoder (loaded from vlm_intent_ckpt) as
    # the planner's intent condition via TFv6.forward(external_intent=...), instead of
    # the TFv6-feature intent head. Used to finetune backbone+planner on top of a frozen
    # VLM intent (single-mode P4a for the S baseline, multimodal P5a for M).
    use_vlm_intent = False
    vlm_intent_ckpt = None
    vlm_cache_dir = "data/p5/vlm_cache"
    vlm_manifest = "data/p4/manifest.jsonl"
    # P6 joint run: Qwen features are fetched from a per-rank live service instead
    # of a persistent VLM cache. The manifest restricts CARLAData to train routes.
    online_joint_training = False
    online_joint_validation = False
    online_vlm_socket_dir = "/tmp/lead_joint_vlm"
    # vLLM speed pilot: send existing CARLA JPG paths instead of RGB/PNG copies.
    online_vlm_use_paths = False
    joint_val_manifest = None
    joint_val_max_frames = 5000
    joint_dataloader_workers = 2
    # Offline feature extractors may wrap CARLAData with VLMIntentDataset, which
    # supplies exact/nearest cached VLM inputs itself.  In that case the base
    # dataset must not also require sparse-only VLM, anchor or lanegraph files.
    defer_vlm_inputs_to_wrapper = False
    # P5b closed-loop: at eval time there is no offline cache, so the frozen Qwen-VL must
    # run live. Qwen3-VL cannot load in the lead env (old transformers), so it runs as a
    # separate service (qwenvl env) and the agent talks to it over this Unix socket.
    # prompt mode ("drivable" for P5 / "command" for P4) is set on the SERVICE side; the
    # front-camera crop fraction within the 3-camera strip matches extract_vlm_features.py.
    vlm_service_socket = "/tmp/vlm_service.sock"
    vlm_front_frac = (1.0 / 3.0, 2.0 / 3.0)
    # P6: if true the VLM intent consumes the FULL 3-camera strip (no front crop) and the
    # service must run --prompt-mode 3cam_drivable. False = front-only (P4/P5/B1).
    vlm_3cam = False
    # Loss weight of the visual-intent heatmap term.
    visual_intent_loss_weight = 1.0
    # P5: extra Tversky (recall-weighted soft-Dice) term on the intent field to force
    # coverage of ALL feasible arms (anti-collapse). 0 disables it (P4a behaviour).
    # beta>alpha penalises missed arms (false negatives) more -> higher recall.
    intent_tversky_weight = 0.0
    intent_tversky_alpha = 0.3
    intent_tversky_beta = 0.7
    # P2: if true, feed the intent field into the planning/control head as context.
    use_control_conditioning = False
    # P5: if true, the visual-intent label is the multimodal drivable-support field
    # (all forward-reachable arms from the hdmap) instead of the single expert route.
    use_multimodal_intent = False
    # P5: forward horizon (metres) for the drivable-support flood fill.
    multimodal_intent_horizon_m = 30.0
    # B2: if true the planner emits K route arms (route query -> K*route queries, each
    # conditioned on a skeleton anchor), plus a per-mode confidence. False = single route
    # (StepA/B1/B1'). K_max slots; per-frame valid arms come from the anchor cache.
    multimodal_planner = False
    # When true, the scene-interacting multi-head scorer replaces route_conf.
    joint_scorer_replaces_conf = False
    # Eight 4 Hz states cover 2 s for long routes. A 10 m route uses four
    # states (1 s) so the scorer does not routinely extrapolate beyond it.
    joint_scorer_steps = 8
    # Route-conditioned K speed distributions; old checkpoints/configs keep one speed.
    multimodal_target_speed = False
    multimodal_planner_k = 6  # K_MAX, must match anchor_extraction.K_MAX
    # P7: one structured Qwen-Drive intent per route/speed arm. This bypasses
    # the P6 anchor embedding, anchor losses and joint scorer.
    use_semantic_intent_planner = False
    semantic_intent_query_gate_init = 0.1
    p7_intent_socket_dir = "/tmp/lead_p7_intent"
    p7_intent_cache = None  # Offline indexed JSON cache; bypasses the Qwen service.
    p7_intent_manifest = None  # Explicit frame set covered by the offline cache.
    p7_dataloader_workers = 4
    # P8: frozen single-forward Qwen-Drive -> K continuous latent intents.
    use_hidden_intent_planner = False
    planner_frame_manifest = None  # Fixed image-key subset for a planner-only control experiment.
    hidden_intent_single_path = False  # Original LEAD query layout, heads and direct expert losses.
    # Ablation: keep the K-route/K-speed hidden planner but drop Qwen tokens (no cache/service).
    hidden_intent_no_qwen = False
    qwendrive_hidden_dim = 2560  # validated against the actual service output
    hidden_intent_attention_heads = 4
    hidden_intent_socket_dir = "/tmp/lead_p8_hidden"
    hidden_intent_cache = None  # Packed FP16 token shards + complete SQLite index.
    # Cache of rgb_perturbated frames; required when sensor perturbation is enabled with a hidden cache.
    hidden_intent_cache_perturbated = None
    hidden_intent_frame_fraction = 0.1
    hidden_intent_sample_seed = 2026
    # B2: anchor cache dir (precomputed skeleton anchors, (K_MAX,5) per frame).
    anchor_cache_dir = "data/p6/anchor_cache"
    # P5+: if set, use_multimodal_intent reads the clean lane-graph corridor label from this
    # cache instead of the mushy flood-fill blob. None = old blob behaviour.
    lanegraph_label_dir = None
    # B2 anti-collapse: weight of the non-winner-arm anchor-consistency penalty. The
    # penalty is deliberately LOOSE (angular hinge + one-sided reach hinge, see
    # PlanningDecoder._multimodal_route_loss) so the anchor stays a fuzzy "which branch"
    # cue rather than a trajectory label -- binding the arm to the anchor endpoint would
    # collapse the intent/control separation the whole design rests on.
    route_anchor_loss_weight = 1.0
    # Half-angle (degrees) of the free cone around the anchor bearing: a non-winner arm
    # inside it pays nothing, so it may curve as it likes as long as it commits to that
    # branch. Wider = looser control coupling, but weaker anti-collapse pressure.
    route_anchor_tol_deg = 25.0
    # A non-winner arm is only penalised for being SHORTER than this fraction of its
    # anchor's reach (a near-zero-length arm has no meaningful bearing). Going further
    # than the anchor is free -- reach is intent, not a target.
    route_anchor_min_reach_frac = 0.5
    # B2 term 4: weight of the collision cost applied to ALL valid route arms (not just
    # the winner), which is what makes closed-loop late resolution by collision cost
    # meaningful. Requires use_collision_cost.
    route_collision_loss_weight = 1.0
    # B2 term 5: if true, penalise every valid route arm for leaving the lane-graph
    # corridor. Needed because term 4's danger field only knows vehicles/walkers, so an
    # arm driving onto grass or into oncoming lanes costs nothing there -- which is how
    # B2-final's non-winner arms went off-road with all losses still falling. Requires
    # lanegraph_label_dir (the corridor label is loaded from it even when the intent
    # decoder is off; see CARLAData).
    use_route_corridor_loss = False
    route_corridor_loss_weight = 1.0
    # Length (metres) of the off-corridor distance ramp: cost is 0 anywhere on a drivable
    # branch and climbs linearly to 1 this far off-road. Must stay long enough to still be
    # ramping where the bad arms are -- B2-final's non-winner arms sit >10 m off-road, and a
    # short ramp saturates there, leaving them on a zero-gradient plateau (the same failure a
    # gaussian blur has). Note a blur was tried first and rejected: it charged the GT expert
    # route 0.349, i.e. it fought expert fidelity. See _clipped_distance_field.
    route_corridor_reach_m = 20.0
    # B2 term 6: weight of the padding-arm confidence penalty. Padding (invalid) arms are
    # masked out of every other loss, so their route is unconstrained drift -- yet
    # B2-final gave them conf logits ~6.4, level with the real arm. Driving their
    # confidence to 0 makes conf self-sufficient instead of trusting each consumer to
    # mask by the valid flag. Set 0 to disable.
    route_pad_conf_loss_weight = 1.0
    # If true, the single `route` handed to downstream consumers (crucially closed-loop
    # control, via Prediction.pred_route) is the highest-confidence VALID arm rather than
    # slot 0. Inference-only -- it changes no loss, so it can be switched on for an existing
    # checkpoint. Off by default to keep the historical single-route behaviour bit-identical.
    #
    # Slot 0 is unsafe in closed loop because slot order follows the anchor list's REACH
    # sort, and closed-loop anchors are re-derived from the predicted blob (~1.25 m reach
    # error) instead of read from the carla.Map lane graph. Comparing the two cached anchor
    # sets over 2500 multi-arm frames: slot 0 points at a different branch (>25 deg) on
    # 74.7%, mean 55.8 deg, p90 108 deg; among frames whose top-2 arms are within 3 m
    # (20.7%), it flips on 88.8%. Open-loop eval reads GT anchors so it cannot observe this.
    #
    # Pair this with route_pad_conf_loss_weight > 0. Selection masks padding arms by the
    # anchor valid flag, but a checkpoint trained without term 6 leaves padding confidence
    # at 0.989 vs 0.414 for real arms, so its confidence ordering is not trustworthy even
    # among valid arms.
    route_select_by_conf = False
    # B2c inference-only route selector. ``legacy`` maps to route_select_by_conf so old
    # configs remain bit-compatible; explicit choices are slot0, confidence, and
    # safety_rescore. Safety rescoring treats confidence as preference and collision /
    # off-corridor scores as veto gates -- it does not blend them into a fragile reward.
    route_selection_mode = "legacy"
    # Collision is max danger over the near control horizon; off-corridor is the mean
    # clipped distance over the complete route. These thresholds are intentionally eval
    # knobs and should be selected with eval_b2c_safety_rescore.py, not assumed calibrated.
    route_safety_collision_threshold = 0.1
    route_safety_corridor_threshold = 0.1
    route_safety_near_points = 10
    # B2c': keep the confidence-selected navigation branch fixed and use collision risk
    # only to reduce target speed. The factor is 1 below the low threshold, interpolates
    # linearly, and reaches route_speed_gate_minimum_factor at the high threshold. This is
    # applied after model ensembling so it reaches the closed-loop target-speed PID.
    route_speed_safety_gate = False
    route_speed_gate_low_threshold = 0.5
    route_speed_gate_high_threshold = 0.9
    route_speed_gate_minimum_factor = 0.0
    route_speed_gate_near_points = 10
    # B2d': learned future dynamic-collision risk on the confidence-selected arm.  The
    # head is a separate checkpoint trained on frozen corridor route tokens, so enabling
    # it does not change the base model state dict.  Its speed cap is combined with the
    # B2c' current-scene cap by taking the more conservative (smaller) factor.
    route_future_safety_gate = False
    route_future_safety_head = (
        "outputs/local_training/p5_stepB2d_safety_head/safety_head_best.pth"
    )
    # Conservative held-out operating point from the B2d' audit: it intervenes on
    # 0.7% of frames while retaining 14.2% collision recall.  The gate stays disabled
    # by default until this candidate is compared in closed loop.
    route_future_gate_low_threshold = 0.95
    route_future_gate_high_threshold = 0.995
    route_future_gate_minimum_factor = 0.0
    # B3a: keep the confidence-selected spatial route fixed, expand raw + K residual
    # velocity profiles, and use a separately trained preference/collision scorer.  The
    # raw profile is retained unless its learned collision probability reaches the
    # unsafe threshold; only reachable alternatives below the safe threshold may replace
    # it.  Disabled by default so historical checkpoints remain bit-identical.
    route_velocity_scorer_gate = False
    # "gate" preserves the B3a intervention-only policy.  "baseline_guard"
    # retains the exact raw scalar (including brakes) and permits only modest,
    # high-confidence slowing. It is experimental until control-consistent
    # held-out labels qualify a scorer/threshold combination.
    # "profile_select" scores
    # every valid velocity candidate on the confidence-selected path at every
    # planning step, including the raw model candidate, and tracks the selected
    # profile's first interval instead of sending its terminal speed to PID.
    # "scene_score" is B3a-v2: encode the complete time-sampled trajectory,
    # cross-attend to planner scene memory, filter by collision-free/TTC, then
    # rank progress/comfort with imitation only as a weak prior.
    route_velocity_selection_mode = "gate"
    route_velocity_scorer_head = (
        "outputs/local_training/p5_stepB3a_velocity_scorer/velocity_scorer_best.pth"
    )
    route_velocity_scene_scorer_head = (
        "outputs/local_training/p5_stepB3a_v2_scene_scorer/"
        "trajectory_scene_scorer_best.pth"
    )
    route_velocity_vocabulary = (
        "outputs/local_training/p5_stepB3a_relative_velocity_vocab/"
        "relative_velocity_vocab_k64.npy"
    )
    # Held-out operating point: 2.53% -> 1.57% counterfactual collision rate,
    # 1.95% switches, 0.97% false switches, and no introduced GT collision.
    route_velocity_safe_threshold = 0.5
    route_velocity_unsafe_threshold = 0.8
    route_velocity_baseline_guard_safe_threshold = 0.3
    route_velocity_baseline_guard_unsafe_threshold = 0.9
    route_velocity_baseline_guard_max_slowdown_mps = 1.0
    route_velocity_baseline_guard_shadow = False
    # B3a-v2 feasibility thresholds; tune on held-out labels before closed loop.
    route_velocity_scene_collision_free_threshold = 0.5
    route_velocity_scene_ttc_threshold = 0.5
    route_velocity_profile_interval_s = 0.25
    route_velocity_max_accel_mps2 = 1.89
    route_velocity_max_decel_mps2 = 4.95
    # B3a predicted-actor gate: fixed confidence-selected path, dense-data K64
    # velocity vocabulary, CenterNet constant-velocity actor futures and SAT.
    # Keep raw unless it is predicted to collide; then choose the fastest
    # predicted-safe slowdown. This is independent of the learned scorers.
    route_predicted_actor_velocity_gate = False
    # Compute and log the gate decision, but keep the baseline target speed.
    route_predicted_actor_velocity_shadow = False
    # B3b shadow only: evaluate local same-branch Path offsets against predicted
    # actors and a copied lateral PID state; never replace executed Path/speed.
    route_local_path_shadow = False
    route_predicted_actor_velocity_vocabulary = (
        "outputs/local_training/p5_stepB3a_v2_dense_data/relative_velocity_vocab/"
        "relative_velocity_vocab_k64.npy"
    )
    route_predicted_actor_score_threshold = 0.5
    route_predicted_actor_nms_iou_threshold = 0.5
    route_predicted_actor_safety_margin_m = 0.2
    # P2.2: if true, add a differentiable collision cost on predicted waypoints.
    use_collision_cost = False
    collision_loss_weight = 1.0
    collision_sigma_m = 2.0

    @beartype
    def detailed_loss_weights(self, source_dataset: int, _: int) -> dict[str, float]:
        """Computed loss weights for all auxiliary tasks with normalization."""

        weights = {
            "loss_semantic": 1.0,
            "loss_depth": 0.00001,
            "loss_bev_semantic": 1.0,
            "loss_center_net_heatmap": 1.0,
            "loss_center_net_wh": 1.0,
            "loss_center_net_offset": 1.0,
            "loss_center_net_yaw_class": 1.0,
            "loss_center_net_yaw_res": 1.0,
            "loss_center_net_velocity": 1.0,
            "radar_loss": 1.0,
        }

        if source_dataset != SourceDataset.CARLA:
            weights["radar_loss"] = 0.0
            weights["loss_semantic"] = 0.0
            weights["loss_depth"] = 0.0
            weights["loss_center_net_velocity"] = 0.0

        if self.LTF:
            weights["loss_center_net_velocity"] = 0.0

        if not self.use_semantic:
            weights["loss_semantic"] = 0.0

        if not self.use_depth:
            weights["loss_depth"] = 0.0

        if not self.use_bev_semantic:
            weights["loss_bev_semantic"] = 0.0

        if not self.detect_boxes:
            weights["loss_center_net_heatmap"] = 0.0
            weights["loss_center_net_wh"] = 0.0
            weights["loss_center_net_offset"] = 0.0
            weights["loss_center_net_yaw_class"] = 0.0
            weights["loss_center_net_yaw_res"] = 0.0
            weights["loss_center_net_velocity"] = 0.0

        if self.training_used_lidar_steps <= 1:
            weights["loss_center_net_velocity"] = 0.0

        if not self.radar_detection:
            weights["radar_loss"] = 0.0

        # Add prefix to the loss weights based on the source dataset
        prefix = f"{SOURCE_DATASET_NAME_MAP[source_dataset]}_"
        if source_dataset == SourceDataset.CARLA:
            prefix = ""
        weights = {f"{prefix}{k}": v for k, v in weights.items()}

        # Unified planning loss, no source dataset prefix
        weights.update(
            {
                "loss_spatio_temporal_waypoints": 1.0,
                "loss_target_speed": 1.0,
                "loss_spatial_route": 1.0,
            },
        )
        # B2: per-mode confidence BCE (only active in multimodal planner mode).
        weights["loss_route_conf"] = (
            1.0 if self.multimodal_planner and not self.joint_scorer_replaces_conf else 0.0
        )
        weights["loss_joint_scorer"] = 1.0 if self.joint_scorer_replaces_conf else 0.0
        # B2 anti-collapse: non-winner arms are pushed toward their own anchor BRANCH
        # (loose hinges, not endpoint L1) so the K arms diverge. Weight tunable; too high
        # overrides winner-vs-expert fidelity.
        weights["loss_route_anchor"] = (
            self.route_anchor_loss_weight
            if self.multimodal_planner and not (self.use_semantic_intent_planner or self.use_hidden_intent_planner) else 0.0
        )
        # B2 term 4: collision cost over all valid arms (needs both flags).
        weights["loss_route_collision"] = (
            self.route_collision_loss_weight
            if (self.multimodal_planner and self.use_collision_cost)
            else 0.0
        )
        # B2 term 5: off-corridor penalty over all valid arms (needs both flags).
        weights["loss_route_corridor"] = (
            self.route_corridor_loss_weight
            if (self.multimodal_planner and self.use_route_corridor_loss
                and not (self.use_semantic_intent_planner or self.use_hidden_intent_planner))
            else 0.0
        )
        # B2 term 6: push padding arms' confidence to 0.
        weights["loss_route_pad_conf"] = (
            self.route_pad_conf_loss_weight
            if self.multimodal_planner and not self.joint_scorer_replaces_conf else 0.0
        )

        # Disable planning losses during pretraining
        if not self.use_planning_decoder:
            weights["loss_spatio_temporal_waypoints"] = 0.0
            weights["loss_spatial_route"] = 0.0
            weights["loss_target_speed"] = 0.0

        # Visual-intent head (no source-dataset prefix)
        weights["loss_visual_intent"] = (
            self.visual_intent_loss_weight if self.use_intent_decoder else 0.0
        )
        # Reactive-control collision cost (P2.2)
        weights["loss_collision"] = (
            self.collision_loss_weight if self.use_collision_cost else 0.0
        )

        return weights

    @property
    def log_scalars_frequency(self):
        """How often to log scalar values during training."""
        if self.debug_mode:
            return 1
        try:
            with open(
                os.path.join(
                    self.lead_project_root,
                    "slurm/configs/wandb_log_frequency_training_scalar.txt",
                ),
            ) as f:
                return int(f.readline().strip())
        except Exception as e:
            LOG.error(f"Error reading log frequency file: {e}.")
            return 1

    @property
    def log_images_frequency(self):
        """How often to log images during training."""
        if self.debug_mode:
            return 100
        try:
            with open(
                os.path.join(
                    self.lead_project_root,
                    "slurm/configs/wandb_log_frequency_training_images.txt",
                ),
            ) as f:
                return int(f.readline().strip())
        except Exception as e:
            LOG.error(f"Error reading log frequency file: {e}.")
            return 100

    @overridable_property
    def log_wandb(self):
        """If true log metrics to Weights & Biases."""
        if self.debug_mode:
            return False
        return True

    # --- Hardware configuration ---
    @property
    def rank(self):
        """Current process rank in distributed training."""
        return int(os.environ.get("RANK", "0"))

    @property
    def world_size(self):
        """Total number of processes in distributed training."""
        return int(os.environ.get("WORLD_SIZE", "1"))

    @property
    def local_rank(self):
        """Local rank of current process on the node."""
        return int(os.environ.get("LOCAL_RANK", "0"))

    @property
    def device(self):
        """PyTorch device to use for training."""
        return torch.device(
            f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu",
        )

    @overridable_property
    def assigned_cpu_cores(self):
        """Number of CPU cores assigned to this job."""
        if "SLURM_JOB_ID" in os.environ:
            cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
            if cpus_per_task:
                return int(cpus_per_task)
        return min(os.cpu_count() or 8, 144)

    @property
    def workers_per_cpu_cores(self):
        """Number of data loader workers per CPU core."""
        if not self.mixed_data_training and not self.use_carla_data:
            return 1
        return 1

    def training_dict(self) -> dict[str, Any]:
        """Convert training configuration to a dictionary for serialization and logging."""
        out = {}
        cls = self.__class__
        for k, v in cls.__dict__.items():
            if isinstance(v, property):
                try:
                    out[k] = getattr(self, k)
                except Exception:
                    pass
            else:
                if not k.startswith("__") and not callable(v):
                    out[k] = v
        for k, v in self.__dict__.items():
            if isinstance(v, property):
                try:
                    out[k] = getattr(self, k)
                except Exception:
                    pass
            else:
                if not k.startswith("__") and not callable(v):
                    out[k] = v
        return out
