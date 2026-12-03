import copy
import logging
import math
import os
import sys
import traceback
import warnings
from itertools import islice
from pathlib import Path

import matplotlib
import torch
from beartype import beartype
from torch.distributed.elastic.multiprocessing.errors import record
from tqdm import tqdm

from lead.common.constants import SourceDataset
from lead.common.logging_config import setup_logging
from lead.common.stage_timing import StageTimingRecorder
from lead.data_loader.waymo_e2e_dataset import evaluate_waymo_e2e
from lead.training import training_utils
from lead.training.logger import Logger

matplotlib.use("Agg")  # non-GUI backend for headless servers

setup_logging()
LOG = logging.getLogger(__name__)

warnings.filterwarnings("error")
warnings.filterwarnings(
    "ignore",
    message=r".*cuDNN SDPA backward got grad_output\.strides\(\).*",
)
warnings.filterwarnings(
    "ignore",
    message="Grad strides do not match bucket view strides",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*argument 'device' of Tensor\.pin_memory\(\) is deprecated.*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*argument 'device' of Tensor\.is_pinned\(\) is deprecated.*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*Caught DeprecationWarning in pin memory thread.*",
)
warnings.filterwarnings("ignore", category=UserWarning, message=".*epoch parameter.*")
warnings.filterwarnings(
    "ignore",
    category=ResourceWarning,
    message="Implicitly cleaning up.*TemporaryDirectory.*",
)


class Trainer:
    def __init__(self):
        self.config = training_utils.initialize_config()
        self.timing = StageTimingRecorder.from_environment(
            "train", self.config.rank, self.config.device,
        )

        self.ssd_cache = training_utils.initialize_training_session_cache(self.config)
        self.num_worker = training_utils.initialize_torch(self.config)
        self.model_wrapper, self.cur_epoch = training_utils.initialize_model(
            self.config,
        )
        self.model = self.model_wrapper
        if isinstance(self.model_wrapper, torch.nn.parallel.DistributedDataParallel):
            self.model = self.model_wrapper.module
        self.dataloader, self.sampler = training_utils.initialize_dataloader(
            self.config,
            self.ssd_cache,
            self.num_worker,
        )

        # Predict how long the training will take
        self.gradient_steps_per_epoch = int(len(self.dataloader))
        self.total_gradient_steps = self.gradient_steps_per_epoch * self.config.epochs

        if self.config.rank == 0:
            LOG.info(
                f"Training for {self.config.epochs} epochs, "
                f"{self.gradient_steps_per_epoch} gradient steps per epoch, "
                f"total {self.total_gradient_steps} gradient steps.",
            )

        # Set up optimizer
        self.optimizer, self.scheduler, self.scaler, self.gradient_steps_skipped = (
            training_utils.initialize_optimizer(
                model_wrapper=self.model_wrapper,
                model=self.model,
                config=self.config,
                gradient_steps_per_epoch=self.gradient_steps_per_epoch,
            )
        )

        training_utils.save_config(self.config, self.config.rank)

        self.step = 0

        self.logger = Logger(
            config=self.config,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            continue_step=int(self.cur_epoch * self.gradient_steps_per_epoch),
            dataset=self.dataloader.dataset,
            dataloader=self.dataloader,
            total_gradient_steps=self.total_gradient_steps,
        )
        self.online_vlm_client = None
        self.p7_intent_client = None
        self.p7_intent_cache = None
        self.p7_empty_batches = 0
        self.p8_hidden_client = None
        if self.config.use_hidden_intent_planner:
            if (self.config.use_semantic_intent_planner or self.config.online_joint_training
                    or self.config.use_vlm_intent):
                raise ValueError("P8 hidden training must bypass P6 and P7 AR services")
            if self.config.hidden_intent_no_qwen:
                if self.config.hidden_intent_cache or self.config.hidden_intent_cache_perturbated:
                    raise ValueError("hidden_intent_no_qwen must not read a Qwen hidden cache")
                LOG.info("P8 no-Qwen ablation: K-mode planner conditioned on navigation and speed only")
            elif self.config.hidden_intent_cache:
                from lead.tfv6.hidden_state_cache import HiddenStateCache
                if self.config.use_sensor_perburtation and not self.config.hidden_intent_cache_perturbated:
                    raise ValueError("Sensor perturbation with a P8 hidden cache requires hidden_intent_cache_perturbated")
                self.p8_hidden_client = HiddenStateCache(self.config.hidden_intent_cache,
                                                         self.config.hidden_intent_cache_perturbated)
                LOG.info("P8 reads frozen Qwen tokens from cache: %s (perturbated: %s)",
                         self.config.hidden_intent_cache, self.config.hidden_intent_cache_perturbated)
            else:
                from lead.inference.qwendrive_hidden_client import QwenDriveHiddenClient
                socket_path = Path(self.config.hidden_intent_socket_dir) / f"rank{self.config.local_rank}.sock"
                self.p8_hidden_client = QwenDriveHiddenClient(socket_path)
        if self.config.use_semantic_intent_planner:
            if self.config.online_joint_training or self.config.use_vlm_intent:
                raise ValueError("P7 semantic training cannot use the P6 hidden-state service")
            if self.config.p7_intent_cache:
                from lead.tfv6.semantic_intent_cache import IntentCache

                self.p7_intent_cache = IntentCache(
                    self.config.p7_intent_cache, self.config.p7_intent_manifest,
                )
                LOG.info("P7 reads offline intents from %s", self.config.p7_intent_cache)
            else:
                from lead.inference.qwendrive_intent_client import QwenDriveIntentClient

                socket_path = Path(self.config.p7_intent_socket_dir) / (
                    f"rank{self.config.local_rank}.sock"
                )
                self.p7_intent_client = QwenDriveIntentClient(str(socket_path), timeout=1800)
        self.online_vlm_prefetch = os.environ.get("LEAD_QWEN_PREFETCH", "0") == "1"
        self.p7_intent_prefetch = os.environ.get("P7_INTENT_PREFETCH", "0") == "1"
        if self.config.online_joint_training:
            from lead.inference.vlm_client import VLMServiceClient

            socket_path = Path(self.config.online_vlm_socket_dir) / (
                f"rank{self.config.local_rank}.sock"
            )
            self.online_vlm_client = VLMServiceClient(str(socket_path), timeout=600)
            if self.online_vlm_prefetch:
                LOG.info("Online VLM one-batch lookahead enabled on rank %d", self.config.rank)
        self.joint_val_loader = None
        self.best_joint_val = float("inf")
        if self.config.online_joint_training and self.config.joint_val_manifest:
            from lead.data_loader.carla_dataset import CARLAData
            from lead.training.mixed_training_utils import mixed_data_collate_fn

            val_config = copy.copy(self.config)
            val_config.vlm_manifest = self.config.joint_val_manifest
            val_config.online_joint_validation = True
            val_config.carla_num_samples = -1
            val_dataset = CARLAData(root=val_config.carla_data, config=val_config)
            val_sampler = torch.utils.data.DistributedSampler(
                val_dataset, num_replicas=self.config.world_size,
                rank=self.config.rank, shuffle=False,
            )
            self.joint_val_loader = torch.utils.data.DataLoader(
                val_dataset, sampler=val_sampler,
                batch_size=max(1, self.config.batch_size // self.config.world_size),
                num_workers=1, pin_memory=True, prefetch_factor=1,
                persistent_workers=True, collate_fn=mixed_data_collate_fn,
            )

    @beartype
    def schedule_loss_weights(self, epoch: int):
        """Schedule loss weights for different datasets based on the epoch."""
        self.detailed_loss_weights = {}
        if self.config.use_carla_data:
            carla_loss_weights = self.config.detailed_loss_weights(
                SourceDataset.CARLA,
                epoch,
            )
            self.detailed_loss_weights.update(carla_loss_weights)
        if self.config.use_navsim_data:
            navsim_loss_weights = self.config.detailed_loss_weights(
                SourceDataset.NAVSIM,
                epoch,
            )
            self.detailed_loss_weights.update(navsim_loss_weights)
        if self.config.use_waymo_e2e_data:
            waymo_e2e_loss_weights = self.config.detailed_loss_weights(
                SourceDataset.WAYMO_E2E_2025,
                epoch,
            )
            self.detailed_loss_weights.update(waymo_e2e_loss_weights)

        total_loss_weight = sum(self.detailed_loss_weights.values())
        for key in self.detailed_loss_weights:
            self.detailed_loss_weights[key] /= (
                total_loss_weight  # Normalize to sum to 1
            )

    def train_loop(self):
        for epoch in range(self.cur_epoch, self.config.epochs):
            timing = self.timing.start("epoch", epoch=epoch)
            with timing.phase("setup"):
                setup = self.timing.start("epoch_setup", epoch=epoch)
                with setup.phase("dataset_shuffle"):
                    self.dataloader.dataset.shuffle(epoch)
                with setup.phase("sampler_and_loss_schedule"):
                    self.sampler.update_batch_sizes(epoch)
                    self.schedule_loss_weights(epoch)
                setup.finish()
            with timing.phase("training"):
                rfm_score = self.train()

            if self.joint_val_loader is not None:
                with timing.phase("validation"):
                    self.validate_joint_online(epoch)

            # Save model
            if self.config.rank == 0:
                with timing.phase("checkpoint_save"):
                    self.save(rfm_score)

            if torch.distributed.is_initialized():
                with timing.phase("epoch_barrier"):
                    torch.distributed.barrier()

            timing.finish()
            self.cur_epoch += 1

    def validate_joint_online(self, epoch: int):
        """Select a checkpoint on held-out routes, not the falling train loss."""
        self.model.eval()
        per_gpu_batch = max(1, self.config.batch_size // self.config.world_size)
        max_batches = math.ceil(
            self.config.joint_val_max_frames / (self.config.world_size * per_gpu_batch)
        )
        total = count = 0.0
        with torch.inference_mode():
            for data in islice(self.joint_val_loader, max_batches):
                if self.config.online_vlm_use_paths:
                    batch_size = len(data["vlm_path"])
                    hidden = self.online_vlm_client.extract_paths(data.pop("vlm_path"))
                else:
                    rgb = data.pop("vlm_rgb")
                    batch_size = len(rgb)
                    hidden = self.online_vlm_client.extract_batch(rgb.numpy())
                data["vlm_hidden"] = torch.from_numpy(hidden.copy()).to(self.config.device)
                with torch.amp.autocast(
                    device_type="cuda", dtype=self.config.torch_float_type,
                    enabled=self.config.use_mixed_precision_training,
                ):
                    prediction = self.model(data=data)
                    losses, _ = self.model.compute_loss(prediction, data)
                metric = losses["loss_joint_scorer"] + losses["loss_spatial_route"]
                total += float(metric.item()) * batch_size
                count += batch_size
        sums = torch.tensor([total, count], device=self.config.device, dtype=torch.float64)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
        value = float(sums[0] / sums[1].clamp_min(1))
        if self.config.rank == 0:
            LOG.info("joint held-out epoch=%d frames=%d scorer+route=%.5f",
                     epoch, int(sums[1]), value)
            if value < self.best_joint_val:
                self.best_joint_val = value
                path = Path(self.config.logdir) / "model_best_joint.pth"
                tmp = path.with_suffix(".tmp.pth")
                torch.save(self.model.state_dict(), tmp)
                os.replace(tmp, path)
                LOG.info("saved best joint model: %s", path)

    @beartype
    def train(self) -> float | None:
        self.model_wrapper.train()

        # Separate iterator creation/reset and next() waiting from GPU work.
        iterator_timing = self.timing.start("loader_iterator", epoch=self.cur_epoch)
        with iterator_timing.phase("create_or_reset_iterator"):
            batches = iter(self.dataloader)
        iterator_timing.finish()
        prefetch = None
        if self.online_vlm_client is not None and self.online_vlm_prefetch:
            from lead.inference.vlm_client import OnlineVLMPrefetcher

            prefetch = OnlineVLMPrefetcher(
                self.online_vlm_client, use_paths=self.config.online_vlm_use_paths,
            )
            prefetch.advance(batches)
        p8_prefetch = None
        if self.p8_hidden_client is not None and os.environ.get("P8_HIDDEN_PREFETCH", "0") == "1":
            from lead.inference.qwendrive_intent_client import QwenDriveIntentPrefetcher
            p8_prefetch = QwenDriveIntentPrefetcher(self.p8_hidden_client)
            p8_prefetch.advance(batches)
        p7_prefetch = None
        if self.p7_intent_client is not None and self.p7_intent_prefetch:
            from lead.inference.qwendrive_intent_client import QwenDriveIntentPrefetcher

            p7_prefetch = QwenDriveIntentPrefetcher(self.p7_intent_client)
            p7_prefetch.advance(batches)
            LOG.info("P7 Qwen-Drive one-batch lookahead enabled on rank %d", self.config.rank)
        for epoch_iteration in tqdm(
            range(self.gradient_steps_per_epoch), disable=self.config.rank != 0,
        ):
            if prefetch is not None:
                request_index = prefetch.current_request_index
            elif self.online_vlm_client is not None:
                request_index = self.online_vlm_client.batch_requests
            else:
                request_index = self.step
            timing = self.timing.start(
                "train_step", index=request_index, force=epoch_iteration < 5,
                epoch=self.cur_epoch, step=epoch_iteration,
                global_step=self.cur_epoch * self.gradient_steps_per_epoch + epoch_iteration,
                request_index=request_index if self.online_vlm_client is not None else None,
            )
            with timing.phase("data_wait"):
                if prefetch is not None:
                    data = prefetch.current_data
                elif p8_prefetch is not None:
                    data = p8_prefetch.current_data
                elif p7_prefetch is not None:
                    data = p7_prefetch.current_data
                else:
                    try:
                        data = next(batches)
                    except StopIteration:
                        data = None
                if data is None:
                    timing.finish(status="loader_exhausted")
                    break
            if self.online_vlm_client is not None:
                with timing.phase("qwen_wait" if prefetch is not None else "qwen_request"):
                    if prefetch is not None:
                        hidden = prefetch.result()
                    elif self.config.online_vlm_use_paths:
                        hidden = self.online_vlm_client.extract_paths(data.pop("vlm_path"))
                    else:
                        rgb = data.pop("vlm_rgb")
                        hidden = self.online_vlm_client.extract_batch(rgb.numpy())
                if prefetch is not None:
                    data.pop("vlm_path" if self.config.online_vlm_use_paths else "vlm_rgb")
                    # Qwen starts on batch t+1 while the planner trains on batch t.
                    with timing.phase("next_batch_prefetch"):
                        prefetch.advance(batches)
                # np.frombuffer in the socket client is read-only; copy before
                # making a Tensor, then transfer just this mini-batch to the GPU.
                with timing.phase("hidden_to_gpu", gpu=True):
                    data["vlm_hidden"] = torch.from_numpy(hidden.copy()).to(
                        self.config.device, non_blocking=True,
                    )
            if self.p8_hidden_client is not None:
                from lead.inference.qwendrive_intent_client import NAV_COMMANDS
                paths = data.pop("p7_image_path")
                with timing.phase("hidden_cache_read" if self.config.hidden_intent_cache else "qwendrive_hidden_wait"):
                    if p8_prefetch is not None:
                        arrays = p8_prefetch.result()
                    else:
                        command = data["command"]
                        if command.ndim != 2 or command.shape[1] != 6 or not (command.sum(1) == 1).all():
                            raise ValueError("P8 requires six-way one-hot navigation")
                        navigation = [NAV_COMMANDS[i] for i in command.argmax(1).tolist()]
                        arrays = self.p8_hidden_client.generate_batch(paths, navigation, data["speed"].tolist())
                if arrays["qwen_hidden"].shape[-1] != self.config.qwendrive_hidden_dim:
                    raise ValueError("Qwen hidden dimension differs from configured adapter")
                if self.config.rank == 0 and self.step % 50 == 0:
                    LOG.info("P8 hidden source: %s", self.p8_hidden_client.last_metrics)
                if p8_prefetch is not None:
                    with timing.phase("next_batch_prefetch"):
                        p8_prefetch.advance(batches)
                with timing.phase("hidden_to_gpu", gpu=True):
                    data.update({key: torch.from_numpy(value).to(self.config.device, non_blocking=True)
                                 for key, value in arrays.items()})
            if self.p7_intent_client is not None or self.p7_intent_cache is not None:
                from lead.inference.qwendrive_intent_client import NAV_COMMANDS
                from lead.tfv6.semantic_intent_slots import service_results_to_tensors

                paths = data.pop("p7_image_path")
                if p7_prefetch is not None:
                    navigation = p7_prefetch.current_navigation
                    with timing.phase("qwendrive_wait"):
                        results = p7_prefetch.result()
                    # Start Qwen on batch t+1 before training the current batch.
                    with timing.phase("next_batch_prefetch"):
                        p7_prefetch.advance(batches)
                else:
                    command = data["command"]
                    if command.ndim != 2 or command.shape[1] != 6 or not (command.sum(1) == 1).all():
                        raise ValueError("P7 requires six-way one-hot navigation commands")
                    navigation = [NAV_COMMANDS[index] for index in command.argmax(1).tolist()]
                    source = self.p7_intent_cache or self.p7_intent_client
                    with timing.phase("intent_cache_read" if self.p7_intent_cache else "qwendrive_intent"):
                        results = source.generate_batch(
                            paths, navigation, data["speed"].tolist(),
                        )
                with timing.phase("qwendrive_parse"):
                    semantic = service_results_to_tensors(
                        results, navigation, capacity=self.config.multimodal_planner_k,
                    )
                    if bool(semantic["semantic_intent_fallback"].all()):
                        self.p7_empty_batches += 1
                        if self.p7_empty_batches >= 10:
                            raise RuntimeError(
                                "P7 received no usable intent for ten consecutive batches; "
                                "stopping instead of training an unintended LEAD-only baseline"
                            )
                    else:
                        self.p7_empty_batches = 0
                    data.update(semantic)
                    if self.config.rank == 0 and self.step % 50 == 0:
                        real_counts = semantic["semantic_intent_valid"].sum(1)
                        real_counts[semantic["semantic_intent_fallback"]] = 0
                        LOG.info("P7 intent batch: valid=%d/%d, fallback=%d/%d",
                                 int(semantic["semantic_intent_valid"].sum()),
                                 len(paths) * self.config.multimodal_planner_k,
                                 int(semantic["semantic_intent_fallback"].sum()), len(paths))
                        LOG.info("P7 real branch histogram (0..K, before fallback): %s",
                                 torch.bincount(real_counts, minlength=self.config.multimodal_planner_k + 1).tolist())
            loss = torch.zeros(
                1,
                dtype=self.config.torch_float_type,
                device=self.config.device,
            )
            data["iteration"] = epoch_iteration
            data["training_step"] = self.step
            with torch.amp.autocast(
                device_type="cuda",
                dtype=self.config.torch_float_type,
                enabled=self.config.use_mixed_precision_training,
            ):
                # Forward pass
                with timing.phase("model_forward", gpu=True):
                    predictions = self.model_wrapper(data=data)
                with timing.phase("loss_and_labels", gpu=True):
                    losses, log = self.model.compute_loss(
                        predictions=predictions,
                        data=data,
                    )
                self.step += 1

                # Sum up losses
                with timing.phase("loss_weighting", gpu=True):
                    for key, value in losses.items():
                        loss += self.detailed_loss_weights[key] * value.reshape(1)
                    scaled_loss = {
                        key: self.detailed_loss_weights[key] * value
                        for key, value in losses.items()
                    }
            # Important to backprop outside the autocast context
            with timing.phase("backward_ddp", gpu=True):
                self.scaler.scale(loss).backward()

            if self.p8_hidden_client is not None and self.config.rank == 0 and self.step % 50 == 0:
                encoder = self.model.planning_decoder.hidden_intent_encoder
                norms = [p.grad.detach().float().norm() / self.scaler.get_scale()
                         for p in encoder.parameters() if p.grad is not None]
                if norms:
                    LOG.info("P8 adapter/intent gradient norm=%.6g", torch.stack(norms).norm().item())
            # Gradient step
            with timing.phase("optimizer_and_scheduler", gpu=True):
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.gradient_steps_skipped += int(
                    scale_before > self.scaler.get_scale(),
                )
                if not (scale_before > self.scaler.get_scale()):
                    self.scheduler.step(
                        self.gradient_steps_per_epoch * self.cur_epoch + epoch_iteration,
                    )
                if self.scaler.get_scale() > self.config.grad_scaler_max_grad_scale:
                    self.scaler.update(new_scale=self.config.grad_scaler_max_grad_scale)

            with timing.phase("logging_and_zero_grad", gpu=True):
                self.logger.log_train(
                    epoch_iteration=epoch_iteration,
                    cur_epoch=self.cur_epoch,
                    unscaled_loss=losses,
                    scaled_loss=scaled_loss,
                    data=data,
                    step=int(self.cur_epoch * self.gradient_steps_per_epoch)
                    + epoch_iteration,
                    gradient_steps_skipped=self.gradient_steps_skipped,
                    log=log,
                    predictions=predictions,
                )
                self.optimizer.zero_grad(set_to_none=True)
            timing.finish()
        if prefetch is not None:
            prefetch.close()
        if p8_prefetch is not None:
            p8_prefetch.close()
        if p7_prefetch is not None:
            p7_prefetch.close()
        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda",
            dtype=self.config.torch_float_type,
            enabled=self.config.use_mixed_precision_training,
        ):
            rfm_score = None
            if self.config.use_waymo_e2e_data:
                rfm_score = evaluate_waymo_e2e(self.model, self.config)
                self.logger.logs({"rfm": rfm_score})
        return rfm_score

    @beartype
    def save(self, rfm_score: float | None = None):
        if not self.config.save_model_checkpoint:
            return

        # Save best Waymo E2E model based on RFM score
        if self.config.use_waymo_e2e_data:
            potential_path = os.path.join(
                self.config.logdir,
                f"model_best_rfm_{self.cur_epoch}_{rfm_score:04f}.pth",
            )
            current_bests = os.listdir(self.config.logdir)
            current_bests = [f for f in current_bests if f.startswith("model_best_rfm")]
            new_best = False
            if len(current_bests) == 0 or all(
                rfm_score > float(f.split("_")[-1][:-4]) for f in current_bests
            ):
                torch.save(
                    self.model.state_dict(),
                    potential_path,
                )
                LOG.info(
                    f"New best Waymo E2E RFM score: {rfm_score:.4f}, saved model to {potential_path}",
                )
                new_best = True
            if new_best:
                for f in current_bests:
                    os.remove(os.path.join(self.config.logdir, f))

        if self.config.use_zero_redundancy and torch.cuda.device_count() > 1:
            # To save the whole optimizer we need to gather it on GPU 0.
            self.optimizer.consolidate_state_dict(0)

        # The parallel weights are named differently with the module.
        # We remove that, so that we can load the model with the same code.
        torch.save(
            self.model.state_dict(),
            os.path.join(self.config.logdir, f"model_{self.cur_epoch:04d}.pth"),
        )
        LOG.info(f"Saved model checkpoint for epoch {self.cur_epoch}.")
        torch.save(
            self.optimizer.state_dict(),
            os.path.join(self.config.logdir, f"optimizer_{self.cur_epoch:04d}.pth"),
        )
        LOG.info(f"Saved optimizer checkpoint for epoch {self.cur_epoch}.")
        torch.save(
            self.scheduler.state_dict(),
            os.path.join(self.config.logdir, f"scheduler_{self.cur_epoch:04d}.pth"),
        )
        LOG.info(f"Saved scheduler checkpoint for epoch {self.cur_epoch}.")
        if self.scaler is not None:
            torch.save(
                self.scaler.state_dict(),
                os.path.join(self.config.logdir, f"scaler_{self.cur_epoch:04d}.pth"),
            )
            LOG.info(f"Saved scaler checkpoint for epoch {self.cur_epoch}.")
        with open(
            os.path.join(
                self.config.logdir,
                f"gradient_steps_skipped_{self.cur_epoch:04d}.txt",
            ),
            "w",
        ) as f:
            f.write(str(self.gradient_steps_skipped))
        LOG.info(f"Saved gradient steps skipped for epoch {self.cur_epoch}.")

        # Remove last epochs files to avoid accumulating storage
        if self.cur_epoch > 0:
            last_model_file = os.path.join(
                self.config.logdir,
                f"model_{self.cur_epoch - 1:04d}.pth",
            )
            last_optimizer_file = os.path.join(
                self.config.logdir,
                f"optimizer_{self.cur_epoch - 1:04d}.pth",
            )
            last_scheduler_file = os.path.join(
                self.config.logdir,
                f"scheduler_{self.cur_epoch - 1:04d}.pth",
            )
            last_scaler_file = os.path.join(
                self.config.logdir,
                f"scaler_{self.cur_epoch - 1:04d}.pth",
            )
            last_gradient_steps_skipped_file = os.path.join(
                self.config.logdir,
                f"gradient_steps_skipped_{self.cur_epoch - 1:04d}.txt",
            )

            if (
                os.path.isfile(last_model_file)
                and self.cur_epoch not in self.config.epoch_checkpoints_keep
            ):
                os.remove(last_model_file)
                LOG.info(f"Removed model checkpoint for epoch {self.cur_epoch - 1}.")
            if os.path.isfile(last_optimizer_file):
                os.remove(last_optimizer_file)
                LOG.info(
                    f"Removed optimizer checkpoint for epoch {self.cur_epoch - 1}.",
                )
            if os.path.isfile(last_scheduler_file):
                os.remove(last_scheduler_file)
                LOG.info(
                    f"Removed scheduler checkpoint for epoch {self.cur_epoch - 1}.",
                )
            if os.path.isfile(last_scaler_file):
                os.remove(last_scaler_file)
                LOG.info(f"Removed scaler checkpoint for epoch {self.cur_epoch - 1}.")
            if os.path.isfile(last_gradient_steps_skipped_file):
                os.remove(last_gradient_steps_skipped_file)
                LOG.info(
                    f"Removed gradient steps skipped for epoch {self.cur_epoch - 1}.",
                )


def _fast_fail_excepthook(exc_type, exc_value, exc_tb):
    # Print the traceback, then hard-exit to skip slow DataLoader worker
    # teardown (persistent_workers + pin_memory thread can hang for minutes).
    traceback.print_exception(exc_type, exc_value, exc_tb)
    os._exit(1)


@record  # Records error and tracebacks in case of failure
def main():
    sys.excepthook = _fast_fail_excepthook
    training_utils.increase_limit_file_descriptors()
    Trainer().train_loop()


if __name__ == "__main__":
    training_utils.set_start_method()
    main()
