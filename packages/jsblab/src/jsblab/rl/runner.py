import os
from pathlib import Path

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from jsblab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from jsblab.rl.vecenv_wrapper import RslRlVecEnvWrapper


def observation_normalization_samples(observations, group_std):
    """Two symmetric samples per reset row, used only to initialize moments."""
    samples = torch.cat((observations, observations), dim=0)
    for name, std in group_std.items():
        if name not in observations:
            raise ValueError(f"Unknown observation group for normalization: {name}")
        values = observations[name]
        if not isinstance(values, torch.Tensor) or values.ndim != 2:
            raise ValueError(
                "Normalization priors require flat batched observation groups."
            )
        scale = values.new_tensor(std)
        if scale.shape != (values.shape[1],) or not bool(
            (torch.isfinite(scale) & (scale > 0)).all()
        ):
            raise ValueError(
                f"Normalization prior must give one positive finite std per column: {name}"
            )
        samples[name] = torch.cat((values - scale, values + scale), dim=0)
    return samples


class JsblabOnPolicyRunner(OnPolicyRunner):
    """Base runner that persists environment state across checkpoints."""

    env: RslRlVecEnvWrapper
    export_onnx_on_save: bool = False
    """Export the policy to ONNX, with metadata attached, on every checkpoint save."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        # Strip None-valued optional configs so MLPModel doesn't receive them.
        for key in ("actor", "critic"):
            if key in train_cfg:
                for opt in ("cnn_cfg", "distribution_cfg"):
                    if train_cfg[key].get(opt) is None:
                        train_cfg[key].pop(opt, None)
                if train_cfg[key].get("rnn_type") is None:
                    for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                        train_cfg[key].pop(opt, None)
        logger = train_cfg["logger"]
        if logger == "wandb":
            train_cfg["logger"] = {
                "class_name": "WandbLogWriter",
                "project_name": train_cfg["wandb_project"],
            }
        elif logger != "tensorboard":
            train_cfg["logger"] = {"class_name": logger}
        super().__init__(env, train_cfg, log_dir, device)

    @torch.no_grad()
    def initialize_observation_normalization(self, group_std):
        """Initialize rsl-rl's public empirical normalizers without stepping physics."""
        observations = self.env.get_observations().to(self.device)
        samples = observation_normalization_samples(observations, group_std)
        self.alg.train_mode()
        self.alg.actor.update_normalization(samples)
        self.alg.critic.update_normalization(samples)

    def export_policy_to_onnx(
        self, path: str, filename: str = "policy.onnx", verbose: bool = False
    ) -> None:
        """Export policy to ONNX format using legacy export path.

        Overrides the base implementation to set dynamo=False, avoiding warnings about
        dynamic_axes being deprecated with the new TorchDynamo export path
        (torch>=2.9 default).
        """
        onnx_model = self.alg.get_policy().as_onnx()
        onnx_model.to("cpu")
        onnx_model.eval()
        os.makedirs(path, exist_ok=True)
        torch.onnx.export(
            onnx_model,
            onnx_model.get_dummy_inputs(),  # ty: ignore[call-non-callable]
            os.path.join(path, filename),
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=onnx_model.input_names,  # ty: ignore[invalid-argument-type]
            output_names=onnx_model.output_names,  # ty: ignore[invalid-argument-type]
            dynamic_axes={},
            dynamo=False,
        )

    @staticmethod
    def _get_export_paths(checkpoint_path: str) -> tuple[Path, str, Path]:
        """Resolve ONNX export paths from a checkpoint path."""
        export_dir = Path(checkpoint_path).parent
        filename = f"{export_dir.name}.onnx"
        return export_dir, filename, export_dir / filename

    def _get_run_name(self) -> str:
        """Run name, taken from the log directory."""
        log_dir = self.logger.log_dir
        return Path(log_dir).name if log_dir else "local"

    def _upload_model(self, path: str) -> None:
        """Upload a model file through the log writer."""
        if self.cfg["upload_model"]:
            self.logger.save_model(path, self.current_learning_iteration)

    def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
        """Return the metadata attached to the exported ONNX policy.

        Override this in a subclass to add or change metadata fields, e.g.::

          def get_export_metadata(self, run_name):
            metadata = super().get_export_metadata(run_name)
            metadata["my_field"] = ...
            return metadata
        """
        return get_base_metadata(self.env.unwrapped, run_name)

    def _export_onnx_with_metadata(self, checkpoint_path: str) -> None:
        policy_dir, filename, onnx_path = self._get_export_paths(checkpoint_path)
        try:
            self.export_policy_to_onnx(str(policy_dir), filename)
            metadata = self.get_export_metadata(self._get_run_name())
            attach_metadata_to_onnx(str(onnx_path), metadata)
            self._upload_model(str(onnx_path))
        except Exception as e:
            print(f"[WARN] ONNX export failed (training continues): {e}")

    def save(self, path: str, infos=None) -> None:
        """Save checkpoint.

        Extends the base implementation to persist the environment's
        common_step_counter, to respect the ``upload_model`` config flag and, when
        ``export_onnx_on_save`` is set, to export the policy to ONNX.
        """
        env_state = {
            "common_step_counter": self.env.unwrapped.common_step_counter,
            "backend_model_id": self.env.unwrapped.sim.model_id,
            "task_id": getattr(self.env.unwrapped, "task_id", None),
        }
        infos = {**(infos or {}), "env_state": env_state}
        # Inline base OnPolicyRunner.save() to conditionally gate W&B upload.
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = infos
        torch.save(saved_dict, path)
        self._upload_model(path)
        if self.export_onnx_on_save:
            self._export_onnx_with_metadata(path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        """Load checkpoint.

        Extends the base implementation to:
        1. Restore common_step_counter to preserve curricula state.
        2. Migrate legacy checkpoints (actor.* -> mlp.*, actor_obs_normalizer.*
          -> obs_normalizer.*) to the current format (rsl-rl>=4.0).
        """
        loaded_dict = torch.load(path, map_location=map_location, weights_only=False)
        flight = loaded_dict.get("infos", {}).get("env_state", {})
        for key, value in (
            ("backend_model_id", self.env.unwrapped.sim.model_id),
            ("task_id", getattr(self.env.unwrapped, "task_id", None)),
        ):
            if key not in flight or flight[key] != value:
                raise ValueError(
                    f"Checkpoint {key} differs from the current flight task."
                )

        if "model_state_dict" in loaded_dict:
            print(f"Detected legacy checkpoint at {path}. Migrating to new format...")
            model_state_dict = loaded_dict.pop("model_state_dict")
            actor_state_dict = {}
            critic_state_dict = {}

            for key, value in model_state_dict.items():
                # Migrate actor keys.
                if key.startswith("actor."):
                    new_key = key.replace("actor.", "mlp.")
                    actor_state_dict[new_key] = value
                elif key.startswith("actor_obs_normalizer."):
                    new_key = key.replace("actor_obs_normalizer.", "obs_normalizer.")
                    actor_state_dict[new_key] = value
                elif key in ["std", "log_std"]:
                    actor_state_dict[key] = value

                # Migrate critic keys.
                if key.startswith("critic."):
                    new_key = key.replace("critic.", "mlp.")
                    critic_state_dict[new_key] = value
                elif key.startswith("critic_obs_normalizer."):
                    new_key = key.replace("critic_obs_normalizer.", "obs_normalizer.")
                    critic_state_dict[new_key] = value

            loaded_dict["actor_state_dict"] = actor_state_dict
            loaded_dict["critic_state_dict"] = critic_state_dict

        # Migrate rsl-rl 4.x actor keys to 5.x distribution keys.
        actor_sd = loaded_dict.get("actor_state_dict", {})
        if "std" in actor_sd:
            actor_sd["distribution.std_param"] = actor_sd.pop("std")
        if "log_std" in actor_sd:
            actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")

        load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]

        infos = loaded_dict["infos"]
        if infos and "env_state" in infos:
            self.env.unwrapped.common_step_counter = infos["env_state"][
                "common_step_counter"
            ]
        return infos
