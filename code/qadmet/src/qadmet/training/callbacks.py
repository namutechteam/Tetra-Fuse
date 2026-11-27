"""Standard Lightning callback builder.

Callback combination of the old ``train_mtl_mpnn`` (scripts-old/pipeline_mtl.py:1386-1388)
``ModelCheckpoint(monitor=val_loss, mode=min, save_top_k=1)`` +
``EarlyStopping(monitor=val_loss, mode=min, patience=...)`` follows it as-is.

Lazy import:
    lightning callbacks are imported only at call time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_callbacks(
    *,
    ckpt_dir: Path | str,
    monitor: str = "val_loss",
    mode: str = "min",
    save_top_k: int = 1,
    early_stopping: bool = True,
    patience: int = 20,
    extra: tuple[str, ...] = (),
    save_last: bool = False,
) -> list[Any]:
    """Build the standard callback combination.

    Args:
        ckpt_dir: ModelCheckpoint save directory. Parent directories are created automatically.
        monitor: Name of the monitored metric (the key the LitModule logs via ``self.log``).
        mode: ``"min"`` or ``"max"``.
        save_top_k: Number of top-k checkpoints kept by ModelCheckpoint.
        early_stopping: If True, adds EarlyStopping.
        patience: EarlyStopping patience.
        extra: Names of registered extra callbacks (not supported yet; room for a registry later).

    Returns:
        List that can be passed directly as the Trainer ``callbacks`` argument.
    """
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    callbacks: list[Any] = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            monitor=monitor,
            mode=mode,
            save_top_k=save_top_k,
            filename="best",
            save_last=save_last,
            # Decide whether to save only right after validation epoch end (manual_optimization + DDP
            # combination: saving right after train_epoch_end captured a stale metric and
            # stored a best.ckpt one epoch later than the true best weights; this is blocked).
            save_on_train_epoch_end=False,
        )
    ]
    if early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor=monitor, mode=mode, patience=patience, check_finite=True,
            )
        )

    if extra:
        # TODO(research direction): extra callback registry — alpha diagnostics, gradient norm logging, etc.
        raise NotImplementedError(
            f"extra_callbacks={extra} is not supported yet (Step 3.6). "
            "Enable when the callback registry is introduced."
        )

    return callbacks


def extract_best_val_loss(trainer: Any, monitor: str = "val_loss") -> float:
    """Get the true best metric from the Trainer's EarlyStopping / ModelCheckpoint.

    ``trainer.callback_metrics[monitor]`` holds the *last* validation value at the end of training,
    which is not the best. EarlyStopping.best_score holds the monotonic best value of the monitor
    and is used first. Otherwise, ModelCheckpoint.best_model_score is used,
    with the last callback_metrics value as the final fallback.
    """
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    for cb in getattr(trainer, "callbacks", []) or []:
        if (
            isinstance(cb, EarlyStopping)
            and cb.monitor == monitor
            and cb.best_score is not None
        ):
            return float(cb.best_score)
    for cb in getattr(trainer, "callbacks", []) or []:
        if (
            isinstance(cb, ModelCheckpoint)
            and cb.monitor == monitor
            and cb.best_model_score is not None
        ):
            return float(cb.best_model_score)
    return float(trainer.callback_metrics.get(monitor, float("nan")))
