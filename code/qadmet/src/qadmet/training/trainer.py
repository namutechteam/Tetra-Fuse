"""``TrainerSpec`` → lightning ``Trainer`` builder.

Trainer arguments of the old ``train_mtl_mpnn`` (scripts-old/pipeline_mtl.py:1409-1413)
are carried over as-is::

    pl.Trainer(
        max_epochs=epochs, accelerator=accelerator, devices=1,
        callbacks=callbacks, enable_progress_bar=True,
        logger=False, enable_model_summary=False,
    )

Why dedicated builder:
    Collects the Trainer arguments (precision, deterministic, gradient_clip, etc.) in one place
    so that spec changes apply consistently. The old code scattered the arguments inside the function,
    so hard-coded values leaked into experiment comparisons.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qadmet.core.specs import TrainerSpec
from qadmet.training.callbacks import build_callbacks


def build_trainer(
    spec: TrainerSpec,
    *,
    ckpt_dir: Path | str,
    log_dir: Path | str | None = None,
    monitor: str = "val_loss",
    mode: str = "min",
    accelerator: str | None = None,
    devices: int = 1,
    strategy: str | None = None,
    num_nodes: int = 1,
    find_unused_parameters: bool = False,
    ddp_static_graph: bool = True,
    deterministic: bool = False,
    save_last: bool = False,
) -> Any:
    """``TrainerSpec`` → lightning ``Trainer`` instance.

    Args:
        spec: TrainerSpec (max_epochs / patience / precision / early_stopping, etc.).
        ckpt_dir: ModelCheckpoint save directory (pass a different one per seed).
        log_dir: CSVLogger output directory. If None, the logger is disabled.
        monitor / mode: Monitor shared by the callbacks and checkpoint.
        accelerator: ``"gpu"`` / ``"cpu"`` / None (None auto-detects CUDA).
        devices: Number of devices to use.
        strategy: ``"ddp"`` / None. None lets Lightning choose automatically (single → SingleDevice).
            With ``"ddp"``, builds a DDPStrategy instance (reflecting find_unused_parameters).
        num_nodes: Number of nodes (usually 1).
        find_unused_parameters: DDPStrategy option. Defaults to False (performance first).
            Set True only when the forward path touches different parameters for each batch.
        ddp_static_graph: ``static_graph`` option of DDPStrategy. Defaults to True
            (to avoid NCCL hangs when used together with find_unused_parameters=True: the first
            iteration's used-param set is cached to keep ranks consistent).
            Per PyTorch guidance, using ``find_unused_parameters=True`` alone
            can let the gradient-ready order differ across ranks, causing an NCCL allreduce spin-wait deadlock.
            This model (GroupedHead) calls all trunk and head modules in forward,
            so the static_graph assumption holds.
        deterministic: If True, enforces reproducibility via ``Trainer(deterministic=True)``.

    Returns:
        lightning.pytorch.Trainer instance.

    Note:
        Trainer argument precedence: defaults < ``spec.kwargs`` < explicit arguments to this function.
        Values such as ``devices/strategy/num_nodes`` that come in from the CLI override the recipe's
        ``trainer.kwargs`` values.
    """
    import lightning as L

    if accelerator is None:
        try:
            import torch

            accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            accelerator = "cpu"

    callbacks = build_callbacks(
        ckpt_dir=ckpt_dir,
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        early_stopping=spec.early_stopping,
        patience=spec.patience,
        extra=spec.extra_callbacks,
        save_last=save_last,
    )

    pl_logger: Any = False
    if log_dir is not None:
        from lightning.pytorch.loggers import CSVLogger

        log_path = Path(log_dir)
        pl_logger = CSVLogger(save_dir=str(log_path.parent), name=log_path.name)

    # Depending on the strategy value, build a DDPStrategy instance or pass the string through.
    resolved_strategy: Any = "auto"
    if strategy is not None:
        if strategy == "ddp":
            from lightning.pytorch.strategies import DDPStrategy

            resolved_strategy = DDPStrategy(
                find_unused_parameters=find_unused_parameters,
                static_graph=ddp_static_graph,
            )
        else:
            # ddp_spawn / fsdp / deepspeed etc.: pass the string through; Lightning interprets it.
            resolved_strategy = strategy

    trainer_kwargs: dict[str, Any] = {
        "max_epochs": spec.max_epochs,
        "accelerator": accelerator,
        "devices": devices,
        "callbacks": callbacks,
        "logger": pl_logger,
        "precision": spec.precision,
        "enable_progress_bar": True,
        "enable_model_summary": False,
        "deterministic": deterministic,
    }
    # Precedence: defaults < spec.kwargs < explicit arguments (CLI).
    trainer_kwargs.update(dict(spec.kwargs))
    trainer_kwargs["devices"] = devices
    trainer_kwargs["num_nodes"] = num_nodes
    trainer_kwargs["strategy"] = resolved_strategy
    return L.Trainer(**trainer_kwargs)
