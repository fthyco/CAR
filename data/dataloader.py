"""
dataloader.py

Factory functions that build ready-to-use PyTorch DataLoaders over the
pre-encoded supervised chess dataset.

Usage
─────
    from data.dataloader import build_dataloader

    # Training only (no val split)
    train_loader = build_dataloader(
        encoded_dir  = "/abs/path/to/datasets/processed/encoded",
        batch_size   = 512,
        num_workers  = 4,
    )

    # Train + val split (recommended)
    train_loader, val_loader = build_dataloader(
        encoded_dir  = "/abs/path/to/datasets/processed/encoded",
        batch_size   = 512,
        num_workers  = 4,
        val_fraction = 0.05,   # last 5% of files reserved for validation
    )

    for state, policy, value in train_loader:
        # state  : (B, 18, 8, 8)   float32
        # policy : (B, 8064)        float32
        # value  : (B, 1)           float32
        ...
"""

from pathlib import Path
from torch.utils.data import DataLoader

from data.encoded_dataset import EncodedDataset


def _make_loader(
    dataset:         EncodedDataset,
    batch_size:      int,
    num_workers:     int,
    pin_memory:      bool,
    prefetch_factor: int,
) -> DataLoader:

    effective_pin_memory = pin_memory
    effective_persistent = num_workers > 0
    effective_prefetch   = (prefetch_factor if num_workers > 0 else None)

    return DataLoader(
        dataset,
        batch_size         = batch_size,
        num_workers        = num_workers,
        pin_memory         = effective_pin_memory,
        prefetch_factor    = effective_prefetch,
        persistent_workers = effective_persistent,
    )


def build_dataloader(
    encoded_dir:     str,
    batch_size:      int   = 128,   
    num_workers:     int   = 2,    
    shuffle:         bool  = True,
    pin_memory:      bool  = True,
    prefetch_factor: int = 2,
    val_fraction: float = 0.0,
    val_dir: str | Path = None,
    epoch: int = None,
) -> "DataLoader | tuple[DataLoader, DataLoader]":
    """
    Build DataLoader(s) over pre-encoded parquet files.
    """
    encoded_path = Path(encoded_dir)

    if epoch is not None and encoded_path.name == "sl_mcts":
        target_file = encoded_path / f"sampled_epoch_{epoch:03d}.parquet"

        if not target_file.exists():
            import logging
            log = logging.getLogger(__name__)
            log.info(f"Epoch {epoch}: {target_file.name} not found in {encoded_dir}. Dynamically generating...")

            try:
                from data.dynamic_sampler import generate_dynamic_seed

                training_dir = encoded_path.parent
                archive_dir = training_dir.parent / "archive"

                arch_files = sorted(list(archive_dir.glob("sample_part_*.parquet")))

                if not arch_files:
                    raise FileNotFoundError("No source parquet files found in archive folder!")

                idx = (epoch - 1) % len(arch_files)
                source_file = arch_files[idx]

                import os
                target_total = int(os.environ.get("SL_MCTS_SEED_SIZE", 50000))

                generate_dynamic_seed(
                    input_files=[str(source_file)],
                    output_path=str(target_file),
                    target_total=target_total,
                    seed=42 + epoch
                )
                log.info(f"Dynamic seed generation completed for epoch {epoch} from {source_file.name}.")
            except Exception as e:
                log.error(f"Failed dynamic seed generation: {e}")

        all_files = [target_file] if target_file.exists() else []
    else:
        if encoded_path.is_file():
            all_files = [encoded_path]
        else:
            all_files = sorted(encoded_path.glob("*.parquet"))
            if not all_files:
                all_files = sorted(encoded_path.rglob("*.parquet"))

    if not all_files and not (epoch is not None and encoded_path.name == "sl_mcts"):
        pass

    if not all_files:
        raise FileNotFoundError(f"No parquet files found in {encoded_dir}")

    train_files = all_files
    val_files = []

    if val_dir is not None:
        val_files = sorted(Path(val_dir).glob("*.parquet"))
        if not val_files:
            raise FileNotFoundError(f"No validation parquet files found in {val_dir}")
    elif val_fraction > 0.0:
        if len(all_files) == 1:
            train_files = all_files
            val_dir_fallback = Path(encoded_dir).parent / "validation"
            if val_dir_fallback.exists():
                val_files = sorted(val_dir_fallback.glob("*.parquet"))
            else:
                val_files = []
        else:
            n_val = max(1, round(len(all_files) * val_fraction))
            train_files = all_files[:-n_val]
            val_files   = all_files[-n_val:]

        if not train_files:
            raise ValueError(
                f"val_fraction={val_fraction} leaves 0 training files "
                f"({len(all_files)} total). Reduce val_fraction."
            )

    if val_files:

        train_ds = EncodedDataset(
            encoded_dir = encoded_dir,
            shuffle     = shuffle,
            batch_size  = 4096,   
            file_list   = train_files,
        )
        val_ds = EncodedDataset(
            encoded_dir = encoded_dir,
            shuffle     = False,  
            batch_size  = 4096,
            file_list   = val_files,
        )

        train_loader = _make_loader(train_ds, batch_size, num_workers, pin_memory, prefetch_factor)
        val_loader   = _make_loader(val_ds,   batch_size, num_workers, pin_memory, prefetch_factor)
        return train_loader, val_loader

    dataset = EncodedDataset(
        encoded_dir = encoded_dir,
        shuffle     = shuffle,
        batch_size  = 4096,
        file_list   = train_files,
    )
    return _make_loader(dataset, batch_size, num_workers, pin_memory, prefetch_factor)
