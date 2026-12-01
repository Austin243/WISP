"""Train WISP and its three comparison models on native spin-resolved ELF arrays.

Each structure contributes ``queries_per_structure`` uniformly drawn grid points
per epoch, seeded by (seed, epoch, record ID); validation uses the epoch-0 draws
of the validation structures, so its points are the same for every model and run.

* Spin-up and spin-down come from one network evaluated with the reference site
  moments and with every moment reversed. The configuration flags select the
  variants without the far-field branch, with two output heads, or without the
  moment input.
* A separate moment network learns the site moments with a per-structure
  sign-invariant Huber loss; its gradients are clipped separately.
* Several structures per GPU form one disjoint graph, and DataLoader workers
  read targets and build neighbor lists while the GPU trains.

Each global update averages per-structure losses over the real structures in it;
every training structure contributes once per epoch.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import socket
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from .matpes_data import load_native_manifest
from .model import ModelConfig
from .spin_model import SpinWISP, build_spin_model, collate_graphs, graph_sample

SCHEMA = "wisp.spin.checkpoint.v1"
OBJECTIVE = ("moment_reversal_channels_equal_structure_spin_huber_0.05"
             "+sign_invariant_site_moment_huber_0.5")
MAGNETIC_SITE_MUB = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    data: str
    moments: str
    output_dir: str
    array_root: str | None = None  # optional local copy of the manifest data_root, read-only
    far_field: bool = False  # SpinWISP far-field input for grid points far from every atom
    moment_conditioning: bool = True  # false: geometry-only baseline with two outputs
    enforce_spin_exchange: bool = True
    spin_reversal_augmentation: bool = False  # training only; flip all moments and swap targets
    exclude_records: str | None = None  # JSON list of record IDs dropped from the training split
    epochs: int = 40
    structures_per_gpu: int = 16
    loader_workers: int = 12
    queries_per_structure: int = 512
    validation_queries_per_structure: int = 2048
    validation_structures_per_gpu: int = 8
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    gradient_clip: float = 5.0
    seed: int = 42
    device: str = "cuda"
    checkpoint_every_steps: int = 500

    def __post_init__(self):
        for key in ("epochs", "structures_per_gpu", "queries_per_structure",
                    "validation_queries_per_structure", "validation_structures_per_gpu",
                    "checkpoint_every_steps"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("far_field", "moment_conditioning", "enforce_spin_exchange", "spin_reversal_augmentation"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be true or false")
        if self.spin_reversal_augmentation and not self.moment_conditioning:
            raise ValueError("spin-reversal augmentation requires moment conditioning")
        if type(self.loader_workers) is not int or self.loader_workers < 0:
            raise ValueError("loader_workers must be a nonnegative integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for key in ("learning_rate", "gradient_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.device not in {"cuda", "cpu"}:
            raise ValueError("device must be cuda or cpu")


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    device: torch.device

    @property
    def distributed(self):
        return self.world_size > 1


def _context(training: TrainingConfig) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if training.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return DistributedContext(rank, world_size, device)


def _query_seed(seed: int, epoch: int, record_id: str) -> int:
    encoded = json.dumps(["wisp.uniform.queries.v1", seed, epoch, record_id]).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") % (2**63)


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rank_zero(context: DistributedContext, action) -> None:
    """Propagate a rank-zero publication error instead of stranding peers."""
    error = None
    if context.rank == 0:
        try:
            action()
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
    if context.distributed:
        status = [error]
        dist.broadcast_object_list(status, src=0)
        error = status[0]
    if error:
        raise RuntimeError(error)


def _rng_state(context: DistributedContext) -> dict:
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(context.device) if context.device.type == "cuda" else None}


def _restore_rng(state: dict, context: DistributedContext) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if context.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), context.device)


def _gather(value, context: DistributedContext):
    if not context.distributed:
        return [value]
    result = [None for _ in range(context.world_size)]
    dist.all_gather_object(result, value)
    return result


def _hardware(context: DistributedContext) -> dict:
    result = {"rank": context.rank, "hostname": socket.gethostname(),
              "device": str(context.device), "torch_version": str(torch.__version__),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": None}
    if context.device.type == "cuda":
        properties = torch.cuda.get_device_properties(context.device)
        uuid = getattr(properties, "uuid", None)
        result["gpu"] = {"index": context.device.index, "name": properties.name,
                         "uuid": str(uuid) if uuid is not None else None,
                         "total_memory_bytes": properties.total_memory}
    return result


def _progress(context: DistributedContext, training: TrainingConfig, event: dict) -> None:
    def publish():
        line = json.dumps({"unix_time": time.time(), **event})
        with (Path(training.output_dir) / "progress.jsonl").open("a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)
    _rank_zero(context, publish)


def _maximum_times(values: list[float], context: DistributedContext) -> list[float]:
    times = torch.tensor(values, dtype=torch.float64, device=context.device)
    if context.distributed:
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.tolist()


class RecordStore:
    """Compact NumPy copies of manifest geometry and moments.

    DataLoader workers fork from the trainer; flat arrays avoid copying the
    Python record objects into every worker as their reference counts change.
    """

    def __init__(self, manifest: Path, moments: Path, array_root: Path | None = None):
        metadata, records = load_native_manifest(manifest)
        with np.load(moments, allow_pickle=False) as archive:
            moment_ids, offsets, values = archive["ids"], archive["offsets"], archive["moments"]
        position = {str(record_id): index for index, record_id in enumerate(moment_ids.tolist())}
        if len(position) != len(records) or any(record.id not in position for record in records):
            raise ValueError("site-moment file must cover exactly the manifest records")
        self.metadata = metadata
        self.ids = [record.id for record in records]
        self.splits = np.asarray([record.split for record in records])
        self.collections = sorted({record.source_collection for record in records})
        code = {name: index for index, name in enumerate(self.collections)}
        self.collection = np.asarray([code[record.source_collection] for record in records])
        paths = [record.path if array_root is None else array_root / record.path.relative_to(record.data_root)
                 for record in records]
        missing = sum(not path.is_file() for path in paths) if array_root is not None else 0
        if missing:
            raise FileNotFoundError(f"{missing} arrays are missing below array_root {array_root}")
        self.paths = np.asarray([str(path).encode() for path in paths])
        self.shapes = np.asarray([record.shape for record in records], dtype=np.int64)
        self.cells = np.asarray([record.cell for record in records], dtype=np.float64)
        self.atom_offsets = np.zeros(len(records) + 1, dtype=np.int64)
        self.atom_offsets[1:] = np.cumsum([record.natoms for record in records])
        self.numbers = np.concatenate([np.asarray(record.numbers, dtype=np.int64) for record in records])
        self.positions = np.concatenate([np.asarray(record.positions, dtype=np.float64) for record in records])
        self.moments = np.empty(self.atom_offsets[-1], dtype=np.float32)
        for index, record in enumerate(records):
            source = position[record.id]
            start, stop = offsets[source], offsets[source + 1]
            if stop - start != record.natoms:
                raise ValueError(f"site-moment count differs from atom count: {record.id}")
            self.moments[self.atom_offsets[index]:self.atom_offsets[index + 1]] = values[start:stop]
        if not np.isfinite(self.moments).all():
            raise ValueError("site moments must be finite")
        self.magnetic = np.zeros(len(records), dtype=bool)
        np.logical_or.at(self.magnetic, np.repeat(np.arange(len(records)), np.diff(self.atom_offsets)),
                         np.abs(self.moments) > MAGNETIC_SITE_MUB)

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.splits == split)

    def seeds(self, indices: np.ndarray, seed: int, epoch: int) -> np.ndarray:
        return np.asarray([_query_seed(seed, epoch, self.ids[i]) for i in indices], dtype=np.uint64)


class QueryDataset(Dataset):
    """Uniform native-grid queries, targets and neighbor lists for one record."""

    def __init__(self, store: RecordStore, seeds: dict[int, int], count: int, config: ModelConfig,
                 spin_reversal_augmentation: bool = False):
        self.store, self.seeds, self.count, self.config = store, seeds, count, config
        self.spin_reversal_augmentation = spin_reversal_augmentation

    def __len__(self) -> int:
        return len(self.store.ids)

    def __getitem__(self, index: int) -> dict:
        store = self.store
        shape = tuple(int(n) for n in store.shapes[index])
        array = np.load(store.paths[index].decode(), mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (*shape, 2) or not array.flags.c_contiguous:
            raise ValueError(f"expected C-order float32 {(*shape, 2)}: {store.ids[index]}")
        flat = np.random.default_rng(int(self.seeds[index])).integers(math.prod(shape), size=self.count)
        order = np.argsort(flat, kind="stable")  # sequential reads; same values as unsorted
        targets = np.empty((self.count, 2), dtype=np.float32)
        targets[order] = array.reshape(-1, 2)[flat[order]]
        del array
        if not np.isfinite(targets).all():
            raise ValueError(f"nonfinite sampled values: {store.ids[index]}")
        cell = store.cells[index]
        queries = (np.stack(np.unravel_index(flat, shape), axis=1) / np.asarray(shape)) @ cell
        atoms = slice(store.atom_offsets[index], store.atom_offsets[index + 1])
        moments = store.moments[atoms]
        # A separate deterministic draw preserves the original native-grid query sequence.
        if (self.spin_reversal_augmentation
                and _query_seed(int(self.seeds[index]), 0, "__spin_reversal__") % 2):
            moments = -moments
            targets = targets[:, ::-1].copy()
        sample = graph_sample(store.numbers[atoms], store.positions[atoms], cell, queries,
                              moments, self.config)
        sample.update(targets=targets, index=index)
        return sample


def _collate(samples: list[dict]):
    return (collate_graphs(samples), torch.from_numpy(np.concatenate([s["targets"] for s in samples])),
            torch.as_tensor([s["index"] for s in samples], dtype=torch.long))


def _worker_init(_):
    torch.set_num_threads(1)


def _loader(dataset: QueryDataset, batches: list[list[int]], workers: int) -> DataLoader:
    return DataLoader(dataset, batch_sampler=batches, collate_fn=_collate, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init,
                      prefetch_factor=4 if workers else None)


def _per_structure(values: Tensor, index: Tensor, count: int) -> Tensor:
    totals = values.new_zeros(count).index_add(0, index, values)
    counts = values.new_zeros(count).index_add(0, index, torch.ones_like(values))
    return totals / counts


def _losses(model_output, batch, targets) -> tuple[Tensor, Tensor]:
    """Per-structure ELF Huber (both channels) and sign-invariant moment Huber."""
    channels, predicted = model_output
    elf = F.huber_loss(channels, targets, delta=0.05, reduction="none").mean(-1)
    elf = _per_structure(elf, batch.query_batch, batch.num_structures)
    same = _per_structure(F.huber_loss(predicted, batch.moments, delta=0.5, reduction="none"),
                          batch.atom_batch, batch.num_structures)
    flipped = _per_structure(F.huber_loss(predicted, -batch.moments, delta=0.5, reduction="none"),
                             batch.atom_batch, batch.num_structures)
    return elf, torch.minimum(same, flipped)


METRICS = ("up_abs", "down_abs", "up_sq", "down_sq", "average_abs", "average_sq",
           "predicted_average_abs", "predicted_average_sq", "difference_abs",
           "magnetic_structures", "moment_abs", "far_abs", "far_points", "structures")
FAR_POINT_ANGSTROM = 5.0


@torch.no_grad()
def _validate(model: SpinWISP, store: RecordStore, indices: np.ndarray, training: TrainingConfig,
              context, model_config: ModelConfig) -> dict | None:
    if not len(indices):
        return None
    model.eval()
    mine = indices[context.rank::context.world_size].tolist()
    seeds = dict(zip(mine, store.seeds(np.asarray(mine, dtype=np.int64), training.seed, 0).tolist()))
    dataset = QueryDataset(store, seeds, training.validation_queries_per_structure, model_config)
    step = training.validation_structures_per_gpu
    loader = _loader(dataset, [mine[i:i + step] for i in range(0, len(mine), step)],
                     training.loader_workers)
    totals = torch.zeros((len(store.collections) + 1, len(METRICS)), dtype=torch.float64,
                         device=context.device)
    for batch, targets, records in loader:
        batch, targets = batch.to(context.device, non_blocking=True), targets.to(context.device)
        channels, predicted = model(batch)
        default = torch.sigmoid(model.channel_logits(batch, model.orient(predicted, batch))).mean(-1)
        count, q = batch.num_structures, batch.query_batch
        error = (channels - targets).double()
        average = (channels.mean(-1) - targets.mean(-1)).double()
        predicted_average = (default - targets.mean(-1)).double()
        difference = ((channels[:, 0] - channels[:, 1]) - (targets[:, 0] - targets[:, 1])).double()
        far = (batch.far_distance[:, 0] > FAR_POINT_ANGSTROM).double()
        magnetic = torch.as_tensor(store.magnetic[records.numpy()], device=context.device)
        moment_error = torch.minimum(
            _per_structure((predicted - batch.moments).abs().double(), batch.atom_batch, count),
            _per_structure((predicted + batch.moments).abs().double(), batch.atom_batch, count))
        rows = torch.stack([
            _per_structure(error[:, 0].abs(), q, count), _per_structure(error[:, 1].abs(), q, count),
            _per_structure(error[:, 0].square(), q, count), _per_structure(error[:, 1].square(), q, count),
            _per_structure(average.abs(), q, count), _per_structure(average.square(), q, count),
            _per_structure(predicted_average.abs(), q, count),
            _per_structure(predicted_average.square(), q, count),
            _per_structure(difference.abs(), q, count) * magnetic, magnetic.double(),
            moment_error,
            # Pooled over points beyond 5 A of every atom, where the decoder has no neighbors.
            far.new_zeros(count).index_add(0, q, error.abs().mean(-1) * far),
            far.new_zeros(count).index_add(0, q, far),
            torch.ones(count, dtype=torch.float64, device=context.device),
        ], dim=1)
        totals[0] += rows.sum(0)
        codes = torch.as_tensor(store.collection[records.numpy()] + 1, device=context.device)
        totals.index_add_(0, codes, rows)
    if context.distributed:
        dist.all_reduce(totals)

    def block(row: Tensor) -> dict:
        value = dict(zip(METRICS, row.tolist()))
        n, magnetic = value["structures"], value["magnetic_structures"]
        return {
            "up": {"mae": value["up_abs"] / n, "rmse": math.sqrt(value["up_sq"] / n)},
            "down": {"mae": value["down_abs"] / n, "rmse": math.sqrt(value["down_sq"] / n)},
            "paired": {"mae": (value["up_abs"] + value["down_abs"]) / (2 * n),
                       "rmse": math.sqrt((value["up_sq"] + value["down_sq"]) / (2 * n))},
            "average_reference_moments": {"mae": value["average_abs"] / n,
                                          "rmse": math.sqrt(value["average_sq"] / n)},
            "average_predicted_moments": {"mae": value["predicted_average_abs"] / n,
                                          "rmse": math.sqrt(value["predicted_average_sq"] / n)},
            "difference_mae_magnetic": value["difference_abs"] / magnetic if magnetic else None,
            "moment_mae_muB_sign_invariant": value["moment_abs"] / n,
            "far_points_paired_mae": value["far_abs"] / value["far_points"] if value["far_points"] else None,
            "far_points": int(value["far_points"]),
            "structures": int(n), "magnetic_structures": int(magnetic),
        }

    result = block(totals[0])
    result["collections"] = {name: block(totals[index + 1]) for index, name in enumerate(store.collections)
                             if totals[index + 1, -1] > 0}
    return result


def _exclude(store: RecordStore, indices: np.ndarray, path: str | None) -> tuple[np.ndarray, list[str]]:
    """Drop the record IDs listed in a JSON file from a split (used for training only)."""
    if not path:
        return indices, []
    excluded = json.loads(Path(path).read_text())
    unknown = set(excluded) - set(store.ids)
    if unknown:
        raise ValueError(f"{len(unknown)} excluded record IDs are not in the manifest")
    dropped = set(excluded)
    return np.asarray([i for i in indices if store.ids[i] not in dropped], dtype=indices.dtype), excluded


def _load_config(path: Path) -> tuple[ModelConfig, TrainingConfig]:
    document = tomllib.loads(path.read_text())
    if set(document) != {"model", "training"}:
        raise ValueError("configuration must contain only model and training tables")
    values = dict(document["training"])
    for key in ("data", "moments", "output_dir", "array_root", "exclude_records"):
        if key not in values:
            continue
        candidate = Path(values[key]).expanduser()
        values[key] = str((path.parent / candidate).resolve() if not candidate.is_absolute()
                          else candidate.resolve())
    return ModelConfig(**document["model"]), TrainingConfig(**values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _epoch_batches(train: np.ndarray, seed: int, epoch: int, per_step: int, rank: int, world: int):
    """Rank-local record batches, real-structure counts and global counts per step."""
    generator = torch.Generator().manual_seed(_query_seed(seed, epoch, "__epoch_order__"))
    order = train[torch.randperm(len(train), generator=generator).numpy()]
    batches, real, total = [], [], []
    for start in range(0, len(order), per_step):
        chunk = order[start:start + per_step]
        mine = chunk[rank::world].tolist()
        batches.append(mine or [int(chunk[0])])  # an idle rank keeps DDP in step with zero weight
        real.append(len(mine))
        total.append(len(chunk))
    return batches, real, total


def _run(args, model_config: ModelConfig, training: TrainingConfig, context) -> None:
    objective = ("moment_conditioned_two_output_equal_structure_spin_huber_0.05"
                 "+sign_invariant_site_moment_huber_0.5"
                 if training.moment_conditioning and not training.enforce_spin_exchange else OBJECTIVE)
    manifest, moments_path = Path(training.data), Path(training.moments)
    manifest_sha, moments_sha = _sha256(manifest), _sha256(moments_path)
    store = RecordStore(manifest, moments_path,
                        Path(training.array_root) if training.array_root else None)
    gc.collect()
    torch.manual_seed(training.seed)
    model = build_spin_model(model_config, asdict(training)).to(context.device, dtype=torch.float32)
    field_parameters = [p for name, p in model.named_parameters() if not name.startswith("moment_model.")]
    moment_parameters = list(model.moment_model.parameters())
    train = store.indices("train")
    validation = store.indices("val")
    train, excluded = _exclude(store, train, training.exclude_records)
    if args.benchmark_records:
        train = train[np.linspace(0, len(train) - 1, args.benchmark_records).astype(np.int64)]
        validation = validation[np.linspace(0, len(validation) - 1,
                                            min(args.benchmark_records, len(validation))).astype(np.int64)]
    if args.evaluate:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        trained_on = checkpoint.get("manifest_sha256")
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("model_config") != model_config.as_dict()
                or trained_on != manifest_sha
                or checkpoint.get("moments_sha256") != moments_sha):
            raise ValueError("evaluation checkpoint schema/config/manifest/moments mismatch")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        metrics = _validate(model, store, store.indices(args.evaluate), training, context, model_config)
        report = {"schema": "wisp.spin.evaluation.v1", "split": args.evaluate,
                  "checkpoint": str(Path(args.checkpoint).resolve()),
                  "checkpoint_sha256": _sha256(Path(args.checkpoint)),
                  "manifest_sha256": manifest_sha, "checkpoint_manifest_sha256": trained_on,
                  "moments_sha256": moments_sha, "metrics": metrics,
                  "queries_per_structure": training.validation_queries_per_structure,
                  "query_seed": training.seed, "channels": ["up", "down"]}

        def publish_evaluation():
            output = Path(args.output)
            if output.exists():
                raise FileExistsError(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            _atomic_text(output, json.dumps(report, indent=2) + "\n")
        _rank_zero(context, publish_evaluation)
        return

    per_step = training.structures_per_gpu * context.world_size
    steps_per_epoch = math.ceil(len(train) / per_step)
    hardware = _gather(_hardware(context), context)
    output = Path(training.output_dir)

    def prepare_output():
        output.mkdir(parents=True, exist_ok=True)
        if not args.resume and any((output / name).exists() for name in
                                   ("last.pt", "best.pt", "history.jsonl", "run.json")):
            raise FileExistsError("training output already contains a run; use --resume or a fresh directory")
        if not args.resume:
            _atomic_text(output / "run.json", json.dumps({
                "model": model_config.as_dict(), "training": asdict(training),
                "manifest_sha256": manifest_sha, "moments_sha256": moments_sha,
                "data_metadata": store.metadata, "world_size": context.world_size,
                "training_records": len(train), "validation_records": len(validation),
                "excluded_records": {"listed": len(excluded),
                                     "removed_from_training": len(store.indices("train")) - len(train)},
                "benchmark_records": args.benchmark_records,
                "parameters": {"field": sum(p.numel() for p in field_parameters),
                               "moment": sum(p.numel() for p in moment_parameters)},
                "objective": objective, "dtype": "float32", "hardware": hardware,
            }, indent=2) + "\n")
    _rank_zero(context, prepare_output)
    wrapped = (DistributedDataParallel(model, device_ids=[context.device.index]
               if context.device.type == "cuda" else None) if context.distributed else model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate,
                                  weight_decay=training.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training.epochs, eta_min=0.)
    cursor = {"epoch": 1, "next_step": 0, "optimizer_steps": 0, "structure_visits": 0}
    best_metric, history, validation_metrics = math.inf, [], None
    statistics = {"elf_loss_sum": 0., "moment_loss_sum": 0., "structures": 0}
    # array_root only selects where identical array bytes are read, so it may change on resume.
    settings = {key: value for key, value in asdict(training).items() if key != "array_root"}
    identity = {"schema": SCHEMA, "model_config": model_config.as_dict(), "training_config": settings,
                "manifest_sha256": manifest_sha, "moments_sha256": moments_sha,
                "world_size": context.world_size, "benchmark_records": args.benchmark_records}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved = dict(checkpoint.get("training_config", {}))
        # Settings added after a checkpoint was written take their defaults.
        checkpoint["training_config"] = {
            key: value for key, value in asdict(TrainingConfig(**saved)).items() if key != "array_root"}
        for key, value in identity.items():
            if checkpoint.get(key) != value:
                raise ValueError(f"resume mismatch: {key}")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        _restore_rng(checkpoint["rng_states"][context.rank], context)
        cursor, best_metric = dict(checkpoint["cursor"]), checkpoint["best_metric"]
        history, validation_metrics = checkpoint["history"], checkpoint["validation_metrics"]
        statistics = dict(checkpoint["epoch_statistics_per_rank"][context.rank])
    if not (1 <= cursor["epoch"] <= training.epochs + 1 and 0 <= cursor["next_step"] < steps_per_epoch):
        raise ValueError("invalid resume epoch or step cursor")

    def save(improved=False):
        states = _gather({"rng": _rng_state(context), "statistics": statistics}, context)

        def publish():
            payload = {**identity, "dtype": "float32", "channels": ["up", "down"], "objective": objective,
                       "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                       "scheduler_state_dict": scheduler.state_dict(), "cursor": dict(cursor),
                       "best_metric": best_metric, "history": history,
                       "validation_metrics": validation_metrics,
                       "rng_states": [state["rng"] for state in states],
                       "epoch_statistics_per_rank": [state["statistics"] for state in states]}
            if improved:
                _atomic_checkpoint(output / "best.pt", payload)
            _atomic_checkpoint(output / "last.pt", payload)
            _atomic_text(output / "history.jsonl", "".join(json.dumps(row) + "\n" for row in history))
        _rank_zero(context, publish)

    _progress(context, training, {"event": "start", "cursor": dict(cursor),
                                 "resume": str(args.resume) if args.resume else None,
                                 "steps_per_epoch": steps_per_epoch, "hardware": hardware})
    started = time.perf_counter()
    while cursor["epoch"] <= training.epochs:
        epoch, first_step = cursor["epoch"], cursor["next_step"]
        epoch_started = time.perf_counter()
        batches, real, total = _epoch_batches(train, training.seed, epoch, per_step,
                                              context.rank, context.world_size)
        mine = sorted({index for batch in batches[first_step:] for index in batch})
        seeds = dict(zip(mine, store.seeds(np.asarray(mine, dtype=np.int64), training.seed, epoch).tolist()))
        dataset = QueryDataset(store, seeds, training.queries_per_structure, model_config,
                               spin_reversal_augmentation=training.spin_reversal_augmentation)
        wrapped.train()
        model.train()
        for step, (batch, targets, _) in enumerate(_loader(dataset, batches[first_step:],
                                                            training.loader_workers), start=first_step):
            batch = batch.to(context.device, non_blocking=True)
            targets = targets.to(context.device, non_blocking=True)
            elf, moment = _losses(wrapped(batch), batch, targets)
            # DDP averages ranks, so this rank's share of the global per-structure mean:
            weight = context.world_size / total[step] if real[step] else 0.
            optimizer.zero_grad(set_to_none=True)
            ((elf + moment).sum() * weight).backward()
            torch.nn.utils.clip_grad_norm_(field_parameters, training.gradient_clip)
            torch.nn.utils.clip_grad_norm_(moment_parameters, training.gradient_clip)
            optimizer.step()
            if real[step]:
                statistics["elf_loss_sum"] += float(elf.detach().sum())
                statistics["moment_loss_sum"] += float(moment.detach().sum())
                statistics["structures"] += real[step]
            cursor["optimizer_steps"] += 1
            cursor["structure_visits"] += total[step]
            cursor["next_step"] = step + 1
            if step + 1 < steps_per_epoch and cursor["optimizer_steps"] % training.checkpoint_every_steps == 0:
                save()
                elapsed, segment = _maximum_times([time.perf_counter() - started,
                                                   time.perf_counter() - epoch_started], context)
                _progress(context, training, {"event": "checkpoint", "cursor": dict(cursor),
                                             "elapsed_seconds_this_invocation": elapsed,
                                             "epoch_training_seconds_this_segment": segment,
                                             "segment_started_at_step": first_step})
        sums = torch.tensor([statistics["elf_loss_sum"], statistics["moment_loss_sum"],
                             statistics["structures"]], device=context.device, dtype=torch.float64)
        if context.distributed:
            dist.all_reduce(sums)
        if int(sums[2].item()) != len(train):
            raise RuntimeError("training structure visit count differs from the epoch population")
        validation_started = time.perf_counter()
        validation_metrics = _validate(model, store, validation, training, context, model_config)
        validation_seconds = time.perf_counter() - validation_started
        selection = validation_metrics["average_predicted_moments"]["mae"]
        if not math.isfinite(selection):  # recorded in history; never selects best.pt
            selection = math.inf
        improved = selection < best_metric
        best_metric = min(best_metric, selection)
        scheduler.step()
        history.append({"epoch": epoch, "optimizer_steps": cursor["optimizer_steps"],
                        "structure_visits": cursor["structure_visits"],
                        "train_elf_huber": (sums[0] / sums[2]).item(),
                        "train_moment_huber": (sums[1] / sums[2]).item(),
                        "validation": validation_metrics, "next_learning_rate": scheduler.get_last_lr()[0]})
        cursor.update(epoch=epoch + 1, next_step=0)
        statistics = {"elf_loss_sum": 0., "moment_loss_sum": 0., "structures": 0}
        save(improved=improved)
        training_seconds, validation_seconds = _maximum_times(
            [validation_started - epoch_started, validation_seconds], context)
        _progress(context, training, {"event": "epoch", **history[-1],
                                     "selection_metric": "average_predicted_moments.mae",
                                     "segment_started_at_step": first_step,
                                     "training_seconds": training_seconds,
                                     "validation_seconds": validation_seconds})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--benchmark-records", type=int, default=0,
                        help="train/validate on an evenly spaced subset (timing and isolated checks)")
    parser.add_argument("--evaluate", choices=("val", "test"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.benchmark_records < 0:
        parser.error("--benchmark-records must be nonnegative")
    if args.evaluate and (args.resume or not args.checkpoint or not args.output):
        parser.error("evaluation requires --checkpoint and --output, without --resume")
    model_config, training = _load_config(args.config.resolve())
    context = _context(training)
    try:
        _run(args, model_config, training, context)
    finally:
        if context.distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
