"""Isolated checks of the same-input two-output control and training augmentation."""
import json
import tempfile
import warnings
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from wisp import train_spin as trainer
from wisp.model import ModelConfig
from wisp.spin_model import SpinWISP, build_spin_model, collate_graphs, graph_sample
from wisp.train_spin import DistributedContext


class CheckInterrupted(Exception):
    pass


warnings.filterwarnings("ignore", message=".*torch.jit.script.*")   # deprecation notices caused by e3nn
warnings.filterwarnings("ignore", message=".*TorchScript.*")
torch.set_num_threads(1)
with tempfile.TemporaryDirectory(prefix="wisp-twohead-check-") as directory:
    root = Path(directory)
    records = []
    for index, split in enumerate(["train", "train", "val", "val"]):
        name = f"record-{index}"
        values = (np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2) + index) / 20
        np.save(root / f"{name}.npy", values)
        records.append(dict(id=name, source_index=index, group=name, split=split,
                            path=f"{name}.npy", shape=[2, 2, 2], numbers=[14],
                            positions=[[0., 0., 0.]], cell=(np.eye(3) * 6).tolist(),
                            source_collection="synthetic", moment_verification="synthetic"))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, data_root=".", records=records)))
    moments = root / "moments.npz"
    np.savez(moments, ids=np.array([r["id"] for r in records]), offsets=np.arange(5),
             moments=np.array([1., -2., 0., 1.], dtype=np.float32))
    config = ModelConfig(channels=2, lmax=1, num_interactions=1, correlation=2,
                         query_correlation=2, atom_cutoff=3., query_cutoff=3.,
                         num_radial=2, radial_hidden=4)
    store = trainer.RecordStore(manifest, moments)
    original_moments = store.moments.copy()
    flips = set()
    for epoch in range(1, 5):
        seeds = dict(zip(range(4), store.seeds(np.arange(4), 42, epoch).tolist()))
        original = trainer.QueryDataset(store, seeds, 8, config)
        augmented = trainer.QueryDataset(store, seeds, 8, config, spin_reversal_augmentation=True)
        for index in [0, 1]:
            a, b = original[index], augmented[index]
            np.testing.assert_array_equal(a["queries"], b["queries"])
            flipped = np.array_equal(b["moments"], -a["moments"])
            flips.add(flipped)
            np.testing.assert_array_equal(b["targets"], a["targets"][:, ::-1] if flipped else a["targets"])
            np.testing.assert_array_equal(b["moments"], -a["moments"] if flipped else a["moments"])
            np.testing.assert_array_equal(b["targets"], augmented[index]["targets"])
    assert flips == {False, True}
    np.testing.assert_array_equal(store.moments, original_moments)
    # Exercise the moment input inside the cutoff; the far-field branch initializes to zero.
    near_queries = np.array([[0.1 * i, 0.2, 0.3] for i in range(8)])
    batch = collate_graphs([
        graph_sample([14], [[0., 0., 0.]], np.eye(3) * 6, near_queries, [moment], config)
        for moment in [1., 0.]])
    torch.manual_seed(42)
    exact = SpinWISP(config, far_field=True)
    torch.manual_seed(42)
    control = SpinWISP(config, far_field=True, enforce_spin_exchange=False)
    for key, value in exact.state_dict().items():
        if not key.startswith("field.readout.2."):
            assert torch.equal(value, control.state_dict()[key]), key
    assert sum(p.numel() for p in control.parameters()) - sum(p.numel() for p in exact.parameters()) == config.radial_hidden + 1
    forward = control.channel_logits(batch, batch.moments)
    reverse = control.channel_logits(batch, -batch.moments)
    assert forward.shape == (16, 2) and torch.isfinite(forward).all()
    assert not torch.allclose(forward[:8], reverse[:8]), "signed moments must affect the control"
    assert not torch.allclose(forward[:, 0], reverse[:, 1]), "control must not enforce exchange"
    assert not torch.allclose(forward[8:, 0], forward[8:, 1]), "zero-moment channels must be unconstrained"
    forward.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in control.moment_input.parameters())
    torch.testing.assert_close(exact.channel_logits(batch, batch.moments),
                               exact.channel_logits(batch, -batch.moments).flip(-1))
    settings = trainer.TrainingConfig(
        data=str(manifest), moments=str(moments), output_dir=str(root / "resumed"),
        epochs=3, far_field=True, moment_conditioning=True, enforce_spin_exchange=False,
        spin_reversal_augmentation=True, structures_per_gpu=2, loader_workers=0,
        queries_per_structure=4, validation_queries_per_structure=4,
        validation_structures_per_gpu=2, device="cpu")
    context = DistributedContext(0, 1, torch.device("cpu"))
    args = Namespace(benchmark_records=0, evaluate=None, resume=None)
    validate = trainer._validate

    def unchanged_validation(*args, **kwargs):
        query_dataset = trainer.QueryDataset
        def checked_dataset(*a, **kw):
            assert not kw.get("spin_reversal_augmentation", False)
            return query_dataset(*a, **kw)
        trainer.QueryDataset = checked_dataset
        try:
            return validate(*args, **kwargs)
        finally:
            trainer.QueryDataset = query_dataset

    trainer._validate = unchanged_validation
    def interrupt_after_first(context, training, payload):
        if payload["event"] == "epoch" and payload["epoch"] == 1:
            raise CheckInterrupted
    trainer._progress = interrupt_after_first
    try:
        trainer._run(args, config, settings, context)
    except CheckInterrupted:
        pass
    args.resume = str(root / "resumed" / "last.pt")
    trainer._progress = lambda *args, **kwargs: None
    trainer._run(args, config, settings, context)
    args.resume = None
    trainer._run(args, config, replace(settings, output_dir=str(root / "direct")), context)
    resumed = torch.load(root / "resumed" / "last.pt", weights_only=True)
    direct = torch.load(root / "direct" / "last.pt", weights_only=True)
    assert resumed["history"] == direct["history"]
    assert resumed["scheduler_state_dict"] == direct["scheduler_state_dict"]
    loaded = build_spin_model(config, resumed["training_config"])
    loaded.load_state_dict(resumed["model_state_dict"], strict=True)
    assert loaded.moment_conditioning and not loaded.enforce_spin_exchange
    for key, value in resumed["model_state_dict"].items():
        assert torch.equal(value, direct["model_state_dict"][key]), key
        assert torch.isfinite(value).all(), key
    print("PASS: moment inputs retained; independent spin outputs; paired augmentation preserves queries; validation unchanged; exact resume", flush=True)
