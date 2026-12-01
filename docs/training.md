# Training

`wisp.train_spin` reads three things, named in the `[training]` table of a configuration file such
as `configs/wisp.toml`. Paths in a configuration are relative to that file.

## Data

**Arrays.** One NumPy file per structure: C-order float32 of shape `[nx, ny, nz, 2]` with the
spin-up and spin-down ELF of a spin-polarized calculation on its own grid. Grid point (i, j, k)
lies at the fractional coordinates (i/nx, j/ny, k/nz).
`wisp.matpes_data.convert_native_pair(poscar_text, elfcar_path, output_path)` writes such an array
from a POSCAR and its ELFCAR (plain, gzip or zstd) and checks that the two files describe the same
geometry.

**Manifest** (`data`). A JSON file that lists the structures:

```json
{
  "schema_version": 1,
  "data_root": ".",
  "records": [
    {
      "id": "structure-1",
      "source_index": 0,
      "group": "parent-1",
      "split": "train",
      "path": "arrays/000000.npy",
      "shape": [28, 28, 28],
      "numbers": [25, 46],
      "positions": [[0.0, 0.0, 0.0], [1.555, 1.555, 1.555]],
      "cell": [[3.11, 0.0, 0.0], [0.0, 3.11, 0.0], [0.0, 0.0, 3.11]],
      "source_collection": "my-data",
      "moment_verification": "from OUTCAR"
    }
  ]
}
```

`path` is relative to `data_root`, which is relative to the manifest. Positions are Cartesian in Å
and the cell vectors are rows. `split` is `train`, `val` or `test`. `group` names the parent
material: structures that derive from one another share a group, and a group may not appear in
more than one split. `source_collection` and `moment_verification` are free labels.

**Site moments** (`moments`). An NPZ file with `ids` (the record IDs), `offsets` (one more entry
than records) and `moments` (float32). The moments of record `i` are
`moments[offsets[i]:offsets[i + 1]]`, in μB and in the order of its atoms.

## Running

```bash
python -m wisp.train_spin --config configs/wisp.toml
```

This trains on one device. For several GPUs, with `structures_per_gpu` structures on each per
update:

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
    -m wisp.train_spin --config configs/wisp.toml
```

`--resume runs/wisp/last.pt` continues an interrupted run. The output directory receives
`last.pt`, `best.pt` (lowest validation error), the training history and the settings of the run.
Either checkpoint can be used for prediction:

```bash
wisp predict POSCAR --checkpoint runs/wisp/last.pt
```

`python scripts/check_training.py` runs the trainer on a few synthetic records on the CPU, as a
quick check that an installation can train.
