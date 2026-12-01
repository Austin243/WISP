# WISP

<img alt="Four VESTA views of the MnPd cell with Mn at the corners and Pd at the center: spin-up ELF from DFT and from WISP, then spin-down ELF from DFT and from WISP, with an isosurface at 0.30 and the ELF on the cut faces. An extended region around Pd appears only in the spin-down channel, in the DFT field and in the WISP prediction alike" src="docs/figures/mnpd_spin_channels.png" width="100%">

WISP predicts the electron localization function (ELF) of a crystal from its atomic structure,
without an electronic-structure calculation. It gives both spin channels, on a grid or at any
point in the cell. The model is described in
[WISP: Learning Spin-Resolved Electron Localization from Atomic Environments](https://doi.org/10.26434/chemrxiv.15011092/v2).

## Install

```bash
git clone https://github.com/Austin243/WISP.git
cd WISP
python -m pip install -e .
```

Python 3.11 or newer is required. PyTorch and e3nn are installed as dependencies, and the model
weights come with the package.

## Predict an ELF

```bash
wisp predict POSCAR
```

This writes `wisp.ELFCAR`, which has the format of a VASP ELFCAR and opens in VESTA.

- **Input.** A POSCAR or CONTCAR with the line of element symbols. CIF and other formats work if
  ASE is installed (`pip install ase`). The structure must be periodic in three directions, so a
  slab or a molecule needs a cell with a vacuum layer.
- **Grid.** WISP uses the grid that VASP would choose for the cell with ENCUT = 680 eV and
  PREC = Accurate, the settings of its training data. An ELFCAR or CHGCAR given as the input keeps
  the grid stored in it, so a prediction can be compared with that calculation point by point.
- **Output.** The average of the two spin channels. Name the file `ELFCAR` or let it end in
  `.ELFCAR`, because VESTA uses the name to recognize ELF data.

| Option | Meaning |
| --- | --- |
| `-o FILE` | Output file. The default is `wisp.ELFCAR`. An existing file is kept unless `--overwrite` is given. |
| `--magmom "..."` | Site moments in μ<sub>B</sub>. Without it they are predicted. |
| `--spin-polarized` | Write spin-up and then spin-down, as VASP does, instead of their average. |
| `--device cuda` | Run on a GPU. |
| `--max-edges N` | Lower it from the default of 20,000 if memory runs short. |

On a laptop CPU, WISP evaluates between 5,000 and 14,000 grid points per second.

## Site moments

The two spin channels are defined by the magnetic moments of the atoms. WISP takes them as an
input:

```bash
wisp predict POSCAR --magmom "2*2.2 4*0" --spin-polarized
```

`--magmom` lists the collinear site moments in μ<sub>B</sub> in the order of the atoms, with the
`N*value` shorthand of VASP. Use the moments of a converged calculation, such as the last
magnetization table of an OUTCAR, and not the starting guesses of an INCAR. Spin-up is the
majority channel of the sites with positive moments, and reversing every moment swaps the two
channels.

Without `--magmom`, WISP predicts the moments and prints them. Two things follow from predicting
them from the geometry alone:

- The geometry does not say which spin is the majority, so use the average of the two channels,
  which is the default output.
- Atoms that are equivalent by symmetry receive the same moment. An antiferromagnet such as NiO
  therefore comes out ferromagnetic, and its moments have to be supplied.

## Examples

**MnPd, a ferromagnet.** With the site moments of its DFT calculation, WISP gives the two spin
channels shown at the top of this page next to the DFT result.

```bash
wisp predict examples/POSCAR_MnPd --magmom "3.951 0.312" --spin-polarized -o MnPd.ELFCAR
```

```text
MnPd: 2 atoms, grid 28 x 28 x 28 (21,952 points)
Site moments (muB), as given:
     1 Mn    3.951
     2 Pd    0.312
Wrote MnPd.ELFCAR (spin-up, then spin-down)
```

**Sc<sub>5</sub>Cl<sub>8</sub>, an electride.** Electrons are localized in the channels between
the scandium atoms, away from any nucleus. From the geometry alone, WISP places this interstitial
maximum (P) where DFT finds it.

```bash
wisp predict examples/POSCAR_Sc5Cl8 -o Sc5Cl8.ELFCAR
```

<img alt="ELF of Sc5Cl8 from DFT and from WISP as VESTA views with an isosurface at 0.70, with the interstitial maximum P marked on a line from A to B, and below them the ELF along that line from DFT and from WISP, which nearly coincide" src="docs/figures/sc5cl8_electride.png" width="520">

## From Python

```python
import wisp

model = wisp.load_model()                          # device="cuda" for a GPU
result = wisp.predict("POSCAR", model=model)       # or moments="2*2.2 4*0", or a list
result.average     # array [nx, ny, nz]; result.up and result.down are the two channels
result.moments     # site moments that were used, in muB
wisp.write_elfcar("prediction.ELFCAR", result)     # spin_polarized=True writes both channels

# ELF at any Cartesian points in angstrom: values[:, 0] is spin-up and values[:, 1] spin-down
values, moments = wisp.predict_points("POSCAR", [[0.0, 0.0, 1.5], [1.2, 0.4, 0.9]], model=model)

# Compare with a spin-polarized VASP calculation on its own grid
structure, dft = wisp.read_elfcar("ELFCAR")        # dft[..., 0] is spin-up, dft[..., 1] spin-down
result = wisp.predict("ELFCAR", moments="2*2.2 4*0", model=model)
error = abs(result.up - dft[..., 0]).mean()
```

`predict` and `predict_points` also take an `ase.Atoms` object or a pymatgen `Structure`. Moments
stored on such an object are not read, because they are often starting guesses; pass them through
`moments`. Grid point (i, j, k) lies at the fractional coordinates (i/nx, j/ny, k/nz). For many
structures, load the model once and pass it to each call.

## How it works

<img alt="Architecture of WISP in two panels. In panel a, an equivariant encoder turns the atomic structure with species, positions, cell and site moments into atomic features; a query point gathers directional features from the atoms within the cutoff, they are reduced to scalar invariants, a far-field branch is added, and a multilayer perceptron with a sigmoid returns the ELF at the point. In panel b, the shared network is evaluated with the site moments and with their reversal to give the spin-up and spin-down ELF, whose average is optional; below, a moment predictor supplies the moments from the geometry" src="docs/figures/architecture.png" width="100%">

An equivariant network encodes the atoms of a structure once, with their species and site moments.
A decoder then returns the ELF at any position from the atoms within 5 Å of it, and a far-field
branch covers positions that have no atom nearby, as in the gaps of layered materials and in
pores. Spin-down is the same network evaluated with every moment reversed. A second, smaller
network predicts the moments when none are given.

## Training data and element coverage

WISP was trained on PBE calculations of 409,542 structures of the MatPES dataset, which contain
89 elements.

| | |
| --- | --- |
| Not covered | Po, At, Rn, Fr, Ra and all elements beyond Pu |
| In fewer than 1,000 training structures | Ne (1), Ar (2), Kr (24), He (87), Xe (172) |

WISP prints a warning when a structure contains one of these elements.
`wisp.load_model().element_counts` gives the number of training structures for every element.
Site moments above 8 μ<sub>B</sub> are rejected, because the predictions break down beyond the
range of the training data.

## Training

`wisp.train_spin` trains a model on spin-resolved ELF data, and `configs/wisp.toml` has the
settings of the released weights. [docs/training.md](docs/training.md) describes the data format.

```bash
python -m wisp.train_spin --config configs/wisp.toml
wisp predict POSCAR --checkpoint runs/wisp/last.pt
```

## Citation

```bibtex
@article{ellis2026wisp,
  author  = {Ellis, Austin},
  title   = {{WISP}: Learning Spin-Resolved Electron Localization from Atomic Environments},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15011092/v2}
}
```

The training structures are from the MatPES dataset. Please also cite Kaplan et al.,
*A Foundational Potential Energy Surface Dataset for Materials*
([arXiv:2503.04070](https://doi.org/10.48550/arXiv.2503.04070)).

## License

[BSD 3-Clause](LICENSE)
