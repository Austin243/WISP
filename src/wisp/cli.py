"""Command line: ``wisp predict STRUCTURE`` writes the predicted ELF as an ELFCAR."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

from . import __version__
from .inference import (
    DEFAULT_MAX_EDGES,
    _read,
    checked_moments,
    load_model,
    predict,
    write_elfcar,
)
from .vasp import _ELEMENTS, vasp_grid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wisp", description="WISP: spin-resolved ELF from atomic structure")
    parser.add_argument("--version", action="version", version=f"wisp {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "predict", help="predict the ELF of a structure and write an ELFCAR",
        description="Predict the ELF of a structure and write it as an ELFCAR. The grid is the one VASP uses "
                    "for the cell with ENCUT = 680 eV and PREC = Accurate, the settings of the training data; "
                    "an ELFCAR or CHGCAR given as the structure keeps its own grid.")
    run.add_argument("structure", type=Path,
                     help="POSCAR, CONTCAR, ELFCAR or CHGCAR; other formats (CIF, ...) if ASE is installed")
    run.add_argument("-o", "--output", type=Path, default=Path("wisp.ELFCAR"),
                     help="output file (default: wisp.ELFCAR)")
    run.add_argument("--magmom", metavar="MOMENTS",
                     help="site moments in muB in the order of the atoms, VASP style, e.g. '2*2.2 -2.2 4*0'; "
                          "use the moments of the magnetic state, not starting guesses. "
                          "Without this option the model predicts them")
    run.add_argument("--spin-polarized", action="store_true",
                     help="write spin-up and spin-down instead of their average")
    run.add_argument("--checkpoint", type=Path, help="model checkpoint (default: the bundled WISP weights)")
    run.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    run.add_argument("--max-edges", type=int, default=DEFAULT_MAX_EDGES, metavar="N",
                     help=f"atom-to-point pairs per network pass (default {DEFAULT_MAX_EDGES}); "
                          "lower it if memory runs short, raise it on a large GPU")
    run.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return parser


def _formula(numbers: list[int]) -> str:
    counts = {number: numbers.count(number) for number in dict.fromkeys(numbers)}
    return "".join(_ELEMENTS[z - 1] + (str(n) if n > 1 else "") for z, n in counts.items())


def _progress(done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r  {100 * done // total:3d}%", end=end, file=sys.stderr, flush=True)


def _predict(args) -> int:
    structure, file_grid = _read(args.structure)
    numbers = structure.numbers.tolist()
    moments = checked_moments(args.magmom, len(numbers))
    if args.output.resolve() == args.structure.resolve():
        raise ValueError("the output would overwrite the input structure")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; choose another -o name or pass --overwrite")
    folder = args.output.resolve().parent
    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a directory")
    folder.mkdir(parents=True, exist_ok=True)
    if not os.access(folder, os.W_OK):
        raise PermissionError(f"cannot write to {folder}")
    shape = file_grid or vasp_grid(structure)
    if "ELFCAR" not in args.output.name.upper():
        warnings.warn("VESTA reads a file as ELF only if it is called ELFCAR or ends in .ELFCAR")
    if args.device.startswith("mps"):
        warnings.warn("the Apple GPU backend is much slower than the CPU for this model")
    model = load_model(args.checkpoint, args.device)
    print(f"{_formula(numbers)}: {len(numbers)} atom{'s' if len(numbers) != 1 else ''}, "
          f"grid {shape[0]} x {shape[1]} x {shape[2]} "
          f"({shape[0] * shape[1] * shape[2]:,} points)", flush=True)
    result = predict(args.structure, moments=moments, model=model, max_edges=args.max_edges,
                     progress=_progress)
    source = "predicted from the geometry" if result.moments_predicted else "as given"
    print(f"Site moments (muB), {source}:")
    for index, (number, moment) in enumerate(zip(numbers, result.moments.tolist()), start=1):
        print(f"  {index:4d} {_ELEMENTS[number - 1]:2s} {moment:8.3f}")
    write_elfcar(args.output, result, spin_polarized=args.spin_polarized, overwrite=args.overwrite)
    channels = "spin-up, then spin-down" if args.spin_polarized else "average of the two spin channels"
    print(f"Wrote {args.output} ({channels})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    previous = warnings.showwarning
    warnings.showwarning = lambda message, *_, **__: print(f"wisp: warning: {message}", file=sys.stderr)
    try:
        return _predict(args)
    except (ValueError, OSError, ArithmeticError) as error:
        print(f"wisp: error: {' '.join(str(error).split())}", file=sys.stderr)
        return 2
    finally:
        warnings.showwarning = previous
        try:
            sys.stdout.flush()
        except BrokenPipeError:      # the reader closed the pipe, as in `wisp predict ... | head -1`
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


if __name__ == "__main__":
    raise SystemExit(main())
