"""Read the six FOF-CT trace tables in accession and trace-ID order."""
import csv
import math
from pathlib import Path

CONTACT_THRESHOLD_NM = 238.0
MIN_NODES = 37
LOCI = tuple(range(50_590_004, 52_750_076 + 30_001, 30_001))
LOCUS_INDEX = {start: index for index, start in enumerate(LOCI)}
LOCUS_COUNT = len(LOCI)

SOURCE_FILES = (
    (0, 1, "4DNFIZWUQTXF.csv"),
    (0, 2, "4DNFIKVZTN9K.csv"),
    (0, 3, "4DNFID7HZ8LX.csv"),
    (1, 1, "4DNFIJYFR8FT.csv"),
    (1, 2, "4DNFIIOVHG1I.csv"),
    (1, 3, "4DNFI4VLY3WU.csv"),
)

Coordinates = list[tuple[float, float, float] | None]
Trace = tuple[list[bool], Coordinates]


def _read_fof_rows(path: Path) -> list[dict[str, str]]:
    """Read a FOF-CT table whose column declaration is embedded in comments."""

    columns: list[str] | None = None
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for values in reader:
            if not values:
                continue
            first = values[0]
            if first.startswith("##columns=("):
                declaration = first.removeprefix("##columns=(")
                declaration += "," + ",".join(values[1:])
                columns = [value.strip() for value in declaration.rstrip(")").split(",")]
                continue
            if first.startswith("#"):
                continue
            if columns is None:
                raise ValueError(f"No ##columns declaration before data in {path}")
            if len(values) != len(columns):
                raise ValueError(f"Malformed row in {path}: expected {len(columns)} values")
            rows.append(dict(zip(columns, values)))
    if columns is None:
        raise ValueError(f"No ##columns declaration in {path}")
    required = {"Trace_ID", "X", "Y", "Z", "Chrom", "Chrom_Start"}
    if not required.issubset(columns):
        raise ValueError(f"Missing required columns in {path}: {required - set(columns)}")
    return rows


def load_traces(path: Path) -> list[Trace]:
    """Return canonical observation masks and coordinates for every trace."""

    coordinates: dict[int, Coordinates] = {}
    masks: dict[int, list[bool]] = {}
    for row in _read_fof_rows(path):
        if row["Chrom"] != "chr6":
            continue
        locus_index = LOCUS_INDEX.get(int(row["Chrom_Start"]))
        if locus_index is None:
            continue
        xyz = tuple(float(row[axis]) for axis in ("X", "Y", "Z"))
        if not all(math.isfinite(value) for value in xyz):
            continue
        trace_id = int(row["Trace_ID"])
        if trace_id not in masks:
            masks[trace_id] = [False] * LOCUS_COUNT
            coordinates[trace_id] = [None] * LOCUS_COUNT
        masks[trace_id][locus_index] = True
        coordinates[trace_id][locus_index] = xyz
    return [(masks[trace_id], coordinates[trace_id]) for trace_id in sorted(masks)]
