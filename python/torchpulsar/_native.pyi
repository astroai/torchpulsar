from array import array
from collections.abc import Iterator, Mapping, Sequence
from types import EllipsisType
from typing import Any, Literal, Self, SupportsIndex

Library = Literal["torch", "jax", "numpy"] | None
Pick = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Index = Pick | tuple[Pick, ...]
Header = Mapping[str, bool | int | float | str]

class Array:
    """Numbers that belong to no library. PyTorch, JAX and NumPy can take them over without a copy."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def address(self) -> int: ...
    def __dlpack__(self, **options: Any) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class File:
    """A recording: a file of SIGPROC, PSRFITS, PRESTO, GUPPI, DADA, VDIF, Mark 5B, Mark 4 or HDF5, or several of them as
    one. `file[0:4096]` reads these samples.

    Its axes are samples, polarizations and channels. Folded data have subintegrations instead of samples, and the bins
    of the pulse as a last axis. For voltages with two parts, the last axis has the real and the imaginary one.
    """

    @property
    def header(self) -> dict[str, bool | int | float | str]:
        """What the header says. Of PSRFITS, this is the header of the whole file."""
    @property
    def subint_header(self) -> dict[str, bool | int | float | str] | None:
        """The header of the table SUBINT of PSRFITS."""
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def format(
        self,
    ) -> Literal["sigproc", "psrfits", "presto", "prepfold", "guppi", "dada", "vdif", "mark5b", "mark4", "hdf5"]: ...
    @property
    def dtype(self) -> str:
        """The type of the numbers in memory without `scaled`."""
    @property
    def bits(self) -> int:
        """The bits of a number in the file."""
    @property
    def step(self) -> float | None:
        """Seconds from one sample to the next, or None for folded data."""
    @property
    def frequencies(self) -> array[float]:
        """The middles of the channels in MHz, in the order of the file. PSRFITS has them in each row, and these are of
        the first. For a `.pfd`, they are those of the highest channel in each subband, as in PRESTO.
        """
    def channels(self, low: float, high: float) -> slice:
        """The channels whose middles are from `low` to `high` MHz, for an index. Unlike `frequencies`, this is quick for
        files with millions of channels.
        """
    @property
    def start(self) -> tuple[int, float] | None:
        """When the first sample began: a day, as a modified Julian date, and the seconds since it began."""
    def gaps(self) -> list[tuple[int, int]]:
        """The samples that were lost, as pairs of a first one and the one behind the last."""
    def read(self, index: Index | None = None, *, scaled: bool = False, weighted: bool = False) -> Any:
        """Read a window. With `scaled` it has floats, after the scales and offsets of PSRFITS or the levels of voltages,
        which are complex if they have two parts. With `weighted`, all are also multiplied by DAT_WTS.
        """
    def crops(self, starts: Any, size: Sequence[int], *, scaled: bool = False, weighted: bool = False) -> Any:
        """Many windows of the same size as one tensor with a new first axis. `starts` has a row for each."""
    def blocks(
        self,
        size: int,
        *,
        overlap: int = 0,
        start: int = 0,
        stop: int | None = None,
        scaled: bool = False,
        weighted: bool = False,
    ) -> Iterator[tuple[int, Any]]:
        """All samples, `size` at a time: pairs of a first sample and a tensor. Each has the last `overlap` samples of
        the one before it again.
        """
    @property
    def columns(self) -> list[str]:
        """The columns of the table SUBINT of PSRFITS that `column` can read, by their names. A `.pfd` has some as well."""
    def column(self, name: str, *, library: Library = None, device: Any = None) -> Any:
        """A column of the table SUBINT of PSRFITS, such as "DAT_WTS", with a row for each of its rows. For a `.pfd`, it is
        what PRESTO knows of the samples in each profile, such as "numdata", with a number for each subband. Many have 64
        bits, which the GPU of a Mac does not take, and JAX only with a setting: `library` and `device` are for this one
        alone.
        """
    def __getitem__(self, key: Index) -> Any: ...
    def __len__(self) -> int: ...

class Writer:
    """Writes a recording, some samples after the other. The file has its name only after `close`, or at the end of a
    `with` block without an error. Otherwise, there is no file.
    """

    def write(
        self,
        data: Any,
        *,
        scale: Any = None,
        offset: Any = None,
        weights: Any = None,
        columns: Mapping[str, Any] | None = None,
    ) -> None:
        """Write more samples, with the axes that `File` has. `scale` and `offset` have a number for each channel of
        each polarization, and `weights` one for each channel. Only PSRFITS has them, and more `columns` such as
        "TEL_AZ" or "OFFS_SUB". They are for all of these samples, or have a row for each row of the table.
        """
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *error: object) -> None: ...

class Shifts:
    """The sums of shifted channels, for `torchpulsar.ops`."""

    def __init__(self, delays: Any, together: int = 256) -> None: ...
    @property
    def parts(self) -> list[tuple[int, list[Any]]]: ...
    def add(self, numbers: Any, length: int, *, spread: bool = False) -> Any: ...

def open(
    source: Any,
    library: Library = "torch",
    device: Any = None,
    gaps: bool = False,
    channels: int | None = None,
    bits: int | None = None,
    step: float | None = None,
    near: float | None = None,
) -> File:
    """Open a path, an address, a file that is open in Python, bytes, or a list of them as one recording. `device` is one
    of PyTorch, or for JAX a name such as "gpu" or "cuda:1", one of `jax.devices()`, or a sharding.

    The others are for what a file does not say itself: Mark 5B needs `channels`, and `bits` if there are not 2. `step`
    is for frames shorter than a second, and `near` is a modified Julian date less than 500 days from a file of Mark 5B,
    or 5 years from one of Mark 4.
    """

def keep_unpacked(bytes: int) -> None:
    """Keep no more than so many bytes of unpacked chunks of HDF5, for all files together. It is 256 MB otherwise."""

def create(
    path: Any,
    *,
    like: File | None = None,
    step: float | None = None,
    frequencies: Sequence[float] | None = None,
    start: tuple[int, float] | float | None = None,
    bits: int | None = None,
    header: Header | None = None,
    subint_header: Header | None = None,
    block: int | None = None,
    format: str | None = None,
    overwrite: bool = False,
    period: float | None = None,
) -> Writer:
    """Begin a new recording, whose samples come later with `Writer.write`. `period` is for folded pulses, and `step` is
    how long a subintegration of them is.
    """
