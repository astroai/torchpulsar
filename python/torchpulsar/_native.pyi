from collections.abc import Sequence
from types import EllipsisType
from typing import Any, Literal, SupportsIndex

Library = Literal["torch", "jax", "numpy"] | None
Pick = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Index = Pick | tuple[Pick, ...]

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
    """A filterbank file of SIGPROC, or one of PSRFITS. `file[0:4096]` reads these samples.

    Its axes are samples, polarizations and channels. For folded data they are subintegrations, polarizations, channels
    and bins of the pulse.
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
    def dtype(self) -> str:
        """The type of the numbers in memory without `scaled`."""
    @property
    def bits(self) -> int:
        """The bits of a number in the file."""
    @property
    def step(self) -> float | None:
        """Seconds from one sample to the next, or None for folded data."""
    @property
    def frequencies(self) -> list[float]:
        """The middles of the channels in MHz, in the order of the file."""
    def read(self, index: Index | None = None, *, scaled: bool = False, weighted: bool = False) -> Any:
        """Read a window. With `scaled` it has floats, after the scales and offsets of PSRFITS."""
    def crops(self, starts: Any, size: Sequence[int], *, scaled: bool = False, weighted: bool = False) -> Any:
        """Many windows of the same size as one tensor with a new first axis. `starts` has a row for each."""
    def column(self, name: str) -> Any:
        """A column of the table SUBINT of PSRFITS, such as "DAT_WTS", with a row for each of its rows."""
    def __getitem__(self, key: Index) -> Any: ...
    def __len__(self) -> int: ...

def open(source: Any, library: Library = "torch", device: Any = None) -> File: ...
