"""Reads and writes pulsar and radio burst data as tensors: filterbank files of SIGPROC, PSRFITS and Breakthrough Listen's
HDF5, folded pulses, also those of PRESTO, its time series, and the voltages of GUPPI, DADA, VDIF, Mark 5B and Mark 4.

>>> import torchpulsar
>>> file = torchpulsar.open("search.fil")
>>> file.shape, file.bits                     # samples, polarizations, channels
((1048576, 1, 1024), 2)
>>> file[4096:8192, 0]                        # a tensor of these samples
>>> file.crops([0, 900, 5000], (256,), scaled=True)
>>> torchpulsar.open(["a.raw", "b.raw"])      # several files as one recording
>>> torchpulsar.write("part.fil", file[:4096], like=file)

`torchpulsar.ops` has what comes after that, with gradients and on any device: dedispersion, folding and more. It needs
PyTorch.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from ._native import Array, File, Writer, create, keep_unpacked, open

__all__ = ["Array", "File", "Writer", "create", "keep_unpacked", "open", "write"]


def write(
    path: Any,
    data: Any,
    *,
    like: File | None = None,
    step: float | None = None,
    frequencies: Sequence[float] | None = None,
    start: tuple[int, float] | float | None = None,
    bits: int | None = None,
    header: Mapping[str, Any] | None = None,
    subint_header: Mapping[str, Any] | None = None,
    block: int | None = None,
    format: str | None = None,
    overwrite: bool = False,
    scale: Any = None,
    offset: Any = None,
    weights: Any = None,
    period: float | None = None,
    columns: Mapping[str, Any] | None = None,
) -> None:
    """Write a recording that is in memory. `create` says what the arguments mean, and `Writer.write` does for `scale`,
    `offset`, `weights` and `columns`.
    """
    with create(
        path,
        like=like,
        step=step,
        frequencies=frequencies,
        start=start,
        bits=bits,
        header=header,
        subint_header=subint_header,
        block=block,
        format=format,
        overwrite=overwrite,
        period=period,
    ) as file:
        file.write(data, scale=scale, offset=offset, weights=weights, columns=columns)
