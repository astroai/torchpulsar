"""Reads pulsar and radio burst data, filterbank files of SIGPROC and PSRFITS, straight into tensors.

>>> import torchpulsar
>>> file = torchpulsar.open("search.fil")
>>> file.shape, file.bits                     # samples, polarizations, channels
((1048576, 1, 1024), 2)
>>> file[4096:8192, 0]                        # a tensor of these samples
>>> file.crops([0, 900, 5000], (256,), scaled=True)
"""

from ._native import Array, File, open

__all__ = ["Array", "File", "open"]
