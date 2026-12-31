"""Writes files as other programs do, without the library that is tested."""

import struct

import h5py
import hdf5plugin
import numpy as np
import torch
from astropy.io import fits

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


def numbers(shape, bits, seed=0, signed=False):
    random = np.random.default_rng(seed)
    if bits == 32:
        return random.normal(size=shape).astype("f4")
    dtype = np.dtype(f"{'i' if signed else 'u'}{max(bits, 8) // 8}")
    low, high = (-(1 << bits - 1), 1 << bits - 1) if signed else (0, 1 << bits)
    return random.integers(low, high, shape, dtype)


def pack(array, bits, bitorder):
    if bits >= 8:
        return array.tobytes()
    each = (array.reshape(-1, 1) >> np.arange(bits)[:: 1 if bitorder == "little" else -1]) & 1
    return np.packbits(each.astype("u1").ravel(), bitorder=bitorder).tobytes()


def filterbank(array, bits, **more):
    """The bytes of a file of SIGPROC."""

    def text(value):
        return struct.pack("<i", len(value)) + value.encode()

    names = {"nchans": array.shape[2], "nifs": array.shape[1], "nbits": bits, "tsamp": 1e-3, "fch1": 1500.0}
    names |= {"foff": -0.5, "source_name": "J0000+0000", "src_raj": 1234.5, **more}
    data = text("HEADER_START")
    for name, value in names.items():
        data += text(name)
        if name == "signed":
            data += struct.pack("b", value)
        else:
            data += {int: lambda v: struct.pack("<i", v), float: lambda v: struct.pack("<d", v), str: text}[
                type(value)
            ](value)
    return data + text("HEADER_END") + pack(array, bits, "little")


def breakthrough(path, array, *, chunks=True, codec="bitshuffle", **more):
    """A file of HDF5 as blimpy writes it."""
    codecs = {"bitshuffle": lambda: hdf5plugin.Bitshuffle(), "gzip": lambda: {"compression": "gzip"}, None: dict}
    names = {"nchans": array.shape[2], "nifs": array.shape[1], "nbits": 8 * array.itemsize, "tsamp": 1e-3}
    names |= {"fch1": 1500.0, "foff": -0.5, "source_name": "J0000+0000", "src_raj": 12.5, "src_dej": -0.75, **more}
    with h5py.File(path, "w") as file:
        file.attrs["CLASS"], file.attrs["VERSION"] = "FILTERBANK", "1.0"
        data = file.create_dataset("data", data=array, chunks=chunks, **codecs[codec]())
        for i, label in enumerate((b"time", b"feed_id", b"frequency")):
            data.dims[i].label = label
        data.attrs.update({name: value for name, value in names.items() if value is not None})
        file.create_dataset("mask", array.shape, "u1", chunks=chunks)
    return path.read_bytes()


def psrfits(path, array, bits, rows, *, signed=False, zero=None, mode="SEARCH", before=0):
    """Writes (samples, polarizations, channels[, bins])."""
    folded = array.ndim == 4
    per_row = len(array) // rows
    axes = array.shape[1:]
    kind = {16: "I", 32: "E"}.get(bits, "B")
    packed = [pack(part.astype(part.dtype.newbyteorder(">")), bits, "big") for part in np.split(array, rows)]
    data = np.stack([np.frombuffer(one, {"I": ">i2", "E": ">f4", "B": "u1"}[kind]) for one in packed])
    random = np.random.default_rng(1)
    channels = axes[1]
    scales = random.uniform(0.5, 2, (rows, axes[0] * channels)).astype("f4")
    offsets = random.normal(size=scales.shape).astype("f4")
    weights = random.integers(0, 2, (rows, channels)).astype("f4")
    frequencies = np.broadcast_to(np.linspace(1200, 1500, channels), (rows, channels))
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("OFFS_SUB", "1D", array=np.arange(rows) * 0.5),
            fits.Column("DAT_FREQ", f"{channels}D", array=frequencies),
            fits.Column("DAT_WTS", f"{channels}E", array=weights),
            fits.Column("DAT_OFFS", f"{offsets.shape[1]}E", array=offsets),
            fits.Column("DAT_SCL", f"{scales.shape[1]}E", array=scales),
            fits.Column("DATA", f"{data.shape[1]}{kind}", array=data),
        ],
        name="SUBINT",
    )
    header = {"NPOL": axes[0], "NCHAN": channels, "NBITS": bits, "NSBLK": per_row, "TBIN": 1e-3, "SIGNINT": int(signed)}
    header |= {"NBIN": axes[2] if folded else 1, "NSBLK": 1 if folded else per_row}
    header["NSUBOFFS"] = before
    if zero is not None:
        header["ZERO_OFF"] = zero
    table.header.update(header)
    first = fits.PrimaryHDU()
    first.header["OBS_MODE"] = "PSR" if folded else mode
    first.header.update({"STT_IMJD": 59000, "STT_SMJD": 100, "STT_OFFS": 0.5})
    first.header["TELESCOP"] = ("it''s".replace("''", "'"), "a / comment")
    other = fits.ImageHDU(np.zeros((3, 1000), "i2"))
    fits.HDUList([first, other, table]).writeto(path, overwrite=True)
    return scales, offsets, weights


def same(found, wanted):
    found = found.numpy() if isinstance(found, torch.Tensor) else np.asarray(found)
    assert found.dtype == wanted.dtype and found.shape == wanted.shape
    assert np.array_equal(found, wanted)


def windows(file, array, count=60, seed=2):
    random = np.random.default_rng(seed)
    same(file[...], array)
    for _ in range(count):
        index = []
        for length in array.shape:
            if random.random() < 0.2:
                index.append(int(random.integers(-length, length)))
            else:
                start, stop = sorted(random.integers(0, length + 1, 2).tolist())
                index.append(slice(start, stop, int(random.choice([1, 1, 1, 2, 5]))))
        index = tuple(index[: random.integers(1, len(index) + 1)])
        same(file[index], array[index])
        yield index


def card(name, value):
    text = f"'{value:<8}'" if isinstance(value, str) else str(value)
    return f"{name:<8}= {text:>20}".ljust(80).encode()


def guppi(array, bits, samples, *, overlap=0, lost=(), direct=False, by_time=False, packets=4, **more):
    """A raw file of (samples, polarizations, channels, 2), with so many samples in a block."""
    count, polarizations, channels, _ = array.shape
    packet = samples // 4
    start = {"BACKEND": "GUPPI", "OBSNCHAN": channels, "NPOL": 4 if polarizations == 2 else 1, "NBITS": bits}
    start |= {"OBSFREQ": 1400.0, "OBSBW": -64.0, "TBIN": 1e-5, "OVERLAP": overlap, "DIRECTIO": int(direct)}
    start |= {"PKTSIZE": packet * polarizations * channels * bits // 4, "STT_IMJD": 59000, "STT_SMJD": 86390}
    start |= {"STT_OFFS": 0.25, "BLOCSIZE": (samples + overlap) * polarizations * channels * bits // 4, **more}
    data = b""
    for i, first in enumerate(range(0, count - overlap, samples)):
        if i in lost:
            continue
        block = array[first : first + samples + overlap]
        block = block if by_time else block.transpose(2, 0, 1, 3)
        if by_time:
            block = block.transpose(0, 2, 1, 3)
        # Headers do not have the same length everywhere.
        header = start | {"PKTIDX": i * packets + more.get("PKTIDX", 0)} | ({"NEWS": "x"} if i == 5 else {})
        header = b"".join(card(name, value) for name, value in header.items()) + b"END".ljust(80)
        header += b" " * (-len(header) % 512 if direct else 0)
        data += header + pack(block, bits, "big")
    return data


def dada(array, bits, order=None, **more):
    """(samples, polarizations, channels, parts) as a file of PSRDADA."""
    count, polarizations, channels, parts = array.shape
    header = {"HEADER": "DADA", "HDR_SIZE": 4096, "NBIT": bits, "NDIM": parts, "NPOL": polarizations, "NCHAN": channels}
    header |= {"TSAMP": 0.5, "FREQ": 1400, "BW": -32.0, "UTC_START": "2020-02-29-23:59:59.5", **more}
    if more.get("INSTRUMENT") == "MKBF":
        array = array.reshape(-1, 256, *array.shape[1:]).transpose(0, 2, 3, 1, 4)
    elif order != "TPF":
        array = array.transpose(0, 2, 1, 3)
    if order:
        header["ORDER"] = order
    text = "".join(f"{name:<12} {value}   # what it is\n" for name, value in header.items())
    return text.encode().ljust(4096, b"\0") + pack(array, bits, "little")


def vdif(
    array, bits, samples, rate, *, threads=None, lost=(), invalid=(), order=None, edv=0, seconds=100, legacy=False
):
    """Codes of (samples, threads, channels, parts), with so many samples in a frame and frames in a second."""
    count, threads_, channels, parts = array.shape
    threads = threads or list(range(threads_))
    frames = []
    for place in range(count // samples):
        for thread in range(threads_):
            payload = pack(array[place * samples :][:samples, thread], bits, "little")
            size = 16 if legacy else 32
            assert len(payload) % 8 == 0 and samples * channels * parts * bits == len(payload) * 8
            words = [seconds + place // rate | legacy << 30 | ((place, thread) in invalid) << 31]
            words += [40 << 24 | place % rate, 1 << 29 | int(np.log2(channels)) << 24 | (len(payload) + size) // 8]
            words += [(parts == 2) << 31 | bits - 1 << 26 | threads[thread] << 16 | int.from_bytes(b"AB")]
            if not legacy:
                kilohertz = rate * samples // (1000 * (3 - parts))
                words += [edv << 24 | (kilohertz if edv else 0), 0xACABFEED if edv else 0, 0, 0]
            if (place, thread) not in lost:
                frames.append(struct.pack(f"<{size // 4}I", *words) + payload)
    if order is not None:
        frames = [frames[i] for i in order(len(frames))]
    return b"".join(frames)
