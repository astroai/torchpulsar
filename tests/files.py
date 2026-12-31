"""Writes files as other programs do, without the library that is tested."""

import struct

import h5py
import hdf5plugin
import numpy as np
import torch
from astropy.io import fits

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


#: From an archive of the Long Wavelength Array, but with fewer samples.
INF = """ Data file name without suffix          =  drx_60319_DM9.183020_topo
 Telescope used                         =  LWA
 Instrument used                        =  DRX
 Object being observed                  =  B1112+50
 J2000 Right Ascension (hh:mm:ss.ssss)  =  11:15:38.4000
 J2000 Declination     (dd:mm:ss.ssss)  =  50:30:12.3000
 Data observed by                       =  a = b
 Epoch of observation (MJD)             =  60319.444186337293104
 Barycentered?           (1 yes, 0 no)  =  0
 Number of bins in the time series      =  1000
 Width of each time series bin (sec)    =  5.22448979591837e-05
 Any breaks in the data? (1 yes, 0 no)  =  1
 On/Off bin pair #  1                   =  0          , 899
 On/Off bin pair #  2                   =  999        , 999
 Type of observation (EM band)          =  Radio
 Beam diameter (arcsec)                 =  0
 Dispersion measure (cm-3 pc)           =  9.18302
 Central freq of low channel (Mhz)      =  25.2999999745
 Total bandwidth (Mhz)                  =  19.6
 Number of channels                     =  1024
 Channel bandwidth (Mhz)                =  0.019140625
 Data analyzed by                       =  pulsar
 Any additional notes:
    2 polns were summed.  Samples have 8 bits.
"""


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


def pfd(array, statistics, *, order="<", tried=(3, 5, 7), channels=32, has_place=True, **more):
    """Folded pulses of (parts, subbands, bins) as prepfold writes them, with seven numbers for each of its profiles."""
    parts, subbands, bins = array.shape
    data = struct.pack(order + "12i", *tried, subbands, parts, bins, channels, 1, 2, 1, 1, 1)
    for text in (b"a.fil", b"PSR_B0000+00", b"GBT", b"a.pfd.ps/CPS"):
        data += struct.pack(order + "i", len(text)) + text
    if has_place:
        data += b"11:15:38.4000".ljust(16, b"\0") + b"-50:30:12.29".ljust(16, b"\0")
    known = {"tepoch": 59000.25, "bepoch": 59001.5, "lofreq": 1200.0, "chan_wid": 0.5, "bestdm": 56.5, "fold_p1": 2.0}
    known |= more
    names = "dt startT endT tepoch bepoch avgvoverc lofreq chan_wid bestdm".split()
    for name in names + [f"{kind}_{i}" for kind in ("topo", "bary", "fold") for i in ("pow", "p1", "p2", "p3")]:
        # The strength is a float in a place for two of them.
        if name.endswith("pow"):
            data += struct.pack(order + "fi", known.get(name, 0.0), 77)
        else:
            data += struct.pack(order + "d", known.get(name, 0.0))
    data += struct.pack(order + "7d", *range(7)) + np.arange(sum(tried)).astype(order + "f8").tobytes()
    return data + array.astype(order + "f8").tobytes() + statistics.astype(order + "f8").tobytes()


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
        data += header + pack(block, bits, "little" if bits == 2 else "big")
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


def coded(number, digits):
    """Each digit in four bits."""
    return int(str(number).zfill(digits)[-digits:], 16)


def mark5b(array, bits, rate, *, first=0, lost=(), invalid=(), date=(821, 86399), before=b""):
    """Codes of (samples, 1, channels) as a Mark 5B recorder writes them, with so many frames in a second."""
    payload = np.frombuffer(pack(array, bits, "little"), "u1").reshape(-1, 10000)
    data = before
    for i, numbers in enumerate(payload):
        number = first + i
        day, second = date[0] + (date[1] + number // rate) // 86400, (date[1] + number // rate) % 86400
        words = [0xABADDEED, 0xBEAD << 16 | number % rate, coded(day, 3) << 20 | coded(second, 5)]
        words += [coded(number % rate * 10000 // rate, 4) << 16]
        if i not in lost:
            data += struct.pack("<4I", *words) + (b"\x44\x33\x22\x11" * 2500 if i in invalid else numbers.tobytes())
    return data


def mark4(array, tracks, fan, bits, *, rate=400, lost=(), invalid=(), noise=0, order=None, date=(9, 365, 86399.0)):
    """Codes of (samples, 1, channels), with a bit of each track at a time. The channels are in the order of the first
    track that each one has."""
    each = 1 if tracks == 16 else 2
    # The tracks of channels, by sample and bit. Neighbours belong to different channels.
    places = np.arange(tracks).reshape(-1, 32 if tracks == 64 else tracks)
    places = places.reshape(len(places), -1, bits, fan, each).transpose(0, 4, 1, 3, 2).reshape(-1, fan, bits)
    if order is not None:
        places = order[places]
        places = places[sorted(range(len(places)), key=lambda i: (lambda t: (t // 32, t % 2, t))(places[i, 0, 0]))]
    channels = len(places)
    assert array.shape[2] == channels and tracks == channels * bits * fan
    whole = array.reshape(-1, 20000, fan, channels)
    data = b""
    for i, numbers in enumerate(whole):
        on = np.zeros((20000, tracks), "u1")
        head = np.zeros((5, tracks), "u4")
        year, day, seconds = date
        seconds += i / rate
        year, day, seconds = (year, day, seconds) if seconds < 86400 else ((year + 1) % 10, 1, seconds - 86400)
        steps = round(seconds % 1 * 800)
        head[2] = 0xFFFFFFFF
        head[3] = year << 28 | coded(day, 3) << 16 | coded(int(seconds) // 3600, 2) << 8
        head[3] |= coded(int(seconds) // 60 % 60, 2)
        head[4] = coded(int(seconds) % 60, 2) << 24 | coded(steps * 5 // 4, 3) << 12
        for (channel, sample, bit), track in np.ndenumerate(places):
            on[:, track] = numbers[:, sample, channel] >> (bits - 1 - bit) & 1
            head[1, track] = sample << 22 | (bit == 1) << 21 | (channel % 2) << 20 | (channel // 2 % 16) << 16 | 0x6C
        if i in invalid:
            head[1, 3] |= 1 << 12
        on[:160] = (head[:, None] >> np.arange(31, -1, -1)[None, :, None] & 1).reshape(160, tracks)
        if i and noise:
            # Tapes have wrong bits, also in the headers, but not many at the same time.
            random = np.random.default_rng(i)
            on[np.arange(96, 156), random.integers(0, tracks, 60)] ^= 1
        if i not in lost:
            data += np.packbits(on, axis=1, bitorder="little").tobytes()
    return data
