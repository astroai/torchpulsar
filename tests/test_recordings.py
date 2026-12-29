import multiprocessing
import pickle
import struct

import numpy as np
import pytest
import torch

import torchpulsar

fits = pytest.importorskip("astropy.io.fits")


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


def psrfits(path, array, bits, rows, *, signed=False, zero=None, mode="SEARCH"):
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
    if zero is not None:
        header["ZERO_OFF"] = zero
    table.header.update(header)
    first = fits.PrimaryHDU()
    first.header["OBS_MODE"] = "PSR" if folded else mode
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


KINDS = [(1, False), (2, False), (4, False), (8, False), (8, True), (16, False), (16, True), (32, False)]


@pytest.mark.parametrize("bits, signed", KINDS)
@pytest.mark.parametrize("polarizations", [1, 4])
def test_filterbank(bits, signed, polarizations):
    array = numbers((3001, polarizations, 104), bits, signed=signed)
    more = {"signed": 1} if signed else {}
    file = torchpulsar.open(filterbank(array, bits, **more))
    assert (file.bits, file.dtype, file.shape) == (bits, array.dtype.name, array.shape)
    assert file.step == 1e-3 and file.header["source_name"] == "J0000+0000"
    assert np.allclose(file.frequencies, 1500 - 0.5 * np.arange(104))
    for index in windows(file, array):
        same(file.read(index, scaled=True), array[index].astype("f4"))
    starts = [[5, 0], [0, 40], [2901, 3]]
    same(
        file.crops([[t, 0, c] for t, c in starts], (100, 1, 64)),
        np.stack([array[t : t + 100, :1, c : c + 64] for t, c in starts]),
    )
    same(file.crops([7, 0, 3000], (1,)), array[[7, 0, 3000]][:, None])


@pytest.mark.parametrize("bits, signed", [kind for kind in KINDS if kind != (16, False)])
@pytest.mark.parametrize("polarizations", [1, 2])
def test_psrfits(tmp_path, bits, signed, polarizations):
    array = numbers((7 * 64, polarizations, 48), bits, signed=signed)
    zero = None if bits > 8 else (1 << bits) / 2 - 0.5
    scales, offsets, weights = psrfits(tmp_path / "a.fits", array, bits, 7, signed=signed, zero=zero)
    file = torchpulsar.open(tmp_path / "a.fits")
    assert (file.bits, file.dtype, file.shape) == (bits, array.dtype.name, array.shape)
    assert file.header["TELESCOP"] == "it's" and file.subint_header["NCHAN"] == 48
    assert np.allclose(file.frequencies, np.linspace(1200, 1500, 48))
    same(file.column("DAT_WTS"), weights)
    same(file.column("offs_sub"), np.arange(7)[:, None] * 0.5)
    rows = np.arange(len(array)) // 64
    changed = (array.astype("f8") - (zero or 0)) * scales.reshape(7, polarizations, 48)[rows]
    changed = changed + offsets.reshape(7, polarizations, 48)[rows]
    for index in windows(file, array):
        same(file.read(index, scaled=True), changed[index].astype("f4"))
        same(file.read(index, weighted=True), (changed * weights[rows][:, None])[index].astype("f4"))


@pytest.mark.parametrize("bits", [16, 32])
def test_folded(tmp_path, bits):
    array = numbers((5, 2, 16, 64), bits, signed=True)
    scales, offsets, _ = psrfits(tmp_path / "a.fits", array, bits, 5)
    file = torchpulsar.open(tmp_path / "a.fits")
    assert file.shape == array.shape and file.step is None
    changed = array.astype("f8") * scales.reshape(5, 2, 16, 1) + offsets.reshape(5, 2, 16, 1)
    for index in windows(file, array):
        same(file.read(index, scaled=True), changed[index].astype("f4"))


def test_a_long_recording(tmp_path):
    array = numbers((200_000, 1, 512), 2)
    (tmp_path / "a.fil").write_bytes(filterbank(array, 2))
    file = torchpulsar.open(tmp_path / "a.fil")
    for _ in windows(file, array, 5):
        pass
    starts = np.random.default_rng(3).integers(0, 200_000 - 256, 200)
    same(file.crops(starts, (256,)), np.stack([array[t : t + 256] for t in starts]))
    same(file.crops(torch.tensor(starts), (256,)), np.stack([array[t : t + 256] for t in starts]))


def test_recordings_that_were_cut_off_or_go_on(tmp_path):
    array = numbers((300, 1, 64), 8)
    data = filterbank(array, 8, nsamples=1000)
    path = tmp_path / "a.fil"
    path.write_bytes(data[:-100])
    file = torchpulsar.open(path)
    assert len(file) == 298
    path.write_bytes(data)
    same(file[290:298], array[290:298])
    assert len(torchpulsar.open(path)) == 300
    path.write_bytes(filterbank(array[:, :, :32], 8))
    with pytest.raises((ValueError, OSError), match="another recording"):
        file[0]
    psrfits(tmp_path / "a.fits", array, 8, 3)
    whole = (tmp_path / "a.fits").read_bytes()
    assert torchpulsar.open(whole).shape[0] == 300
    cut = torchpulsar.open(whole[:-9000])
    assert cut.shape[0] == 200
    same(cut[...], array[:200])


def test_what_is_refused(tmp_path):
    array = numbers((10, 1, 16), 8)
    for wrong in (b"", b"text", filterbank(array, 8, nbins=64), filterbank(array, 8, strange=1), filterbank(array, 7)):
        with pytest.raises((ValueError, OSError, NotImplementedError)):
            torchpulsar.open(wrong)
    fits.PrimaryHDU(array).writeto(tmp_path / "a.fits")
    with pytest.raises(NotImplementedError, match="SUBINT"):
        torchpulsar.open(tmp_path / "a.fits")
    file = torchpulsar.open(filterbank(array, 8))
    for wrong in ((0, 0, 0, 0), 10, (0, 0, 16)):
        with pytest.raises(IndexError):
            file[wrong]
    with pytest.raises(ValueError, match="no table"):
        file.column("DAT_WTS")
    assert file.subint_header is None
    assert repr(file) == f"<torchpulsar.File {len(filterbank(array, 8))} bytes: shape (10, 1, 16), 8 bits>"


@pytest.mark.parametrize("kind", ["filterbank", "psrfits"])
def test_damaged_files_raise_errors(tmp_path, kind):
    array = numbers((64, 2, 16), 4)
    psrfits(tmp_path / "a.fits", array, 4, 4)
    data = filterbank(array, 4) if kind == "filterbank" else (tmp_path / "a.fits").read_bytes()
    random = np.random.default_rng(4)
    head = len(data) - array.size // 2 - 2000 if kind == "psrfits" else 220
    seen = set()
    for i in range(3000):
        wrong = bytearray(data)
        at = random.integers(head)
        if i % 3 == 0:
            wrong = wrong[: random.integers(len(wrong))]
        elif i % 3 == 1:
            wrong[at] = random.integers(256)
        else:
            wrong[at] = random.choice(list(b"0123456789 "))
        try:
            file = torchpulsar.open(bytes(wrong))
            file.read(slice(0, 5), weighted=True)
            seen.add("read")
        except (ValueError, OSError, NotImplementedError, MemoryError):
            seen.add("refused")
    assert seen == {"read", "refused"}


def child(file, answers):
    answers.put(int(file.read(slice(0, 10)).sum()))


def test_other_processes_and_places(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    array = numbers((3000, 1, 64), 4)
    path = tmp_path / "a.fil"
    path.write_bytes(filterbank(array, 4))
    file = pickle.loads(pickle.dumps(torchpulsar.open(path, "numpy")))
    assert type(file[0]) is np.ndarray
    context = multiprocessing.get_context("spawn")
    answers = context.Queue()
    process = context.Process(target=child, args=(file, answers))
    process.start()
    assert answers.get(timeout=60) == array[:10].sum()
    process.join()
    fsspec.filesystem("memory").pipe("/a.fil", path.read_bytes())
    for source in ("memory://a.fil", path.open("rb")):
        same(torchpulsar.open(source)[100:2000, 0, 5:9], array[100:2000, 0, 5:9])
