import multiprocessing
import pickle

import numpy as np
import pytest
import torch
from astropy.io import fits
from files import filterbank, numbers, psrfits, same, windows

import torchpulsar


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
