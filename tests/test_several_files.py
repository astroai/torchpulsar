import pickle

import numpy as np
import pytest

import torchpulsar
from files import dada, filterbank, guppi, numbers, psrfits, same, vdif, windows

STEP = 1e-3


def split(tmp_path, array, bits, places, dates=None):
    """Files of SIGPROC that begin at these samples, and end where the next one begins."""
    paths = []
    for i, start in enumerate(places):
        stop = places[i + 1] if i + 1 < len(places) else len(array)
        date = 59000.25 + start * STEP / 86400 if dates is None else dates[i]
        paths.append(tmp_path / f"{i}.fil")
        paths[-1].write_bytes(filterbank(array[start:stop], bits, **({} if date is None else {"tstart": date})))
    return paths


@pytest.mark.parametrize("bits", [2, 8, 32])
def test_files_that_follow_each_other(tmp_path, bits):
    array = numbers((3000, 2, 32), bits)
    paths = split(tmp_path, array, bits, [0, 700, 701, 2222])
    file = torchpulsar.open(paths)
    assert file.shape == array.shape and file.start == pytest.approx((59000, 21600.0)) and file.gaps() == []
    for _ in windows(file, array):
        pass
    starts = np.random.default_rng(0).integers(0, 2900, 30)
    same(file.crops(starts, (100,), scaled=True), np.stack([array[t : t + 100] for t in starts]).astype("f4"))
    # The dates say which one is first.
    same(torchpulsar.open(paths[::-1])[...], array)
    same(pickle.loads(pickle.dumps(file))[690:710], array[690:710])
    assert "4 files" in repr(file)
    # Without dates, the list does.
    paths = split(tmp_path, array, bits, [0, 1500], dates=[None, None])
    same(torchpulsar.open(paths[::-1])[...], np.concatenate([array[1500:], array[:1500]]))


def test_more_files_than_can_be_open(tmp_path):
    array = numbers((3000, 1, 16), 8)
    file = torchpulsar.open(split(tmp_path, array, 8, list(range(0, 3000, 2))))
    same(file[...], array)
    same(file[5:2990:7], array[5:2990:7])


def test_gaps_between_files(tmp_path):
    array = numbers((3000, 1, 32), 8) | 1
    paths = split(tmp_path, array, 8, [0, 1000, 2000])
    with pytest.raises(ValueError, match="1000 samples missing in front of .*2.fil"):
        torchpulsar.open([paths[0], paths[2]])
    file = torchpulsar.open([paths[0], paths[2]], gaps=True)
    array[1000:2000] = 0
    assert file.gaps() == [(1000, 2000)] and len(file) == 3000
    for _ in windows(file, array):
        pass
    same(pickle.loads(pickle.dumps(file))[...], array)
    same(file[1100:1200], array[1100:1200])


def test_files_that_do_not_belong_together(tmp_path):
    array = numbers((3000, 1, 32), 8)
    good = split(tmp_path, array, 8, [0])[0]
    for i, other in enumerate(
        [
            filterbank(array[:, :, :16], 8, tstart=59001.0),
            filterbank(array >> 4, 4, tstart=59001.0),
            filterbank(array, 8, tstart=59001.0, tsamp=2e-3),
            filterbank(array, 8, tstart=59001.0, fch1=1501.0),
        ]
    ):
        (tmp_path / f"other{i}.fil").write_bytes(other)
        with pytest.raises(ValueError, match="no single recording"):
            torchpulsar.open([good, tmp_path / f"other{i}.fil"], gaps=True)
    # The same samples twice.
    with pytest.raises(ValueError, match="begins before"):
        torchpulsar.open([good, good])
    with pytest.raises(ValueError):
        torchpulsar.open([])


def test_a_search_in_several_files_of_psrfits(tmp_path):
    array = numbers((6 * 64, 2, 16), 4)
    paths, wanted, weights = [], [], []
    for i, rows in enumerate([(0, 2), (2, 3), (3, 6)]):
        part = array[rows[0] * 64 : rows[1] * 64]
        paths.append(tmp_path / f"{i}.fits")
        count = rows[1] - rows[0]
        scales, offsets, weight = psrfits(paths[-1], part, 4, count, before=rows[0])
        each = np.arange(len(part)) // 64
        shape = (count, 2, 16)
        wanted.append(part.astype("f8") * scales.reshape(shape)[each] + offsets.reshape(shape)[each])
        weights.append(weight)
    file = torchpulsar.open([str(path) for path in paths])
    for index in windows(file, array):
        same(file.read(index, scaled=True), np.concatenate(wanted)[index].astype("f4"))
    same(file.column("DAT_WTS"), np.concatenate(weights))


def test_voltages_in_several_files(tmp_path):
    array = numbers((2560 + 32, 2, 16, 2), 8, signed=True)
    # Each file of an observation has the date of the first one, and the packets or bytes before it.
    raw = [
        guppi(array[: 1024 + 32], 8, 256, overlap=32),
        guppi(array[1024 : 2048 + 32], 8, 256, overlap=32, PKTIDX=16),
        guppi(array[2048:], 8, 256, overlap=32, PKTIDX=32),
    ]
    for _ in windows(torchpulsar.open(raw), array, 20):
        pass
    with pytest.raises(ValueError, match="missing"):
        torchpulsar.open(raw[::2])
    assert torchpulsar.open(raw[::2], gaps=True).gaps() == [(1056, 2048)]
    sample = 2 * 16 * 2
    psrdada = [
        dada(array[:1000], 8, OBS_OVERLAP=100 * sample),
        dada(array[900:], 8, OBS_OVERLAP=100 * sample, OBS_OFFSET=900 * sample),
    ]
    for _ in windows(torchpulsar.open(psrdada), array, 20):
        pass
    codes = numbers((64 * 40, 2, 1, 1), 2)
    frames = vdif(codes, 2, 64, 10, edv=0)
    cut = len(frames) // 40 * 23
    same(torchpulsar.open([frames[:cut], frames[cut:]])[...], codes[..., 0])


def test_blocks(tmp_path):
    array = numbers((3000, 1, 32), 8)
    file = torchpulsar.open(split(tmp_path, array, 8, [0, 1100]))
    blocks = file.blocks(1000, overlap=100)
    assert len(blocks) == 4
    starts = []
    for start, block in blocks:
        same(block, array[start : start + 1000])
        starts.append(start)
    assert starts == [0, 900, 1800, 2700] and len(blocks) == 0
    found = [(start, len(block)) for start, block in file.blocks(700, start=5, stop=1405, scaled=True)]
    assert found == [(5, 700), (705, 700)]
    # The end of a block is not a block again.
    assert [start for start, _ in file.blocks(1050, overlap=75)] == [0, 975, 1950]
    assert list(file.blocks(10, start=3000)) == []
    with pytest.raises(ValueError):
        file.blocks(100, overlap=100)
