"""Filterbank files of Breakthrough Listen."""

import pickle

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch
from astropy.io import fits

import torchpulsar
from files import breakthrough, filterbank, numbers, psrfits, same, windows

KINDS = [("u1", 8, False), ("i1", 8, True), ("u2", 16, False), ("i2", 16, True), ("f4", 32, False)]


@pytest.mark.parametrize("name, bits, signed", KINDS)
@pytest.mark.parametrize(
    "polarizations, chunks, codec",
    [(1, True, "bitshuffle"), (2, (64, 1, 30), "bitshuffle"), (4, (7, 2, 104), "gzip"), (1, None, None)],
)
def test_windows(tmp_path, name, bits, signed, polarizations, chunks, codec):
    array = numbers((1001, polarizations, 104), bits, signed=signed)
    data = breakthrough(tmp_path / "a.h5", array, chunks=chunks, codec=codec, tstart=59000.25)
    for file in (torchpulsar.open(tmp_path / "a.h5"), torchpulsar.open(data)):
        assert (file.format, file.bits, file.dtype, file.shape) == ("hdf5", bits, np.dtype(name).name, array.shape)
        assert (file.step, file.start, file.header["source_name"]) == (1e-3, (59000, 21600.0), "J0000+0000")
        assert file.header["src_raj"] == 12.5 and file.header["nchans"] == 104 and file.gaps() == []
        assert np.allclose(file.frequencies, 1500 - 0.5 * np.arange(104))
        for index in windows(file, array, 30):
            same(file.read(index, scaled=True), array[index].astype("f4"))
        starts = [[5, 0], [900, 40], [0, 3], [5, 0]]
        same(
            file.crops([[t, 0, c] for t, c in starts], (100, 1, 64)),
            np.stack([array[t : t + 100, :1, c : c + 64] for t, c in starts]),
        )
        same(pickle.loads(pickle.dumps(file))[7], array[7])


def test_other_numbers(tmp_path):
    for dtype in ("f2", ">f4", ">i2", "f8"):
        array = numbers((100, 1, 16), 16, signed=True).astype(dtype)
        breakthrough(tmp_path / "a.h5", array, codec=None)
        file = torchpulsar.open(tmp_path / "a.h5")
        same(file[...], array.astype(np.dtype(dtype).newbyteorder("=")))
        same(file.read(scaled=True), array.astype("f4"))


def test_several_files(tmp_path):
    array = numbers((3000, 1, 32), 8) | 1
    paths = [tmp_path / f"{i}.h5" for i in range(3)]
    for path, start in zip(paths, (0, 1000, 2000)):
        breakthrough(path, array[start : start + 1000], tstart=59000.25 + start * 1e-3 / 86400)
    file = torchpulsar.open(paths[::-1])
    for _ in windows(file, array):
        pass
    same(file.crops([990, 0, 1990], (20,)), np.stack([array[t : t + 20] for t in (990, 0, 1990)]))
    # Other formats have the same samples.
    paths[1] = tmp_path / "1.fil"
    paths[1].write_bytes(filterbank(array[1000:2000], 8, tstart=59000.25 + 1 / 86400))
    same(torchpulsar.open(paths)[...], array)
    array[1000:2000] = 0
    file = torchpulsar.open([paths[0], paths[2]], gaps=True)
    same(file[...], array)
    assert file.gaps() == [(1000, 2000)]


def test_a_file_that_goes_on(tmp_path):
    array = numbers((300, 1, 64), 8)
    path = tmp_path / "a.h5"
    breakthrough(path, array[:200])
    file = torchpulsar.open(path)
    same(file[...], array[:200])
    breakthrough(tmp_path / "b.h5", array)
    (tmp_path / "b.h5").replace(path)
    same(file[150:], array[150:200])
    same(torchpulsar.open(path)[...], array)
    breakthrough(path, array[:, :, :32])
    with pytest.raises((ValueError, OSError), match="another recording"):
        file[0]


def test_channels(tmp_path):
    array = numbers((3, 1, 64), 8)
    descending = np.arange(1500, 1468, -0.5)
    for foff, frequencies in [(-0.5, descending), (0.5, np.arange(1500, 1532, 0.5))]:
        breakthrough(tmp_path / "a.h5", array, foff=foff)
        file = torchpulsar.open(tmp_path / "a.h5")
        random = np.random.default_rng(5)
        ends = [(1480, 1490), (1490.2, 1490.4), (1510, 1510), (0, 9e9), (-np.inf, np.inf), (1600, 1700), (1500, 1400)]
        for low, high in ends + [tuple(random.integers(2920, 3080, 2) / 2) for _ in range(200)]:
            wanted = np.flatnonzero((frequencies >= low) & (frequencies <= high))
            found = file.channels(low, high)
            assert np.array_equal(np.arange(64)[found], wanted), (low, high)
            same(file[:, :, found], array[:, :, wanted])
    # A list of frequencies can have any order.
    psrfits(tmp_path / "a.fits", array, 8, 1)
    with fits.open(tmp_path / "a.fits", mode="update") as file:
        file["SUBINT"].data["DAT_FREQ"] = [*range(1, 33), *range(33, 1, -1)]
    file = torchpulsar.open(tmp_path / "a.fits")
    assert file.channels(40, 50) == slice(0, 0, 1) and file.channels(30, 50) == slice(29, 36, 1)
    with pytest.raises(ValueError, match="not next to each other"):
        file.channels(4, 6)
    breakthrough(tmp_path / "a.h5", array, foff=None)
    file = torchpulsar.open(tmp_path / "a.h5")
    assert len(file.frequencies) == 0
    with pytest.raises(ValueError, match="does not say which frequencies"):
        file.channels(4, 6)


def test_very_many_channels(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file.attrs["CLASS"] = np.bytes_("FILTERBANK")
        data = file.create_dataset("data", (16, 1, 1 << 30), "f4", chunks=(1, 1, 1 << 20), **hdf5plugin.Bitshuffle())
        data.attrs.update({"fch1": 11000.0, "foff": -2.7939677238464355e-06, "tsamp": 18.25})
        data[3, 0, 700_000_000:700_000_010] = np.arange(10)
    file = torchpulsar.open(tmp_path / "a.h5")
    middle = 11000 - 700_000_004 * 2.7939677238464355e-06
    found = file.channels(middle - 1e-6, middle + 1e-6)
    assert found == slice(700_000_004, 700_000_005, 1)
    assert file[3, 0, found].tolist() == [4.0]


def test_what_is_refused(tmp_path):
    array = numbers((10, 1, 16), 8)
    path = tmp_path / "a.h5"

    def changed(change):
        breakthrough(path, array)
        with h5py.File(path, "a") as file:
            change(file)
        return path

    def replace(file, **more):
        del file["data"]
        file.create_dataset("data", **more)

    for change, error, text in [
        (lambda file: file.attrs.pop("CLASS"), NotImplementedError, "torchhdf5 reads"),
        (lambda file: file.attrs.update(CLASS="OTHER"), NotImplementedError, "torchhdf5 reads"),
        (lambda file: file.pop("data"), ValueError, "no dataset"),
        (lambda file: replace(file, data=array[0]), ValueError, "other axes"),
        (lambda file: replace(file, data=array + 1j), NotImplementedError, "complex"),
        (lambda file: replace(file, data=array > 1), NotImplementedError, "bool"),
        (lambda file: replace(file, data=array.astype("S3")), NotImplementedError, "no plain numbers"),
        (lambda file: replace(file, data=array[:, :, :0]), ValueError, "number of channels"),
    ]:
        with pytest.raises((error, OSError), match=text):
            torchpulsar.open(changed(change))
    file = torchpulsar.open(breakthrough(path, array))
    with pytest.raises(ValueError, match="no table"):
        file.column("DAT_WTS")
    # Attributes that are no single values are not a part of the header.
    file = torchpulsar.open(changed(lambda file: file["data"].attrs.update(list=[1, 2], empty=h5py.Empty("f4"))))
    assert not {"list", "empty", "DIMENSION_LABELS"} & file.header.keys()


def test_damaged_files_raise_errors(tmp_path):
    array = numbers((64, 2, 16), 8)
    data = breakthrough(tmp_path / "a.h5", array, chunks=(16, 1, 16))
    random = np.random.default_rng(4)
    seen = set()
    for i in range(3000):
        wrong = bytearray(data)
        if i % 3 == 0:
            wrong = wrong[: random.integers(len(wrong))]
        else:
            wrong[random.integers(len(data) if i % 3 == 1 else 2048)] = random.integers(256)
        try:
            file = torchpulsar.open(bytes(wrong))
            file.read((slice(0, 5), 0, slice(0, 10)), scaled=True)
            seen.add("read")
        except (ValueError, OSError, NotImplementedError, MemoryError):
            seen.add("refused")
    assert seen == {"read", "refused"}


@pytest.mark.parametrize("name, bits, signed", KINDS)
def test_h5py_reads_what_was_written(tmp_path, name, bits, signed):
    array = numbers((5000, 2, 300), bits, signed=signed)
    path = tmp_path / "a.h5"
    header = {"source_name": "Voyager1", "src_raj": 17.25, "telescope_id": 6, "real": True, "signed": 1}
    settings = {"step": 1e-3, "start": (59000, 21600.0), "frequencies": (1500 - 0.5 * np.arange(300)).tolist()}
    with torchpulsar.create(path, header=header, **settings) as writer:
        for part in np.split(array, [1, 5, 4001]):
            writer.write(part)
    with h5py.File(path) as file:
        assert dict(file.attrs) == {"CLASS": "FILTERBANK", "VERSION": "1.0"}
        assert np.array_equal(file["data"][:], array) and file["data"].dtype == name
        assert [axis.label for axis in file["data"].dims] == ["time", "feed_id", "frequency"]
        wanted = {"nchans": 300, "nifs": 2, "nbits": bits, "tsamp": 1e-3, "tstart": 59000.25, "fch1": 1500.0}
        wanted |= {"foff": -0.5, "source_name": "Voyager1", "src_raj": 17.25, "telescope_id": 6, "real": True}
        found = dict(file["data"].attrs)
        assert {name: found[name] for name in wanted} == wanted and "signed" not in found
        assert np.prod(file["data"].chunks) * array.itemsize <= 1 << 20
    # Many channels are in several chunks.
    wide = numbers((3, 1, 100_000), bits, signed=signed)
    torchpulsar.write(path, wide, step=1.0, block=2, overwrite=True)
    with h5py.File(path) as file:
        assert file["data"].chunks == (2, 1, 50_000) and np.array_equal(file["data"][:], wide)
    same(torchpulsar.open(path)[...], wide)


def test_to_sigproc_and_back(tmp_path):
    array = numbers((1000, 1, 64), 8)
    # 17:10:03.984 and -00:10:58.8, as numbers of SIGPROC.
    more = {"src_raj": 171003.984, "src_dej": -1058.8, "tstart": 59000.25, "telescope_id": 6, "az_start": 1.5}
    (tmp_path / "a.fil").write_bytes(filterbank(array, 8, **more))
    first = torchpulsar.open(tmp_path / "a.fil")
    torchpulsar.write(tmp_path / "a.h5", first[...], like=first)
    second = torchpulsar.open(tmp_path / "a.h5")
    assert second.header["src_raj"] == pytest.approx(17 + 10 / 60 + 3.984 / 3600, abs=1e-12)
    assert second.header["src_dej"] == pytest.approx(-(10 / 60 + 58.8 / 3600), abs=1e-12)
    torchpulsar.write(tmp_path / "b.fil", second[...], like=second, header={"rawdatafile": "x"})
    third = torchpulsar.open(tmp_path / "b.fil")
    assert third.header == pytest.approx(first.header | {"rawdatafile": "x", "machine_id": 0, "data_type": 1})
    same(third[...], array)
    # Some programs write text, and names that SIGPROC does not have.
    breakthrough(tmp_path / "b.h5", array, src_raj="17h10m03.984s", src_dej="-00:10:58.8", other=5)
    file = torchpulsar.open(tmp_path / "b.h5")
    torchpulsar.write(tmp_path / "c.fil", file[...], like=file)
    header = torchpulsar.open(tmp_path / "c.fil").header
    assert (header["src_raj"], header["src_dej"]) == pytest.approx((171003.984, -1058.8)) and "other" not in header


def test_what_cannot_be_written(tmp_path):
    x = torch.zeros(10, 1, 8, dtype=torch.uint8)
    for more, data, error, text in [
        ({"bits": 4}, x, NotImplementedError, "4 bits"),
        ({}, x[..., None].expand(-1, -1, -1, 2), NotImplementedError, "not for voltages"),
        ({"frequencies": [1.0, 2, 4, 5, 6, 7, 8, 9]}, x, NotImplementedError, "as far from each other"),
        ({"header": {"x" * 70_000: 1}}, x, ValueError, "64 KB"),
    ]:
        with pytest.raises(error, match=text):
            torchpulsar.write(tmp_path / "a.h5", data, step=1.0, **more)
        assert not list(tmp_path.iterdir()), more


def test_the_same_as_blimpy(tmp_path):
    blimpy = pytest.importorskip("blimpy")
    array = numbers((256, 1, 1000), 32)
    torchpulsar.write(
        tmp_path / "a.h5",
        array,
        step=0.25,
        start=59000.25,
        frequencies=(1500 - 0.5 * np.arange(1000)).tolist(),
        header={"source_name": "Voyager1", "src_raj": 17.25, "src_dej": 12.5},
    )
    other = blimpy.Waterfall(str(tmp_path / "a.h5"))
    assert np.array_equal(other.data, array) and other.header["src_raj"].hour == 17.25
    other.write_to_hdf5(str(tmp_path / "b.h5"))
    file = torchpulsar.open(tmp_path / "b.h5")
    same(file[...], array)
    assert file.header == torchpulsar.open(tmp_path / "a.h5").header
    part = blimpy.Waterfall(str(tmp_path / "b.h5"), f_start=1200.25, f_stop=1300.25, t_start=10, t_stop=20)
    same(file[10:20, :, file.channels(1200.25, 1300.25)], part.data)
