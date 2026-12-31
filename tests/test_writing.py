import warnings

import numpy as np
import pytest
import torch
from astropy.io import fits

import torchpulsar
from files import filterbank, numbers, psrfits, same
from torchpulsar import ops

STEP = 64e-6
START = (59123, 43210.25)


def frequencies(channels):
    return (1500 - 0.5 * np.arange(channels)).tolist()


def known(channels):
    return {"step": STEP, "start": START, "frequencies": frequencies(channels)}


def has_all(file, array):
    same(file[...], array)
    assert file.step == pytest.approx(STEP, rel=1e-12) and file.frequencies == pytest.approx(frequencies(file.shape[2]))
    assert file.start[0] == START[0] and file.start[1] == pytest.approx(START[1], abs=2e-6)


CASES = [
    *[("fil", bits, False, 1, shape) for bits in (1, 2, 4, 8, 16, 32) for shape in [(1, 32), (2, 16)]],
    *[("fil", bits, True, 1, (1, 32)) for bits in (8, 16)],
    *[("sf", bits, False, 1, shape) for bits in (1, 2, 4, 8, 32) for shape in [(1, 32), (4, 16)]],
    *[("sf", bits, True, 1, (2, 32)) for bits in (8, 16)],
    *[("raw", bits, True, 2, shape) for bits in (4, 8, 16) for shape in [(1, 32), (2, 5)]],
    ("raw", 2, False, 2, (2, 6)),
    *[("dada", bits, True, parts, shape) for bits in (8, 16) for parts in (1, 2) for shape in [(1, 1), (2, 32)]],
    *[("dada", 32, False, parts, (2, 32)) for parts in (1, 2)],
]


@pytest.mark.parametrize("ending, bits, signed, parts, shape", CASES)
def test_what_was_written_is_read_again(tmp_path, ending, bits, signed, parts, shape):
    array = numbers((5000, *shape, parts), bits, signed=signed)
    array = array if parts == 2 else array[..., 0]
    tensor, path = torch.from_numpy(array), tmp_path / f"a.{ending}"
    torchpulsar.write(
        path, tensor, bits=bits, header={"SRC_NAME" if ending != "fil" else "source_name": "X"}, **known(shape[1])
    )
    file = torchpulsar.open(path)
    has_all(file, array)
    assert file.bits == bits and "X" in file.header.values()
    # Some at a time, and from memory that is not contiguous.
    with torchpulsar.create(tmp_path / f"b.{ending}", bits=bits, block=1000, **known(shape[1])) as writer:
        for start, stop in [(0, 1), (1, 999), (999, 999), (999, 3001), (3001, 5000)]:
            writer.write(tensor[start:stop].flip(2).flip(2) if start % 2 else tensor.mT.contiguous().mT[start:stop])
        assert not (tmp_path / f"b.{ending}").exists()
    has_all(torchpulsar.open(tmp_path / f"b.{ending}"), array)
    # Like another file, only the numbers are needed.
    torchpulsar.write(tmp_path / f"c.{ending}", file[...].numpy(), like=file)
    copy = torchpulsar.open(tmp_path / f"c.{ending}")
    has_all(copy, array)
    assert (copy.header, copy.subint_header, copy.bits) == (file.header, file.subint_header, bits)
    assert sorted(path.name for path in tmp_path.iterdir()) == [f"{name}.{ending}" for name in "abc"]


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("shape", [(1, 1), (2, 8), (3, 1)])
def test_vdif(tmp_path, bits, parts, shape):
    """Its frames have to begin with each second, and with the first sample."""
    array = numbers((80000, *shape, parts), bits)
    array = array if parts == 2 else array[..., 0]
    known = {"step": 1 / 64000, "start": (59214, 86399.5), "bits": bits}
    path = tmp_path / "a.vdif"
    torchpulsar.write(path, array, header={"station": "GB"}, **known)
    with torchpulsar.create(tmp_path / "b.vdif", block=640, header={"station": 7}, **known) as writer:
        for start, stop in [(0, 1), (1, 639), (639, 5000), (5000, 80000)]:
            writer.write(array[start:stop])
    for name, block in (("a", None), ("b", 640)):
        file = torchpulsar.open(tmp_path / f"{name}.vdif")
        same(file[...], array)
        assert (file.bits, file.start, file.gaps()) == (bits, (59214, 86399.5), [])
        assert file.step == pytest.approx(1 / 64000) and file.header["station"] == ("GB" if name == "a" else 7)
        frame = file.header["frame_length"] - 32
        assert frame * 8 // bits // shape[1] // parts == block if block else frame <= 8192
    file = torchpulsar.open(path)
    torchpulsar.write(tmp_path / "c.vdif", file[...], like=file)
    assert (tmp_path / "c.vdif").read_bytes() == path.read_bytes()
    from baseband import vdif

    with vdif.open(path, "rs", squeeze=False) as other:
        assert np.array_equal(other.read(), file.read(scaled=True).numpy())
        assert other.start_time.mjd == pytest.approx(59214 + 86399.5 / 86400, abs=1e-10)
        assert other.sample_rate.to_value("Hz") == 64000


def test_vdif_without_a_known_width(tmp_path):
    """Nobody can say 15625 samples in kHz, so the frames of the first second tell."""
    array = numbers((40000, 1, 8), 8)
    torchpulsar.write(tmp_path / "a.vdif", array, step=64e-6, start=(58849, 0.0))
    file = torchpulsar.open(tmp_path / "a.vdif")
    assert file.step == 64e-6 and file.header["edv"] == 0 and file.start == (58849, 0.0)
    same(file[...], array)
    for more, text in [
        ({"start": None}, "start="),
        ({"start": (58849, 1e-5)}, "begin"),
        ({"start": (58849, 64e-6 * 7), "block": 1250}, "begin"),
        ({"step": 4.096e-5}, "begin"),
        ({"bits": 4, "block": 5}, "words"),
        ({"block": 15625 * 2}, "begin"),
        ({"header": {"station": "ABC"}}, "station"),
        ({"header": {"more": 1}}, "more"),
        ({"block": 3125, "start": (58849, 0.0)}, "last block"),
    ]:
        with pytest.raises(ValueError, match=text):
            torchpulsar.write(tmp_path / "b.vdif", array[:39000], **{"step": 64e-6, "start": (58849, 0.0), **more})
    for x, more in [(array[..., :3], {}), (array, {"start": (40000, 0.0)}), (array, {"start": (70000, 0.0)})]:
        with pytest.raises(NotImplementedError):
            torchpulsar.write(tmp_path / "b.vdif", x, **{"step": 64e-6, "start": (58849, 0.0), **more})
    assert [path.name for path in tmp_path.iterdir()] == ["a.vdif"]
    # A date in a single number is less exact than a sample, but there is only one frame that can be meant.
    torchpulsar.write(tmp_path / "b.vdif", array, step=1e-6, start=59000.25, block=8)
    assert torchpulsar.open(tmp_path / "b.vdif").start == (59000, 21600.0)


def test_complex_numbers(tmp_path):
    x = torch.randn(100, 2, 8, dtype=torch.complex64)
    torchpulsar.write(tmp_path / "a.dada", x, **known(8))
    assert torch.equal(torchpulsar.open(tmp_path / "a.dada").read(scaled=True), x)
    codes, scale, offset = ops.quantize(torch.view_as_real(x), 8, signed=True)
    torchpulsar.write(tmp_path / "a.raw", codes, **known(8))
    found = torchpulsar.open(tmp_path / "a.raw")[...]
    assert (found * scale + offset - torch.view_as_real(x)).abs().max() < 0.1


def test_scales_of_psrfits(tmp_path):
    x = torch.randn(1050, 2, 16) * torch.arange(1.0, 17) + 100
    weights = (torch.arange(16) % 3 > 0).double()
    with torchpulsar.create(tmp_path / "a.sf", block=100, bits=4, **known(16)) as writer:
        for part in x.split(100):
            codes, scale, offset = ops.quantize(part, 4)
            writer.write(codes, scale=scale, offset=offset, weights=weights)
    file = torchpulsar.open(tmp_path / "a.sf")
    # The last row has only 50 samples.
    assert file.shape == x.shape and file.column("DATA").shape[0] == 11
    assert (file.read(scaled=True) - x).std() / x.std() < 0.2
    assert torch.equal(file.read(1040, weighted=True), file.read(1040, scaled=True) * weights.float())
    # All samples of a row have the same scales.
    with pytest.raises(ValueError, match="a row of PSRFITS has 100 samples"):
        with torchpulsar.create(tmp_path / "b.sf", block=100, **known(16)) as writer:
            writer.write(codes, scale=scale)
            writer.write(codes, scale=scale * 2)
    assert not (tmp_path / "b.sf").exists()


def test_presto(tmp_path):
    data = torch.randn(5000, 1, 1)
    path, more = tmp_path / "a_DM56.70.dat", {"DM": 56.7, "object": "B0329+54", "RA": "03:32:59.4", "bary": 1}
    channels = np.arange(1500, 1400, -0.5)
    with torchpulsar.create(path, step=STEP, start=START, frequencies=channels, header=more) as writer:
        for part in data.split(1000):
            writer.write(part)
        assert not path.exists() and not path.with_suffix(".inf").exists()
    # Either of the two names stands for both.
    for name in (path, str(path.with_suffix(".inf")), [path]):
        file = torchpulsar.open(name)
        same(file[...], data.numpy())
        assert file.step == STEP and file.start[0] == START[0] and file.start[1] == pytest.approx(START[1], abs=1e-9)
        assert file.frequencies.tolist() == [1450.25]
    assert more.items() <= file.header.items() and file.header["numchan"] == 200 and file.header["lofreq"] == 1400.5
    # From another one, or from a search.
    torchpulsar.write(tmp_path / "b.dat", file[:100], like=file)
    assert torchpulsar.open(tmp_path / "b.dat").header == {**file.header, "basenm": "b", "N": 100}
    torchpulsar.write(tmp_path / "b.dat", file[:100], like=file, frequencies=channels[:50], overwrite=True)
    other = torchpulsar.open(tmp_path / "b.dat").header
    assert (other["numchan"], other["lofreq"], other["BW"], other["chan_width"]) == (50, 1475.5, 25, 0.5)
    (tmp_path / "a.fil").write_bytes(filterbank(numbers((64, 1, 8), 8), 8, src_raj=-1234.5678, tstart=59000.5))
    search = torchpulsar.open(tmp_path / "a.fil")
    torchpulsar.write(tmp_path / "c.dat", search[:].float().mean(2, keepdim=True), like=search)
    made = torchpulsar.open(tmp_path / "c.dat")
    assert made.start == (59000, 43200.0) and made.frequencies == pytest.approx([search.frequencies.tolist()[3] - 0.25])
    assert (made.header["RA"], made.header["object"]) == ("-00:12:34.5678", "J0000+0000")
    with pytest.raises(OSError, match="exists"):
        torchpulsar.write(path, data, step=STEP)


def test_presto_as_sigpyproc_does(tmp_path):
    series = pytest.importorskip("sigpyproc.timeseries")
    data = torch.randn(1000, 1, 1)
    torchpulsar.write(tmp_path / "a.dat", data, **known(16), header={"DM": 12.5, "RA": "01:02:03", "DEC": "-04:05:06"})
    other = series.TimeSeries.from_dat(tmp_path / "a.dat")
    same(other.data, data.numpy().ravel())
    assert (other.header.tsamp, other.header.dm) == (STEP, 12.5)
    assert other.header.tstart == pytest.approx(START[0] + START[1] / 86400, abs=1e-10)
    (tmp_path / "other").mkdir()
    other.to_dat(str(tmp_path / "other" / "b"))
    file = torchpulsar.open(tmp_path / "other" / "b.dat")
    same(file[...], data.numpy())
    assert file.header["DM"] == 12.5 and file.start[1] == pytest.approx(START[1], abs=1e-5)


def test_like_a_file_of_another_format(tmp_path):
    array = numbers((4096, 1, 32), 2)
    (tmp_path / "a.fil").write_bytes(filterbank(array, 2, tstart=59000.5))
    file = torchpulsar.open(tmp_path / "a.fil")
    torchpulsar.write(tmp_path / "a.sf", file[...], like=file)
    other = torchpulsar.open(tmp_path / "a.sf")
    same(other[...], array)
    assert (other.bits, other.step, other.start, other.frequencies) == (
        2,
        file.step,
        (59000, 43200.0),
        file.frequencies,
    )
    # Half of the channels, and numbers that do not fit into two bits.
    part = (file[...].int() * 100).to(torch.int16)[:, :, :16]
    torchpulsar.write(
        tmp_path / "b.fil", part, like=file, frequencies=file.frequencies[:16], header={"source_name": "Y"}
    )
    other = torchpulsar.open(tmp_path / "b.fil")
    same(other[...], part.numpy())
    assert (other.bits, other.header["source_name"], other.header["src_raj"]) == (16, "Y", 1234.5)
    with pytest.raises(ValueError, match="32 frequencies for 16 channels"):
        torchpulsar.write(tmp_path / "c.fil", part, like=file)


def test_the_offset_of_other_numbers(tmp_path):
    array = numbers((64, 1, 16), 8)
    psrfits(tmp_path / "a.sf", array, 8, 4, zero=127.5)
    file = torchpulsar.open(tmp_path / "a.sf")
    with pytest.raises(ValueError, match="ZERO_OFF of 127.5"):
        torchpulsar.write(tmp_path / "b.sf", file[...], like=file)
    with torchpulsar.create(tmp_path / "b.sf", like=file, subint_header={"ZERO_OFF": 127.5}, block=16) as writer:
        for row in range(4):
            part = file[row * 16 : row * 16 + 16]
            writer.write(part, scale=file.column("DAT_SCL")[row], offset=file.column("DAT_OFFS")[row])
    assert torch.equal(torchpulsar.open(tmp_path / "b.sf").read(scaled=True), file.read(scaled=True))


def test_what_does_not_fit_is_refused(tmp_path):
    path, x = tmp_path / "a.fil", torch.zeros(10, 1, 8, dtype=torch.uint8)
    settings = known(8)
    for more, data, error, text in [
        ({"bits": 2}, x + 4, ValueError, "does not fit into 2 bits"),
        ({"bits": 3}, x, NotImplementedError, "3 bits"),
        ({}, x.double(), NotImplementedError, "float64"),
        ({"bits": 8}, x.float(), NotImplementedError, "ops.quantize"),
        ({}, x[0], ValueError, "samples, polarizations and channels"),
        ({}, x[:0], ValueError, "no samples"),
        ({}, x[..., None].expand(-1, -1, -1, 2), NotImplementedError, "not for voltages"),
        ({"bits": 1}, x[..., :3], NotImplementedError, "whole byte"),
        ({"frequencies": [1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]}, x, NotImplementedError, "as far from each other"),
        ({"step": 0}, x, ValueError, "step"),
        ({"step": None}, x, ValueError, "step"),
        ({"start": 1e9}, x, ValueError, "Julian"),
        ({"header": {"no_such": 1}}, x, ValueError, "no_such"),
        ({"header": {"source_name": [1]}}, x, TypeError, "source_name"),
        ({"format": "fits2"}, x, ValueError, "format"),
        ({"subint_header": {}}, x, ValueError, "only PSRFITS"),
        ({"format": "mark4"}, x, NotImplementedError, "mark4"),
        ({"format": "psrfits", "frequencies": None}, x, ValueError, "frequencies"),
        ({"format": "psrfits", "header": {"a": 1}}, x, ValueError, "capital"),
        ({"format": "psrfits", "header": {"TELESCOP": "é"}}, x, ValueError, "ASCII"),
        ({"format": "psrfits", "block": 0}, x, ValueError, "0 samples"),
        ({"format": "guppi"}, x, NotImplementedError, "uint8"),
        ({"format": "presto"}, x.float(), NotImplementedError, "a single channel"),
        ({"format": "presto"}, x[..., :1], NotImplementedError, "uint8"),
        ({"format": "presto", "header": {"X": 1}}, x[..., :1].float(), ValueError, "X"),
        ({"format": "presto", "header": {"object": "a=b"}}, x[..., :1].float(), ValueError, "object"),
        ({"format": "dada", "header": {"X": "a\nb"}}, x.to(torch.int8), ValueError, "DADA"),
        ({"format": "dada", "header": {"X": "a" * 5000}}, x.to(torch.int8), ValueError, "4096"),
    ]:
        with pytest.raises(error, match=text):
            torchpulsar.write(path, data, **(settings | more))
        assert not list(tmp_path.iterdir()), more
    with pytest.raises(ValueError, match="only PSRFITS has scales"):
        torchpulsar.write(path, x, scale=torch.ones(8), **settings)
    with pytest.raises(ValueError, match="need 8 numbers"):
        torchpulsar.write(tmp_path / "a.sf", x, scale=torch.ones(9), **settings)
    # A raw file has only complete blocks.
    with pytest.raises(ValueError, match="only 1 of 3 samples"):
        torchpulsar.write(
            tmp_path / "a.raw", x.to(torch.int8)[:, :, :, None].expand(-1, -1, -1, 2), block=3, **settings
        )
    assert not list(tmp_path.iterdir())


def test_a_file_that_was_there_stays(tmp_path):
    path, x = tmp_path / "a.fil", torch.zeros(10, 1, 8, dtype=torch.uint8)
    torchpulsar.write(path, x, **known(8))
    with pytest.raises(OSError, match="exists"):
        torchpulsar.write(path, x + 1, **known(8))
    with pytest.raises(KeyError):
        with torchpulsar.create(path, overwrite=True, **known(8)) as writer:
            writer.write(x + 1)
            # This error is no reason to give up.
            with pytest.raises(ValueError, match="the same type"):
                writer.write(x[:, :, :4])
            raise KeyError
    with pytest.raises(ValueError, match="closed"):
        writer.write(x)
    assert (torchpulsar.open(path)[...] == 0).all()
    torchpulsar.write(path, x + 1, overwrite=True, **known(8))
    assert (torchpulsar.open(path)[...] == 1).all() and [path] == list(tmp_path.iterdir())


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16, 32])
def test_sigpyproc_reads_filterbanks(tmp_path, bits):
    readers = pytest.importorskip("sigpyproc.readers")
    array = numbers((5000, 1, 64), bits)
    torchpulsar.write(tmp_path / "a.fil", array, bits=bits, header={"source_name": "B0329+54"}, **known(64))
    other = readers.FilReader(str(tmp_path / "a.fil"))
    header = other.header
    assert (header.nsamples, header.nchans, header.nbits, header.source) == (5000, 64, bits, "B0329+54")
    assert (header.tsamp, header.fch1, header.foff) == (STEP, 1500.0, -0.5)
    assert header.tstart == pytest.approx(START[0] + START[1] / 86400, abs=1e-10)
    assert np.array_equal(other.read_block(0, 5000).data.T, array[:, 0].astype("f4"))


@pytest.mark.parametrize("bits, polarizations", [(1, 1), (2, 1), (4, 2), (8, 4), (16, 1)])
def test_others_read_psrfits(tmp_path, bits, polarizations):
    readers = pytest.importorskip("sigpyproc.readers")
    x = torch.randn(5000, polarizations, 64) * 9 + 50
    path = tmp_path / "a.sf"
    if bits == 16:
        codes, scale, offset = (x * 100).round().to(torch.int16), torch.full((1, 64), 0.01), torch.zeros(1, 64)
    else:
        codes, scale, offset = ops.quantize(x, bits)
    names = {"TELESCOP": "GBT", "SRC_NAME": "B0329+54", "RA": "03:32:59.4", "DEC": "+54:34:43.6"}
    torchpulsar.write(path, codes, scale=scale, offset=offset, bits=bits, block=512, header=names, **known(64))
    scaled = (codes * scale + offset).numpy()
    with fits.open(path) as file, warnings.catch_warnings():
        warnings.simplefilter("error")
        file.verify("exception")
        header, table = file["SUBINT"].header, file["SUBINT"].data
        assert (file[0].header["TELESCOP"], header["NSTOT"], header["NAXIS2"]) == ("GBT", 5000, 10)
        assert file[0].header["DATE-OBS"] == "2020-10-01T12:00:10.250"
        assert np.array_equal(table["DAT_SCL"][3], scale.numpy().ravel())
        assert np.allclose(table["OFFS_SUB"], (np.arange(10) + 0.5) * 512 * STEP)
        if bits >= 8:
            data = table["DATA"].reshape(-1, polarizations, 64)[:5000]
            assert np.array_equal(data, codes.numpy())
    if polarizations in (1, 4):
        other = readers.PFITSReader(str(path))
        assert (other.header.nsamples, other.header.nchans) == (5000, 64)
        assert other.header.tstart == pytest.approx(START[0] + START[1] / 86400, abs=1e-10)
        found, wanted = other.read_block(0, 5000).data.T, scaled[:, 0]
        if polarizations == 4:
            wanted = scaled[:, 0] + scaled[:, 1]
        if bits == 2:
            # Like dspsr, it takes these for the levels, and not 0 to 3 as PRESTO does.
            wanted = (torch.tensor([-2, -0.5, 0.5, 2])[codes.int()] * scale + offset).numpy()[:, 0]
        assert np.allclose(found, wanted, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("polarizations", [1, 2])
def test_others_read_voltages(tmp_path, polarizations):
    import baseband

    array = numbers((4096, polarizations, 8, 2), 8, signed=True)
    torchpulsar.write(tmp_path / "a.dada", array, header={"TELESCOPE": "GBT"}, **known(8))
    torchpulsar.write(tmp_path / "a.raw", array, block=1024, header={"TELESCOP": "GBT"}, **known(8))
    wanted = array[..., 0] + 1j * array[..., 1].astype("f4")
    names = [("a.dada", "dada"), ("a.raw", "guppi")]
    # It takes an NPOL of 1 for real numbers, which raw files never have.
    for name, format in names[:polarizations]:
        with baseband.open(str(tmp_path / name), "rs", format=format, squeeze=False) as other:
            assert other.start_time.mjd == pytest.approx(START[0] + START[1] / 86400, abs=1e-10)
            assert other.sample_rate.to_value("Hz") == pytest.approx(1 / STEP)
            found = other.read()
            if format == "dada":
                # It does not look at ORDER, which says that polarizations are next to each other.
                found = found.reshape(4096, 8, polarizations).swapaxes(1, 2)
            assert np.array_equal(found, wanted)
    if polarizations == 1:
        return
    guppi = pytest.importorskip("blimpy").GuppiRaw(str(tmp_path / "a.raw"))
    # It uses the same memory for all of them.
    blocks = [guppi.read_next_data_block()[1].copy() for _ in range(4)]
    assert np.array_equal(np.concatenate(blocks, 1).transpose(1, 2, 0), wanted)


def test_long_recordings(tmp_path):
    x = torch.randint(0, 256, (1 << 17, 1, 512), dtype=torch.uint8)
    for ending, data in [
        ("fil", x),
        ("sf", x),
        ("dada", x.to(torch.int8)),
        ("raw", x.to(torch.int8).unflatten(2, (256, 2))),
    ]:
        torchpulsar.write(tmp_path / f"a.{ending}", data, **known(512 if data.ndim == 3 else 256))
        file = torchpulsar.open(tmp_path / f"a.{ending}")
        assert torch.equal(file[...], data)
