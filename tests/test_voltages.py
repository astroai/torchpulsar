import pickle

import baseband.data as samples
import numpy as np
import pytest

import torchpulsar
from files import dada, guppi, mark4, mark5b, numbers, pack, same, vdif, windows

TWO_BITS = np.array([3.335875, 1, -1, -3.335875], "f4")
LEVELS = {
    1: np.array([-1, 1], "f4"),
    2: np.array([-3.316505, -1, 1, 3.316505], "f4"),
    4: (np.arange(16, dtype="f4") - 8) / np.float32(2.95),
    8: (np.arange(256, dtype="f4") - 127.5) / np.float32(35.5),
}


def voltages(shape, bits, seed=0):
    """Whole numbers with a sign, of which each one with few bits has a byte."""
    array = numbers(shape, bits, seed, signed=bits != 32)
    return array.astype("i1") if bits < 8 else array


def as_complex(array):
    array = array.astype("f4")
    return array[..., 0] + 1j * array[..., 1] if array.shape[-1] == 2 else array[..., 0]


def check(file, array, scaled, count=40):
    for _ in windows(file, array, count):
        pass
    random = np.random.default_rng(5)
    same(file.read(scaled=True), scaled)
    for _ in range(count):
        start, stop = sorted(random.integers(0, len(array) + 1, 2).tolist())
        index = (slice(start, stop, int(random.choice([1, 1, 3]))), slice(None), int(random.integers(array.shape[2])))
        same(file.read(index, scaled=True), scaled[index])
    starts = random.integers(0, len(array) - 50, 9).tolist()
    same(file.crops(starts, (50,)), np.stack([array[t : t + 50] for t in starts]))


@pytest.mark.parametrize("bits", [2, 4, 8, 16])
@pytest.mark.parametrize("polarizations", [1, 2])
@pytest.mark.parametrize("direct, by_time", [(False, False), (True, False), (False, True)])
def test_guppi(tmp_path, bits, polarizations, direct, by_time):
    array = (
        voltages((8 * 256 + 32, polarizations, 16, 2), bits) if bits > 2 else numbers((2080, polarizations, 16, 2), 2)
    )
    more = {"PKTFMT": "SIMPLE"} if by_time else {}
    for overlap in (0, 32):
        whole = array[: 8 * 256 + overlap]
        data = guppi(whole, bits, 256, overlap=overlap, direct=direct, by_time=by_time, **more)
        (tmp_path / "a.raw").write_bytes(data)
        file = torchpulsar.open(tmp_path / "a.raw")
        assert (file.shape, file.bits, file.dtype, file.gaps()) == (whole.shape, bits, array.dtype.name, [])
        assert file.step == 1e-5 and file.start == (59000, 86390.25) and file.header["BACKEND"] == "GUPPI"
        assert np.allclose(file.frequencies, 1430 - 4 * np.arange(16))
        check(file, whole, as_complex(TWO_BITS[whole] if bits == 2 else whole))
        # The last block of a recording that was stopped.
        assert len(torchpulsar.open(data[:-1])) == 7 * 256 + overlap


@pytest.mark.parametrize("bits", [2, 8])
def test_blocks_of_guppi_that_were_lost(bits):
    array = numbers((8 * 256, 2, 16, 2), bits, signed=bits > 2)
    file = torchpulsar.open(guppi(array, bits, 256, lost=(2, 3, 5), PKTIDX=400))
    assert file.gaps() == [(512, 1024), (1280, 1536)]
    # The packets before this file say when it began.
    assert file.start == pytest.approx((59000, 86390.25 + 100 * 256 * 1e-5))
    scaled = as_complex(TWO_BITS[array] if bits == 2 else array)
    scaled[512:1024] = scaled[1280:1536] = 0
    same(file.read(scaled=True), scaled)
    same(file.read((slice(500, 1500, 7), 1), scaled=True), scaled[500:1500:7, 1])
    same(file[1024:1280], array[1024:1280])
    if bits == 2:
        # No number of two bits stands for nothing.
        with pytest.raises(NotImplementedError, match="lost"):
            file[500:600]
    else:
        same(file[500:600, 0, 0, 0], np.where(np.arange(500, 600) < 512, array[500:600, 0, 0, 0], 0).astype("i1"))
    # With an overlap, a block still has the beginning of the one behind it.
    array = numbers((4 * 256 + 32, 1, 16, 2), 8, signed=True)
    assert torchpulsar.open(guppi(array, 8, 256, overlap=32, lost=(1,))).gaps() == [(288, 512)]


def test_packets_of_guppi_with_more_bits(tmp_path):
    """Breakthrough Listen makes 2 bits of the 8 that came. The numbers of the packets stay."""
    array = numbers((8 * 256, 2, 16, 2), 2)
    more = {"packets": 16, "PKTSIZE": 1024, "NPKT": 16, "PKTIDX": 5 * 16}
    file = torchpulsar.open(guppi(array, 2, 256, **more))
    assert file.gaps() == [] and file.start == pytest.approx((59000, 86390.25 + 5 * 256 * 1e-5))
    same(file[:], array)
    assert torchpulsar.open(guppi(array, 2, 256, lost=(4,), **more)).gaps() == [(1024, 1280)]
    # A new file has a packet for each block, whatever the other one had.
    torchpulsar.write(tmp_path / "new.raw", file[:], like=file, block=256)
    new = torchpulsar.open(tmp_path / "new.raw")
    assert new.gaps() == [] and new.start == pytest.approx(file.start) and "NPKT" not in new.header


def test_the_first_number_of_two_bits_is_in_the_lowest_ones(tmp_path):
    """Only then the satellites of GPS and Inmarsat are at their frequencies in the files of Breakthrough Listen."""
    codes = np.arange(4, dtype="u1").reshape(1, 2, 1, 2).repeat(256, 0)
    data = guppi(codes, 2, 256)
    assert data.endswith(b"\xe4" * 256)
    same(torchpulsar.open(data)[:], codes)
    torchpulsar.write(tmp_path / "a.raw", codes, bits=2, step=1e-6, start=59000.0)
    assert (tmp_path / "a.raw").read_bytes().endswith(b"\xe4" * 256)


def test_blocks_of_guppi_without_numbers():
    array = numbers((4 * 256, 1, 16, 2), 8, signed=True)
    data = guppi(array, 8, 256)
    same(torchpulsar.open(data.replace(b"PKTIDX  ", b"OTHER   "))[...], array)
    with pytest.raises(OSError, match="packets"):
        torchpulsar.open(guppi(array, 8, 256) + guppi(array, 8, 256))
    with pytest.raises(NotImplementedError, match="shapes"):
        torchpulsar.open(guppi(array, 8, 256) + guppi(array, 8, 128))


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("order", [None, "TFP", "TPF"])
def test_dada(tmp_path, bits, parts, order):
    array = voltages((3000, 2, 16, parts), bits)
    (tmp_path / "a.dada").write_bytes(dada(array, bits, order, OBS_OFFSET=2_000_000 * 32 * parts * bits // 8))
    file = torchpulsar.open(tmp_path / "a.dada")
    array = array if parts == 2 else array[..., 0]
    assert (file.shape, file.bits, file.dtype) == (array.shape, bits, array.dtype.name)
    assert file.step == 0.5e-6 and file.start == (58909, 0.5) and file.header["NCHAN"] == 16
    assert np.allclose(file.frequencies, 1415 - 2 * np.arange(16))
    check(file, array, as_complex(array) if parts == 2 else array.astype("f4"))


def test_heaps_of_meerkat():
    array = voltages((8 * 256, 2, 64, 2), 8)
    check(torchpulsar.open(dada(array, 8, INSTRUMENT="MKBF")), array, as_complex(array))
    assert len(torchpulsar.open(dada(array, 8, INSTRUMENT="MKBF")[:-1])) == 7 * 256


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("threads, channels", [(1, 1), (2, 16), (8, 1)])
def test_vdif(tmp_path, bits, parts, threads, channels):
    count = 640
    array = numbers((count * 25, threads, channels, parts), bits)
    names = [7, 3, 5, 1, 2, 0, 9, 4][:threads]
    data = vdif(array, bits, count, 10, threads=names, edv=1 if bits == 2 else 0, legacy=bits == 8)
    (tmp_path / "a.vdif").write_bytes(data)
    file = torchpulsar.open(tmp_path / "a.vdif")
    # The axis has the threads by their numbers.
    array = array[:, np.argsort(names)]
    array = array if parts == 2 else array[..., 0]
    assert (file.shape, file.bits, file.dtype, file.gaps()) == (array.shape, bits, "uint8", [])
    assert file.step == pytest.approx(1 / 6400) and file.start == (58849, 100.0)
    assert file.header["station"] == "AB" and file.header["complex_data"] == (parts == 2)
    scaled = LEVELS[bits][array]
    check(file, array, scaled[..., 0] + 1j * scaled[..., 1] if parts == 2 else scaled, 20)


def test_frames_of_vdif_that_were_lost_or_late():
    array = numbers((64 * 1000, 4, 1, 1), 2)
    random = np.random.default_rng(0)
    lost = {(int(i), int(j)) for i, j in random.integers(1, 1000, (300, 2)) for j in [j % 4]} | {
        (700, j) for j in range(4)
    }
    invalid = {(30, 1), (999, 2)}

    def order(count):
        # Some come up to 20 places too early or too late, but not across the first ones.
        return [0, 1, 2, 3, *(4 + np.argsort(np.arange(count - 4) + random.uniform(0, 20, count - 4))).tolist()]

    file = torchpulsar.open(vdif(array, 2, 64, 100, lost=lost, invalid=invalid, order=order))
    scaled = LEVELS[2][array[..., 0]]
    for place, thread in lost | invalid:
        scaled[place * 64 : place * 64 + 64, thread] = 0
    scaled = scaled[: len(file)]
    assert file.step == pytest.approx(1 / 6400)
    same(file.read(scaled=True), scaled)
    for start in random.integers(0, len(file) - 500, 30).tolist():
        same(file.read((slice(start, start + 500, 3), slice(1, 4)), scaled=True), scaled[start : start + 500 : 3, 1:])
    gaps = np.zeros(len(file) + 64, bool)
    for start, stop in file.gaps():
        assert not gaps[start:stop].any()
        gaps[start:stop] = True
    assert np.array_equal(gaps[: len(file)], (scaled == 0).any((1, 2)))
    with pytest.raises(NotImplementedError, match="lost"):
        file[700 * 64]


def check_scaled(file, scaled, count=40):
    """Random windows of a file of which some samples are lost."""
    same(file.read(scaled=True), scaled)
    random = np.random.default_rng(6)
    for _ in range(count):
        index = []
        for length in scaled.shape:
            start, stop = sorted(random.integers(0, length + 1, 2).tolist())
            step = slice(start, stop, int(random.choice([1, 1, 2, 5, 70001])))
            index.append(step if random.random() < 0.8 else int(random.integers(length)))
        same(file.read(tuple(index), scaled=True), scaled[tuple(index)])
    starts = random.integers(0, len(scaled) - 700, 9).tolist()
    same(file.crops(starts, (700,), scaled=True), np.stack([scaled[t : t + 700] for t in starts]))


@pytest.mark.parametrize("bits, channels", [(1, 1), (1, 32), (2, 1), (2, 4), (2, 16)])
def test_mark5b(tmp_path, bits, channels):
    samples = 80000 // (channels * bits)
    array = numbers((samples * 9, 1, channels), bits)
    # The date goes from the day 999 to 0, and the file begins within a frame.
    data = mark5b(array, bits, 4, date=(999, 86399), before=b"\xed\xde\xad\xab" * 700 + b"x")
    (tmp_path / "a.m5b").write_bytes(data)
    file = torchpulsar.open(tmp_path / "a.m5b", channels=channels, bits=bits, near=58700)
    assert (file.format, file.shape, file.bits, file.gaps()) == ("mark5b", array.shape, bits, [])
    assert file.step == pytest.approx(1 / (4 * samples)) and file.start == (58999, 86399.0)
    assert file.header["jday"] == 999 and file.header["seconds"] == 86399
    levels = LEVELS[2][[0, 2, 1, 3]] if bits == 2 else LEVELS[1][::-1]
    check(file, array, levels[array], 10)
    again = pickle.loads(pickle.dumps(file))
    assert again.start == file.start and again.shape == file.shape
    # Without a date, nobody knows the thousands of days.
    assert torchpulsar.open(tmp_path / "a.m5b", channels=channels, bits=bits).start is None


def test_frames_of_mark5b_that_were_lost():
    array = numbers((5000 * 60, 1, 8), 2)
    file = torchpulsar.open(mark5b(array, 2, 25, lost=(3, 4, 40), invalid=(20,)), channels=8, near=57000)
    assert file.gaps() == [(15000, 25000), (100000, 105000), (200000, 205000)]
    scaled = LEVELS[2][[0, 2, 1, 3]][array]
    for start, stop in file.gaps():
        scaled[start:stop] = 0
    check_scaled(file, scaled)
    # Two files are one recording. The first one is too short to know how long a sample is.
    data = [mark5b(array[:100000], 2, 25), mark5b(array[100000:], 2, 25, first=20)]
    file = torchpulsar.open(data[::-1], channels=8, step=8e-6, near=57000)
    same(file[:], array)
    assert file.start == (56821, 86399.0) and torchpulsar.open(data, channels=8, step=8e-6).start is None


@pytest.mark.parametrize("tracks", [16, 32, 64])
@pytest.mark.parametrize("fan", [1, 2, 4])
@pytest.mark.parametrize("bits", [1, 2])
def test_mark4(tmp_path, tracks, fan, bits):
    channels = tracks // fan // bits
    if channels > 32:
        pytest.skip("a header has 16 converters with two sidebands")
    array = numbers((20000 * fan * 3, 1, channels), bits)
    for order in (None, np.random.default_rng(7).permutation(tracks)):
        if order is not None and tracks == 16:
            continue
        data = mark4(array, tracks, fan, bits, order=order, noise=1)
        (tmp_path / "a.m4").write_bytes(data[-12345:] + data + data[:10000])
        file = torchpulsar.open(tmp_path / "a.m4", near=55000)
        assert (file.format, file.shape, file.bits) == ("mark4", array.shape, bits)
        assert file.step == pytest.approx(1 / (400 * 20000 * fan)) and file.start == (55196, 86399.0)
        assert file.header["fanout"] == fan and file.header["ntrack"] == tracks
        assert file.header["converters"].split()[:2] == ["0U", "0L"][:channels]
        scaled = LEVELS[2][array] if bits == 2 else LEVELS[1][::-1][array]
        scaled = scaled.reshape(3, -1, 1, channels).copy()
        # The headers are in the place of these.
        scaled[:, : 160 * fan] = 0
        scaled = scaled.reshape(array.shape)
        assert file.gaps() == [(i * 20000 * fan, i * 20000 * fan + 160 * fan) for i in range(3)]
        check_scaled(file, scaled, 20)
        same(file[160 * fan : 20000 * fan], array[160 * fan : 20000 * fan])
        with pytest.raises(NotImplementedError, match="lost"):
            file[:20000]


def test_frames_of_mark4_that_were_lost():
    array = numbers((80000 * 9, 1, 2), 2)
    # A second of the new year begins within it, and a new decade.
    data = mark4(array, 16, 4, 2, lost=(2, 6), invalid=(4,), date=(9, 365, 86399.9875))
    file = torchpulsar.open(data, near=58700)
    assert file.start == (58848, pytest.approx(86399.9875)) and len(file) == len(array)
    scaled = LEVELS[2][array].reshape(9, -1, 1, 2)
    scaled[:, :640] = scaled[[2, 4, 6]] = 0
    assert file.gaps()[2:4] == [(160000, 240640), (320000, 400640)]
    check_scaled(file, scaled.reshape(array.shape))
    assert torchpulsar.open(data).start is None


def test_what_a_file_does_not_say_itself():
    array = numbers((40000, 1, 1), 2)
    data = mark5b(array, 2, 8)
    with pytest.raises(ValueError, match="channels="):
        torchpulsar.open(data)
    for wrong in ({"channels": 3}, {"channels": 64}, {"channels": 1, "bits": 4}, {"channels": 0}):
        with pytest.raises(ValueError, match="cannot have"):
            torchpulsar.open(data, **wrong)
    # One frame is much less than a second.
    assert torchpulsar.open(data, channels=1).step is None
    assert torchpulsar.open(data, channels=1, step=1e-6).step == 1e-6
    for step in (1.1e-6, 1.0, 0.0, -1e-6, float("nan")):
        with pytest.raises(ValueError, match="whole number of frames"):
            torchpulsar.open(data, channels=1, step=step)
    with pytest.raises(ValueError, match="near"):
        torchpulsar.open(data, channels=1, near=2014.5e7)
    # What a file says itself is true.
    data = vdif(numbers((640, 1, 4, 1), 2), 2, 64, 5)
    assert torchpulsar.open(data, channels=4, bits=2, step=1 / 320, near=59000).start == (58849, 100.0)
    for wrong in ({"channels": 2}, {"bits": 1}):
        with pytest.raises(ValueError, match="the file has"):
            torchpulsar.open(data, **wrong)


def test_mark5b_in_vdif():
    """These frames have other levels than others of VDIF."""
    array = numbers((5000 * 6, 1, 8, 1), 2)
    file = torchpulsar.open(vdif(array, 2, 5000, 2, edv=0xAB))
    same(file.read(scaled=True), LEVELS[2][[0, 2, 1, 3]][array[..., 0]])
    assert file.step == 1e-4


def test_frames_of_vdif_that_come_twice():
    array = numbers((64 * 50, 2, 1, 1), 2)
    size = 32 + 64 // 4
    data = vdif(array, 2, 64, 100)
    # The frame 40 of the first thread has the header of another one, with other numbers behind it. So one is missing,
    # and another one is there twice. The one in its own place counts, whatever is read.
    for other, is_valid in [(38, True), (42, True), (60, True), (42, False)]:
        header = bytearray(data[other * size :][:32])
        if not is_valid:
            header[3] |= 1 << 7
        file = torchpulsar.open(data[: 40 * size] + bytes(header) + data[40 * size + 32 :])
        scaled = LEVELS[2][array[..., 0]]
        scaled[20 * 64 : 21 * 64, 0] = 0
        same(file.read(scaled=True), scaled)
        for start in range(18 * 64, 32 * 64, 32):
            same(file.read(slice(start, start + 70), scaled=True), scaled[start : start + 70])
        assert file.gaps() == [(20 * 64, 21 * 64)]


def test_what_is_refused():
    array = numbers((640, 2, 1, 1), 2)
    good = vdif(array, 2, 64, 5)
    with pytest.raises(NotImplementedError, match="clocks"):
        torchpulsar.open(
            vdif(array[:, :1], 2, 64, 5, edv=1) + vdif(array[:, 1:], 2, 64, 5, threads=[1], edv=1, seconds=900)
        )
    damaged = bytearray(good)
    damaged[48 * 7 + 10] ^= 1
    with pytest.raises(OSError, match="frame 7"):
        torchpulsar.open(bytes(damaged))[...]
    voltage = voltages((512, 1, 4, 2), 8)
    for wrong in (guppi(voltage, 8, 512, NPOL=3), guppi(voltage, 8, 512, NBITS=32), dada(voltage, 8, NBIT=7)):
        with pytest.raises(NotImplementedError):
            torchpulsar.open(wrong)
    for wrong in (
        guppi(voltage, 8, 512, OVERLAP=512),
        guppi(voltage, 8, 512, OBSNCHAN=0),
        dada(voltage, 8, HDR_SIZE=10**9),
    ):
        with pytest.raises(OSError):
            torchpulsar.open(wrong)
    with pytest.raises(NotImplementedError, match="order"):
        torchpulsar.open(dada(numbers((8, 2, 4, 1), 8), 8, "FTP"))


@pytest.mark.parametrize("kind", ["guppi", "dada", "vdif", "mark5b", "mark4"])
def test_damaged_files_raise_errors(kind):
    """Whatever the bytes are, there are numbers or an error, and no panic and no endless memory."""
    voltage = voltages((512, 2, 4, 2), 8)
    good = {
        "guppi": guppi(voltage, 8, 64, overlap=0),
        "dada": dada(voltage, 8),
        "vdif": vdif(numbers((640, 2, 4, 2), 2), 2, 64, 5),
        "mark5b": mark5b(numbers((10000, 1, 16), 2), 2, 2),
        "mark4": mark4(numbers((80000, 1, 4), 2), 16, 2, 2),
    }[kind]
    random = np.random.default_rng(4)
    outcomes = set()
    for _ in range(1500):
        data = bytearray(good)
        for _ in range(random.integers(1, 4)):
            # Mostly the first headers.
            data[random.integers(min(len(data), int(random.choice([100, 1500, 100_000]))))] = random.integers(256)
        if random.random() < 0.2:
            del data[random.integers(len(data)) :]
        try:
            file = torchpulsar.open(bytes(data), "numpy", channels=16 if kind == "mark5b" else None)
            file.gaps()
            for index in (0, -1, slice(0, 3), slice(-3, None), slice(0, None, 5003)):
                file.read(index, scaled=True)
            outcomes.add("numbers")
        except (OSError, ValueError, NotImplementedError, IndexError, MemoryError) as error:
            assert "panic" not in str(error)
            outcomes.add(type(error).__name__)
    assert "numbers" in outcomes and "OSError" in outcomes


@pytest.mark.parametrize(
    "name", ["MARK4", "MARK4_16TRACK", "MARK4_32TRACK", "MARK4_32TRACK_FANOUT2", "MARK4_64TRACK_FANOUT2_FT", "MARK5B"]
)
def test_the_marks_of_baseband(name):
    from astropy import units
    from astropy.time import Time
    from baseband import mark4, mark5b

    path = getattr(samples, f"SAMPLE_{name}")
    near = Time("2014-06-13") if name == "MARK5B" else Time("2015-01-01")
    more = {"nchan": 8, "sample_rate": 32 * units.MHz} if name == "MARK5B" else {}
    with (mark5b if more else mark4).open(path, "rs", squeeze=False, ref_time=near, **more) as other:
        wanted, start, rate = other.read(), other.start_time, other.sample_rate.to_value(units.Hz)
    file = torchpulsar.open(path, near=near.mjd, **({"channels": 8, "step": 1 / rate} if more else {}))
    same(file.read(scaled=True)[:, 0], wanted.reshape(len(file), -1))
    day, seconds = file.start
    assert day == int(start.mjd) and seconds == pytest.approx((start.mjd - day) * 86400, abs=2e-6)
    assert file.step == pytest.approx(1 / rate)


NAMES = ["PUPPI", "DADA", "MEERKAT_DADA", "VDIF", "MWA_VDIF", "AROCHIME_VDIF", "BPS1_VDIF"]


@pytest.mark.parametrize("name", NAMES)
def test_the_samples_of_baseband(name):
    from astropy import units
    from baseband import dada, guppi, vdif

    path = getattr(samples, f"SAMPLE_{name}")
    package = guppi if name == "PUPPI" else dada if "DADA" in name else vdif
    # These are too short to know it.
    more = {"sample_rate": 1 * units.MHz} if name in NAMES[4:] else {}
    with package.open(path, "rs", squeeze=False, **more) as other:
        wanted = other.read()
        start = other.start_time
    file = torchpulsar.open(path)
    found = file.read(scaled=True).numpy()
    if name == "PUPPI":
        # Blocks of this sample were cut, so that 64 samples of an overlap are not the same in both. The later ones
        # are taken here, and those of the earlier block there.
        sample = np.arange(len(wanted))
        keep = (sample % 960 >= 64) | (sample < 64) | (sample >= 3840)
        assert keep.mean() > 0.9
        found, wanted = found[keep], wanted[keep]
    same(found, wanted)
    if not more:
        day, seconds = file.start
        assert day == int(start.mjd) and seconds == pytest.approx((start.mjd - day) * 86400, abs=2e-6)
        assert file.step == pytest.approx(1 / other.sample_rate.to_value(units.Hz))


def test_only_the_wanted_bytes_are_read(tmp_path):
    """One channel of a raw file is in one place of each block."""
    array = voltages((2 * 65536, 2, 64, 2), 8)
    (tmp_path / "a.raw").write_bytes(guppi(array, 8, 65536))
    file = torchpulsar.open(tmp_path / "a.raw")
    same(file[:, :, 33], array[:, :, 33])
    same(file.read((slice(60000, 70000), 1), scaled=True), as_complex(array)[60000:70000, 1])
    assert pack(array[:1], 8, "big") == array[:1].tobytes()
