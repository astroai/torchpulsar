import copy
import math
import pickle

import numpy as np
import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

import torchpulsar
from files import DEVICES, filterbank, numbers
from torchpulsar import ops

FREQUENCIES = torch.linspace(1500, 1200, 32, dtype=torch.float64)
STEP = 1e-3

# These tensors are small, and several tests can run at the same time.
torch.set_num_threads(1)


def pulses(dm, samples=2000, start=300.0, width=4.0, frequencies=FREQUENCIES, dtype=torch.float64):
    """A pulse that comes later in the lower channels."""
    late = ops.delays(dm, frequencies) / STEP
    time = torch.arange(samples, dtype=torch.float64)[:, None]
    return torch.exp(-0.5 * ((time - start - late) / width) ** 2).to(dtype)


def test_delays():
    found = ops.delays([0.0, 100.0], [1500.0, 1400.0])
    assert found.dtype == torch.float64 and found.shape == (2, 2)
    assert found[1, 1].item() == pytest.approx(100 / 2.41e-4 * (1400**-2 - 1500**-2), rel=1e-12)
    assert (found[0] == 0).all() and found[1, 0] == 0
    assert ops.delays(100, [1500.0], math.inf).item() == pytest.approx(100 / 2.41e-4 / 1500**2)
    assert ops.overlap([0.0, 100.0], [1500.0, 1400.0], 1e-3) == math.ceil(found.max().item() * 1e3) + 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["nearest", "linear", "fourier"])
def test_a_pulse_is_straight_again(method, device):
    x = pulses(80.0, dtype=torch.float32).to(device)
    flat = ops.dedisperse(x, 80.0, FREQUENCIES, STEP, method=method)
    assert flat.shape == x.shape and flat.device.type == device
    wanted = pulses(0.0, dtype=torch.float32).to(device)
    assert (flat - wanted).abs().max() < {"nearest": 0.1, "linear": 0.01, "fourier": 1e-5}[method]
    # Each window can have its own, and other axes can be between.
    batch = torch.stack([x, x]).unsqueeze(2).repeat(1, 1, 3, 1)
    both = ops.dedisperse(batch, torch.tensor([80.0, 0.0]), FREQUENCIES, STEP, time=1, method=method)
    assert torch.allclose(both[0, :, 1], flat, atol=1e-6) and torch.allclose(both[1], batch[1], atol=1e-6)


def test_whole_samples():
    x = torch.randn(500, 2, 32)
    shift = (ops.delays(200.0, FREQUENCIES) / STEP).round().long()
    flat = ops.dedisperse(x, 200.0, FREQUENCIES, STEP)
    for channel, late in enumerate(shift.tolist()):
        assert torch.equal(flat[: 500 - late, :, channel], x[late:, :, channel])
        assert (flat[500 - late :, :, channel] == 0).all()
    assert torch.equal(ops.dedisperse(x, 200.0, FREQUENCIES, STEP, length=50), flat[:50])
    # Whole numbers of a file become floats, and voltages stay complex.
    codes = torch.randint(0, 4, (100, 1, 32), dtype=torch.uint8)
    assert ops.dedisperse(codes, 0, FREQUENCIES, STEP).dtype == torch.float32
    voltages = torch.randn(100, 32, dtype=torch.complex64)
    for method in ("nearest", "linear", "fourier"):
        found = ops.dedisperse(voltages, 30.0, FREQUENCIES, STEP, method=method)
        parts = ops.dedisperse(torch.view_as_real(voltages).transpose(1, 2), 30.0, FREQUENCIES, STEP, method=method)
        assert torch.allclose(found, torch.view_as_complex(parts.transpose(1, 2).contiguous()), atol=1e-5)


def test_gradients_find_the_dispersion_measure():
    x = pulses(80.0, samples=900, width=20)
    dm = torch.tensor(75.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([dm], line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        profile = ops.dedisperse(x, dm, FREQUENCIES, STEP, method="fourier").sum(-1)
        value = -(profile**2).sum()
        value.backward()
        return value

    optimizer.step(loss)
    assert dm.item() == pytest.approx(80.0, abs=1e-3)


@pytest.mark.parametrize("method", ["nearest", "linear", "fourier"])
def test_the_gradients_of_dedispersion(method):
    x = torch.randn(2, 20, 2, 3, dtype=torch.float64, requires_grad=True)
    dm = torch.tensor([3.3, 8.7], dtype=torch.float64, requires_grad=method != "nearest")
    frequencies = torch.linspace(1500, 1200, 3, dtype=torch.float64)
    assert gradcheck(lambda x, dm: ops.dedisperse(x, dm, frequencies, STEP, time=1, method=method), (x, dm))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("highest", [300.0, -300.0])
def test_many_dispersion_measures(device, highest):
    x = torch.randn(3000, 2, 32, device=device)
    dms = torch.linspace(highest / 100, highest, 40)
    for reference in (None, 1350.0):
        search = ops.DMTransform(dms, FREQUENCIES, STEP, reference=reference)
        found = search(x)
        assert found.shape == (3000, 2, 40) and found.device.type == device and "40 dispersion" in repr(search)
        for i, dm in enumerate(dms):
            one = ops.dedisperse(x, dm, FREQUENCIES, STEP, reference=reference).sum(-1)
            assert torch.allclose(found[..., i], one, atol=1e-4)
        # The path for other devices gives the same as the one for the memory of this computer.
        other = search._add(x.movedim(0, -1), 3000).movedim(-1, 0)
        assert torch.allclose(other, found, atol=1e-4)
        assert torch.allclose(search(x, 100), found[:100], atol=1e-4)
    for again in (pickle.loads(pickle.dumps(search)), copy.deepcopy(search)):
        assert torch.equal(again(x), found)


def test_dispersion_measures_of_both_signs():
    x = torch.randn(700, 32)
    dms = torch.linspace(-200, 200, 31)
    search = ops.DMTransform(dms, FREQUENCIES.flip(0), STEP)
    wanted = torch.stack([ops.dedisperse(x, dm, FREQUENCIES.flip(0), STEP).sum(-1) for dm in dms], -1)
    assert torch.allclose(search(x), wanted, atol=1e-4)
    assert torch.allclose(search(x.double()).float(), wanted, atol=1e-4)


@pytest.mark.parametrize("dms", [[0.0, 5.0, 6.0, 40.0], [-20.0, 0.0, 30.0]])
def test_the_gradients_of_many_dispersion_measures(dms):
    frequencies = torch.linspace(1500, 1200, 7, dtype=torch.float64)
    search = ops.DMTransform(dms, frequencies, STEP)
    x = torch.randn(12, 2, 7, dtype=torch.float64, requires_grad=True)
    assert gradcheck(search, (x,)) and gradgradcheck(search, (x,))
    # With 32 bits, another program does it. The two directions of a linear function have the same products.
    x = torch.randn(9000, 7, requires_grad=True)
    y = torch.randn(9000, len(dms))
    (search(x) * y).sum().backward()
    assert (search(x).double() * y).sum().item() == pytest.approx((x * x.grad).double().sum().item(), abs=0.05)
    slow = torch.autograd.grad((search(x.double()) * y).sum(), x)[0]
    assert torch.allclose(x.grad, slow, atol=1e-4)


def test_what_does_not_fit_is_refused():
    x = torch.randn(100, 32)
    with pytest.raises(ValueError, match="channels"):
        ops.dedisperse(x, 1.0, FREQUENCIES[:5], STEP)
    with pytest.raises(ValueError, match="channels"):
        ops.DMTransform([1.0], FREQUENCIES[:5], STEP)(x)
    with pytest.raises(ValueError, match="method"):
        ops.dedisperse(x, 1.0, FREQUENCIES, STEP, method="best")
    with pytest.raises(ValueError, match="phase"):
        ops.fold(x, torch.zeros(7), 8)
    with pytest.raises(ValueError, match="parts"):
        ops.fold(x, torch.zeros(100), 8, parts=101)


def test_voltages_get_their_dispersion_back():
    """A tone within a channel comes as late as its own frequency says, and not as late as the middle."""
    samples, step, middle, dm = 1 << 14, 1e-6, 600.0, 20.0
    time = torch.arange(samples, dtype=torch.float64) * step
    for is_inverted in (False, True):
        for offset in (-0.3, 0.25):
            sky = middle + offset
            late = (
                (dm * ops.DISPERSION * (sky**-2 - middle**-2)).item()
                if isinstance(sky, torch.Tensor)
                else (dm * ops.DISPERSION * (sky**-2 - middle**-2))
            )
            tone = -offset if is_inverted else offset
            envelope = torch.exp(-0.5 * ((time - 8e-3 - late) / 3e-4) ** 2)
            x = torch.polar(envelope, 2 * math.pi * tone * 1e6 * time)[:, None]
            y = ops.dedisperse_voltages(x, dm, [middle], step, is_inverted=is_inverted)
            power = y[:, 0].abs() ** 2
            center = (power * time).sum() / power.sum()
            assert abs(late) > 1e-4 and center.item() == pytest.approx(8e-3, abs=2e-6)
    x = torch.randn(16, 2, 3, dtype=torch.complex128, requires_grad=True)
    dm = torch.tensor(1e-2, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda x, dm: ops.dedisperse_voltages(x, dm, [600.0, 601.0, 602.0], step), (x, dm))
    with pytest.raises(TypeError):
        ops.dedisperse_voltages(torch.randn(10, 1), 1.0, [600.0], step)


def test_stokes():
    x, y = torch.randn(2, 100, 4, dtype=torch.complex64).unbind(0)
    i, q, u, v = ops.stokes(torch.stack([x, y], 1)).unbind(1)
    # Voltages of a single wave have all of their power polarized.
    assert torch.allclose(i**2, q**2 + u**2 + v**2, rtol=1e-4)
    assert torch.allclose(u, 2 * (x.conj() * y).real, atol=1e-5) and torch.allclose(
        q, x.abs() ** 2 - y.abs() ** 2, atol=1e-5
    )
    # The same wave with circular receivers.
    left, right = (x + 1j * y) / 2**0.5, (x - 1j * y) / 2**0.5
    other = ops.stokes(torch.stack([left, right], 1), is_circular=True)
    assert torch.allclose(other[:, 0], i, rtol=1e-4) and torch.allclose(other[:, 3].abs(), v.abs(), atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_fold(device, method):
    time = torch.arange(20000, dtype=torch.float64) * STEP
    phase = ops.phases(time, [7.123, -1e-3], 0.25)
    assert phase[-1].item() == pytest.approx(0.25 + 7.123 * 19.999 - 0.5e-3 * 19.999**2)
    signal = (2 * math.pi * phase).cos().float()[:, None, None].repeat(1, 2, 3).to(device)
    sums, counts = ops.fold(signal, phase, 32, parts=4, method=method)
    assert sums.shape == counts.shape == (4, 2, 3, 32) and counts.sum().item() == pytest.approx(20000 * 6, rel=1e-4)
    wanted = (2 * math.pi * torch.arange(32) / 32).cos()
    assert (sums / counts - wanted.to(device)).abs().max() < 0.05
    # Channels can have their own phases, and weights.
    weights = torch.tensor([1.0, 0.0, 2.0], device=device)
    late = ops.delays(50.0, [1500.0, 1400.0, 1300.0])
    phase = ops.phases(time[:, None] - late, [7.123])
    signal = (2 * math.pi * phase).cos().float()[:, None].to(device)
    sums, counts = ops.fold(signal, phase, 32, method=method, weights=weights)
    assert (counts[0, 0, 1] == 0).all() and torch.allclose(counts[0, 0, 2], 2 * counts[0, 0, 2] / 2)
    assert ((sums / counts)[0, 0, [0, 2]] - wanted.to(device)).abs().max() < 0.05


def test_the_gradients_of_folding():
    x = torch.randn(50, 2, 3, dtype=torch.float64, requires_grad=True)
    spin = torch.tensor([3.0, 0.1], dtype=torch.float64, requires_grad=True)
    time = torch.arange(50, dtype=torch.float64) * 0.0137
    assert gradcheck(lambda x, spin: ops.fold(x, ops.phases(time, spin), 8, parts=2, method="linear"), (x, spin))
    assert gradcheck(lambda x: ops.fold(x, ops.phases(time, [3.0]), 8), (x,))


def test_downsample():
    x = torch.arange(24.0).reshape(12, 2)
    assert torch.equal(ops.downsample(x, 5)[:, 0], torch.tensor([4.0, 14.0]))
    assert torch.equal(ops.downsample(x, 2, dim=-1)[:, 0], x.mean(1))
    weights = torch.tensor([1.0, 0, 1, 0, 0, 0] * 2)[:, None]
    assert torch.equal(ops.downsample(x, 3, weights=weights)[:, 0], torch.tensor([2.0, 0, 14, 0]))
    x = torch.randn(9, 3, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda x: ops.downsample(x, 2), (x,))


def test_bad_channels():
    torch.manual_seed(0)
    x = torch.randn(4096, 256) * (1 + torch.linspace(0, 3, 256))
    bad = [17, 100, 101, 200]
    x[:, bad] *= 4
    x[::200, 50] += 30
    mean, variance, skewness, kurtosis = ops.moments(x)
    assert torch.allclose(variance, x.var(0, correction=0)) and torch.allclose(mean, x.mean(0), atol=1e-6)
    assert kurtosis[0].abs() < 0.3 and skewness[0].abs() < 0.2
    # The noise of the others grows along the band, so only neighbours say which ones are bad.
    mask = ops.outliers(variance.sqrt(), 5, neighbours=8)
    assert mask.nonzero().flatten().tolist() == sorted([50, *bad]) or mask.nonzero().flatten().tolist() == bad
    assert ops.outliers(kurtosis, 8).nonzero().flatten().tolist() == [50]
    # Several rows at once.
    both = ops.outliers(torch.stack([variance.sqrt(), variance.sqrt().flip(0)]), 5, neighbours=8)
    assert torch.equal(both[0], mask) and torch.equal(both[1], mask.flip(0))


def test_boxcars():
    x = torch.randn(1000, 3)
    x[400:416] += 3
    found = ops.boxcars(x, [1, 4, 16, 64])
    assert found.shape == (1000, 3, 4)
    assert torch.allclose(found[7, :, 2], x[7:23].sum(0) / 4, atol=1e-4) and (found[985:, :, 2] == 0).all()
    assert (found[..., 2].argmax(0) - 400).abs().max() <= 1 and found[400, :, 2].min() > found[..., 3].max() * 0.9
    assert (ops.boxcars(x, [2000]) == 0).all()


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_quantize(bits):
    x = torch.randn(20000, 2, 5) * 7 + torch.arange(5) * 100
    codes, scale, offset = ops.quantize(x, bits)
    assert codes.dtype == torch.uint8 and codes.max() <= 2**bits - 1
    assert bits == 8 or (codes.max() == 2**bits - 1 and codes.min() == 0)
    assert scale.shape == offset.shape == (2, 5)
    loss = (codes * scale + offset - x).std().item() / 7
    others, scales, offsets = ops.quantize(x, bits, signed=True)
    assert others.dtype == torch.int8 and (others.int() + 2 ** (bits - 1) == codes).all()
    assert torch.allclose(others * scales + offsets, codes * scale + offset, atol=1e-3)
    # Channels without any signal come back as they are.
    codes, scale, offset = ops.quantize(torch.full((9, 1), 3.0), bits)
    assert (codes * scale + offset == 3).all()
    # The best that equal steps can do for noise.
    assert loss < {1: 0.61, 2: 0.35, 4: 0.11, 8: 0.015}[bits]


def test_quantize_folded_pulses():
    x = torch.randn(4, 2, 8, 256) * torch.logspace(-3, 3, 8)[:, None]
    codes, scale, offset = ops.quantize(x, 16, sigmas=None, dim=-1, signed=True)
    assert codes.dtype == torch.int16 and scale.shape == offset.shape == (4, 2, 8)
    assert (codes.amin(-1) == -(2**15)).all() and (codes.amax(-1) == 2**15 - 1).all()
    assert ((codes * scale[..., None] + offset[..., None] - x).abs() <= 0.51 * scale[..., None]).all()
    assert ops.quantize(x, 16)[0].dtype == torch.uint16
    with pytest.raises(ValueError, match="8 bits, or 16"):
        ops.quantize(x, 12)


def test_a_search_from_a_file(tmp_path):
    """The whole way: a weak pulse in a file, found in blocks."""
    torch.manual_seed(1)
    x = torch.randn(20000, 1, 32) * 10 + 128
    x += pulses(150.0, samples=20000, start=12345, width=3)[:, None] * 25
    (tmp_path / "a.fil").write_bytes(filterbank(x.round().clamp(0, 255).byte().numpy(), 8, foff=-300 / 31))
    file = torchpulsar.open(tmp_path / "a.fil")
    dms = torch.linspace(0, 300, 61)
    behind = ops.overlap(dms, file.frequencies, file.step)
    search = ops.DMTransform(dms, file.frequencies, file.step)
    best = []
    for start, block in file.blocks(6000, overlap=behind + 8, scaled=True):
        normal = (block - block.mean(0)) / block.std(0) / 32**0.5
        strength = ops.boxcars(search(normal), [8])[: len(block) - behind - 8, 0, :, 0]
        value, place = strength.flatten().max(0)
        sample, dm = divmod(place.item(), len(dms))
        best.append((value.item(), start + sample, dms[dm].item()))
    value, sample, dm = max(best)
    assert value > 15 and abs(sample - 12341) <= 2 and abs(dm - 150) <= 5


def test_the_same_as_sigpyproc(tmp_path):
    readers = pytest.importorskip("sigpyproc.readers")
    array = numbers((20000, 1, 64), 8)
    path = tmp_path / "a.fil"
    path.write_bytes(filterbank(array, 8, foff=-4.0, data_type=1, telescope_id=0, machine_id=0, tstart=59000.0))
    other, file = readers.FilReader(str(path)), torchpulsar.open(path)
    x, frequencies = file.read(scaled=True), file.frequencies
    more = {"constant": 4.148808e3}
    block = other.read_block(0, 20000)
    behind = ops.overlap(100.0, frequencies, file.step, **more)
    whole = slice(0, 20000 - behind)
    flat = ops.dedisperse(x, 100.0, frequencies, file.step, **more)
    assert np.array_equal(flat[whole, 0].T, block.dedisperse(100.0).data[:, whole])
    transform = block.dmt_transform(50.0, 33)
    search = ops.DMTransform(transform.dms, frequencies, file.step, **more)
    assert np.allclose(search(x)[whole, 0].T, transform.data[:, whole], rtol=1e-5)
    period = 0.0371
    cube = other.fold(period, 100.0, nbins=16, nints=8, nbands=64)
    # It counts the subintegrations by all samples, and folds only the complete ones.
    phase = ops.phases(torch.arange(20000, dtype=torch.float64) * file.step, [1 / period])
    weights = (torch.arange(20000) < 20000 - int(search._delays.max()))[:, None, None].float()
    sums, counts = ops.fold(flat, phase, 16, parts=8, weights=weights)
    assert np.allclose((sums / counts)[:, 0], cube.data, rtol=0.02)
    assert np.allclose(ops.moments(x)[1][0], block.data.var(1), rtol=1e-4)
