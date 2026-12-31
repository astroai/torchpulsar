"""What becomes of a recording: dedispersion, folding, averages, and the search for bad channels, all with PyTorch.

Tensors have their axes as files have them: samples, polarizations and channels, `(time, ..., channel)`. If other axes
are in front of the time, as in the windows of `File.crops`, `time` says which axis it is. Everything works on any
device, and gradients go through it.

>>> import torchpulsar
>>> from torchpulsar import ops
>>> file = torchpulsar.open("search.fil")
>>> data = file.read(slice(0, 65536), scaled=True)
>>> flat = ops.dedisperse(data, 56.7, file.frequencies, file.step)
>>> search = ops.DMTransform(torch.linspace(0, 500, 1000), file.frequencies, file.step)
>>> search(data).shape                        # samples, polarizations, dispersion measures
torch.Size([65536, 1, 1000])
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.autograd import Function

from ._native import Shifts

__all__ = [
    "DISPERSION",
    "DMTransform",
    "boxcars",
    "dedisperse",
    "dedisperse_voltages",
    "delays",
    "downsample",
    "fold",
    "moments",
    "outliers",
    "overlap",
    "phases",
    "quantize",
    "stokes",
]

#: The delay in seconds at 1 MHz for a dispersion measure of 1 pc/cm³. It is the rounded number that TEMPO, PSRCHIVE and
#: PRESTO take. SIGPROC has 4.148808e3.
DISPERSION = 1 / 2.41e-4

Numbers = Tensor | Sequence[float] | float


def _exact(numbers: Numbers, device: torch.device | None = None) -> Tensor:
    """Delays are small differences of large numbers, which need 64 bits. A device without them leaves that to the CPU."""
    if not isinstance(numbers, Tensor):
        numbers = torch.tensor(numbers, dtype=torch.float64)
    device = device or numbers.device
    return numbers.to("cpu" if device.type == "mps" else device, torch.float64)


def _real(x: Tensor) -> Tensor:
    return x if x.is_floating_point() or x.is_complex() else x.float()


def delays(
    dm: Numbers, frequencies: Numbers, reference: float | None = None, *, constant: float = DISPERSION
) -> Tensor:
    """Seconds by which a pulse comes later in each channel than at the frequency `reference`, which is the highest one
    if nothing else is said. Frequencies are in MHz. The channels are the last axis, behind those of `dm`.
    """
    dm = _exact(dm)
    frequencies = _exact(frequencies, dm.device)
    highest = frequencies.amax() if reference is None else reference
    return constant * dm[..., None] * (frequencies**-2 - highest**-2)


def overlap(dm: Numbers, frequencies: Numbers, step: float, *, constant: float = DISPERSION) -> int:
    """So many samples behind a window belong to a pulse that begins in it. `File.blocks` takes it as `overlap`, and
    then all but so many of the dedispersed samples of a block are complete.
    """
    longest = delays(dm, frequencies, constant=constant).detach().abs().amax()
    return math.ceil(longest.item() / step) + 1


def _pick(x: Tensor, index: Tensor, time: int, length: int) -> Tensor:
    """`x` from `index` samples later on for each channel, and 0 where it has none."""
    samples = x.shape[time]
    index = index.to(x.device)
    index = torch.arange(length, device=x.device)[:, None] + index[..., None, :]
    index = index.reshape(*index.shape[:-1], *[1] * (x.ndim - time - 2), index.shape[-1])
    is_outside = (index < 0) | (index >= samples)
    picked = x.gather(time, index.clamp(0, samples - 1).expand(*x.shape[:time], length, *x.shape[time + 1 :]))
    return picked.masked_fill(is_outside, 0)


def dedisperse(
    x: Tensor,
    dm: Numbers,
    frequencies: Numbers,
    step: float,
    *,
    time: int = 0,
    method: str = "nearest",
    reference: float | None = None,
    length: int | None = None,
    constant: float = DISPERSION,
) -> Tensor:
    """Shift each channel so that a pulse with the dispersion measure `dm` is at the same time in all of them.

    `dm` can have one number for each index of the axes in front of the time. The first `length` samples come back, or as
    many as there were, and those that would need others behind the end are 0.

    The method "nearest" takes whole samples. "linear" goes between two of them, and "fourier" gives each frequency its
    phase, as if the samples would repeat. With these two, gradients also go to `dm`.
    """
    x = _real(x)
    time %= x.ndim
    if time == x.ndim - 1:
        raise ValueError("the channels are the last axis, so it cannot be the time")
    length = x.shape[time] if length is None else length
    shift = delays(_exact(dm, x.device), frequencies, reference, constant=constant) / step
    if shift.ndim > 1:
        shift = shift.expand(*x.shape[:time], shift.shape[-1])
    else:
        shift = shift.reshape(*[1] * time, -1)
    if shift.shape[-1] != x.shape[-1]:
        raise ValueError(f"there are {shift.shape[-1]} frequencies for {x.shape[-1]} channels")
    if method == "nearest":
        return _pick(x, shift.detach().round().long(), time, length)
    if method == "linear":
        whole = shift.detach().floor()
        part = (shift - whole).to(x.device, x.real.dtype)
        part = part.reshape(*part.shape[:-1], *[1] * (x.ndim - time - 1), part.shape[-1])
        whole = whole.long()
        return _pick(x, whole, time, length).lerp(_pick(x, whole + 1, time, length), part.to(x.dtype))
    if method != "fourier":
        raise ValueError(f"there is no method {method!r}, but nearest, linear and fourier")
    if x.is_complex():
        parts = torch.stack([x.real, x.imag], -2)
        return torch.complex(*_turn(parts, shift, time, length).unbind(-2))
    return _turn(x, shift, time, length)


def _turn(x: Tensor, shift: Tensor, time: int, length: int) -> Tensor:
    """Real samples from `shift` later on, which can be any number of samples."""
    # The zeros behind the end keep what is shifted out of one side from coming in at the other.
    count = max(x.shape[time], length) + math.ceil(shift.detach().abs().amax().item())
    # Transforms of such lengths are quick.
    unit = 1 << max(count.bit_length() - 5, 0)
    count = min(unit * part for part in (16, 18, 20, 24, 27, 30, 32) if unit * part >= count)
    cycles = torch.fft.rfftfreq(count, device=shift.device, dtype=shift.dtype)
    phase = cycles[:, None] * shift[..., None, :]
    phase = 2 * math.pi * (phase - phase.detach().round())
    phase = phase.reshape(*phase.shape[:-1], *[1] * (x.ndim - time - 2), phase.shape[-1]).to(x.device, x.dtype)
    turned = torch.fft.rfft(x, count, dim=time) * torch.polar(torch.ones_like(phase), phase)
    return torch.fft.irfft(turned, count, dim=time).narrow(time, 0, length)


class _Sums(Function):
    """All sums of shifted channels. This is linear, so its gradient is the same thing in the other direction."""

    @staticmethod
    def forward(ctx, x: Tensor, plan: "DMTransform", length: int, is_back: bool) -> Tensor:
        ctx.others = plan, x.shape[-1], is_back
        if x.device.type == "cpu" and x.dtype == torch.float32:
            return plan._shifts.add(x.contiguous(), length, spread=is_back)
        return plan._spread(x, length) if is_back else plan._add(x, length)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        plan, length, is_back = ctx.others
        return _Sums.apply(gradient, plan, length, not is_back), None, None, None


class DMTransform(torch.nn.Module):
    """The sum of all channels for each of many dispersion measures, `(time, ..., channel)` to `(time, ..., dm)`.

    Each sum is that of `dedisperse(...).sum(-1)` with the method "nearest", but for the last digits. Channels that are
    close to each other are shifted in the same way for many dispersion measures, and their sums are made only once,
    so that this takes a small part of the time.
    """

    def __init__(
        self,
        dms: Numbers,
        frequencies: Numbers,
        step: float,
        *,
        time: int = 0,
        reference: float | None = None,
        constant: float = DISPERSION,
    ):
        super().__init__()
        self.time = time
        self.dms = _exact(dms).detach().cpu().reshape(-1)
        shift = delays(self.dms, _exact(frequencies).detach().cpu(), reference, constant=constant) / step
        self._delays = shift.round().long().contiguous()
        self._shifts = Shifts(self._delays)
        self._plans: dict[torch.device, list] = {}

    def __getstate__(self):
        return self.__dict__ | {"_shifts": None, "_plans": {}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._shifts = Shifts(self._delays)

    def __deepcopy__(self, memo):
        copy = type(self).__new__(type(self))
        copy.__setstate__(self.__getstate__())
        return copy

    def extra_repr(self) -> str:
        return f"{len(self.dms)} dispersion measures, {self._delays.shape[1]} channels, time={self.time}"

    def forward(self, x: Tensor, length: int | None = None) -> Tensor:
        x = _real(x)
        if x.is_complex():
            raise TypeError("the sums are for intensities, and not for voltages")
        time = self.time % x.ndim
        if time == x.ndim - 1 or x.shape[-1] != self._delays.shape[1]:
            raise ValueError(f"the last axis has the {self._delays.shape[1]} channels, and not the time")
        x = x.movedim(time, -1)
        sums = _Sums.apply(x.reshape(-1, *x.shape[-2:]), self, x.shape[-1] if length is None else length, False)
        return sums.reshape(*x.shape[:-2], *sums.shape[-2:]).movedim(-1, time)

    # The same for other devices and types.

    def _plan(self, device: torch.device) -> list:
        """The groups of channels with their rows, as tensors on a device."""
        if device not in self._plans:
            # Here all dispersion measures are done together.
            ((_, groups),) = Shifts(self._delays, len(self._delays)).parts
            self._plans[device] = [
                [torch.tensor(part, device=device) for part in (channels, rows, ends)] + [steps]
                for channels, rows, steps, ends in groups
            ]
        return self._plans[device]

    @property
    def _margin(self) -> int:
        """A row begins with one of its channels. If others can come earlier, it needs more samples than there are."""
        low, high = self._delays.amin().item(), self._delays.amax().item()
        return 0 if low >= 0 else high - low

    def _add(self, x: Tensor, length: int) -> Tensor:
        items, _, samples = x.shape
        margin = self._margin
        out = x.new_zeros(items, len(self._delays), length)
        for channels, rows, ends, steps in self._plan(x.device):
            first = len(channels)
            made = x.new_zeros(items, first + rows.shape[1], samples + 2 * margin)
            made[:, :first, margin : margin + samples] = x[:, channels]
            for one, other, shift in rows.split(steps, 1):
                made[:, first : first + len(one)] = made[:, one]
                _add_later(made[:, first : first + len(one)], made, other, shift)
                first += len(one)
            _add_later(out, made, ends[0], ends[1] + margin)
        return out

    def _spread(self, x: Tensor, samples: int) -> Tensor:
        margin = self._margin
        out = x.new_zeros(len(x), self._delays.shape[1], samples)
        for channels, rows, ends, steps in self._plan(x.device):
            made = x.new_zeros(len(x), len(channels) + rows.shape[1], samples + 2 * margin)
            _spread_later(x, made, ends[0], ends[1] + margin)
            last = made.shape[1]
            for one, other, shift in reversed(rows.split(steps, 1)):
                part = made[:, last - len(one) : last]
                made.index_add_(1, one, part.clone())
                _spread_later(part, made, other, shift)
                last -= len(one)
            out[:, channels] = made[:, : len(channels), margin : margin + samples]
        return out


def _places(rows: Tensor, shift: Tensor, length: int, width: int):
    """For some rows at a time, where the numbers of `length` samples are if all rows lie behind each other."""
    at_once = max(1, (1 << 24) // max(length, 1))
    for first in range(0, len(rows), at_once):
        part = slice(first, first + at_once)
        index = shift[part, None] + torch.arange(length, device=rows.device)
        is_inside = (index >= 0) & (index < width)
        yield part, rows[part, None] * width + index.clamp(0, max(width - 1, 0)), is_inside


def _add_later(out: Tensor, made: Tensor, rows: Tensor, shift: Tensor) -> None:
    """Add these rows of `made` to those of `out`, from `shift` samples later on."""
    flat = made.flatten(1)
    for part, places, is_inside in _places(rows, shift, out.shape[-1], made.shape[-1]):
        out[:, part] += flat[:, places] * is_inside


def _spread_later(numbers: Tensor, made: Tensor, rows: Tensor, shift: Tensor) -> None:
    """The other direction: add all rows of `numbers` to these rows of `made`."""
    flat = made.view(len(made), -1)
    for part, places, is_inside in _places(rows, shift, numbers.shape[-1], made.shape[-1]):
        flat.index_add_(1, places.flatten(), (numbers[:, part] * is_inside).flatten(1))


def dedisperse_voltages(
    x: Tensor,
    dm: Numbers,
    frequencies: Numbers,
    step: float,
    *,
    time: int = 0,
    is_inverted: bool = False,
    constant: float = DISPERSION,
) -> Tensor:
    """Take the dispersion within each channel out of complex voltages, which no shift of whole channels can do.

    Each frequency of a channel gets the phase that the matter between the stars took from it, relative to the middle of
    the channel. Together with `dedisperse`, or `overlap` for its reference, this is coherent dedispersion. Pulses near
    both ends of the samples go around to the other end, so blocks of a recording have to overlap by the delay within
    the lowest channel.

    `is_inverted` is for channels whose highest frequency comes first, as in recordings with a negative bandwidth. The
    spectrum of each channel is turned around there as well.
    """
    if not x.is_complex():
        raise TypeError("the voltages have to be complex, as File.read(scaled=True) gives them")
    time %= x.ndim
    middle, dm = _exact(frequencies, x.device), _exact(dm, x.device)
    # In MHz, as the frequencies.
    offset = torch.fft.fftfreq(x.shape[time], step * 1e6, device=middle.device, dtype=middle.dtype)[:, None]
    offset = -offset if is_inverted else offset
    # The delay within the channel, summed up from its middle on. Seconds times MHz are 10⁶ cycles.
    cycles = 1e6 * constant * dm[..., None, None] * offset**2 / (middle**2 * (middle + offset))
    phase = 2 * math.pi * (cycles - cycles.detach().round())
    phase = phase if is_inverted else -phase
    phase = phase.reshape(*[1] * (time - dm.ndim), *phase.shape[:-1], *[1] * (x.ndim - time - 2), phase.shape[-1])
    phase = phase.to(x.device, x.real.dtype)
    return torch.fft.ifft(torch.fft.fft(x, dim=time) * torch.polar(torch.ones_like(phase), phase), dim=time)


def stokes(x: Tensor, *, is_circular: bool = False, polarization: int = -2) -> Tensor:
    """The Stokes parameters I, Q, U and V of complex voltages with two polarizations, on the same axis.

    For X and Y these are `|X|² + |Y|²`, `|X|² - |Y|²`, `2 Re(X* Y)` and `2 Im(X* Y)`. With `is_circular`, the two are L
    and R, and it is `|L|² + |R|²`, `2 Re(L* R)`, `2 Im(L* R)` and `|L|² - |R|²`.
    """
    if x.shape[polarization] != 2 or not x.is_complex():
        raise ValueError("Stokes parameters need complex voltages of two polarizations")
    one, other = x.unbind(polarization)
    powers = one.abs() ** 2, other.abs() ** 2
    cross = 2 * one.conj() * other
    total, difference = powers[0] + powers[1], powers[0] - powers[1]
    if is_circular:
        parts = total, cross.real, cross.imag, difference
    else:
        parts = total, difference, cross.real, cross.imag
    axis = polarization % x.ndim
    return torch.stack(parts, axis)


def phases(times: Tensor, spin: Numbers, phase: Numbers = 0.0) -> Tensor:
    """The turns of a pulsar at these `times`, in seconds: `phase + spin[0] * t + spin[1] * t²/2 + spin[2] * t³/6 …`.

    The frequencies in `spin` are in Hz, Hz/s and so on, and gradients go to them. Times are best with 64 bits. Those of
    dedispersed channels are `times[:, None] - ops.delays(dm, frequencies)`.
    """
    times = _exact(times)
    turns = torch.zeros_like(times)
    spin = _exact(spin, times.device).reshape(-1)
    for i in range(len(spin), 0, -1):
        turns = (turns + spin[i - 1]) * times / i
    return turns + _exact(phase, times.device)


def fold(
    x: Tensor,
    phase: Tensor,
    bins: int,
    *,
    parts: int = 1,
    time: int = 0,
    method: str = "nearest",
    weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Add up all pulses of a pulsar.

    `phase` says how often it has turned at each sample, or with a second axis at each sample of each channel. The
    middle of the first bin is a whole number of turns. The time becomes `parts` subintegrations, and the bins of the
    pulse are a new last axis: `(part, ..., channel, bin)`, as in folded PSRFITS files.

    This is the sum of all samples in each bin, and the sum of their weights, which is their number without `weights`.
    The profile is the one divided by the other. The method "linear" shares a sample between the two bins that are
    next to it, and then gradients also go to `phase`.
    """
    x = _real(x).movedim(time, 0)
    samples = len(x)
    if phase.shape not in ((samples,), (samples, x.shape[-1])):
        raise ValueError(
            f"the phase has the shape {tuple(phase.shape)}, but a number for each sample, and maybe channel"
        )
    if not 0 < parts <= max(samples, 1):
        raise ValueError(f"{samples} samples cannot make {parts} parts")
    if phase.ndim == 1:
        phase = phase[:, None]
    phase = phase.reshape(samples, *[1] * (x.ndim - 2), phase.shape[-1]) if x.ndim > 1 else phase[:, 0]
    if weights is None:
        weights = torch.ones((), dtype=x.real.dtype, device=x.device)
    weights = torch.broadcast_to(weights.to(x.device), x.shape)
    place = (phase - phase.detach().floor()) * bins
    part = torch.arange(samples, device=x.device) * parts // max(samples, 1)
    part = part.reshape(samples, *[1] * (x.ndim - 1))
    if method == "nearest":
        shares = [(place.detach().round(), None)]
    elif method == "linear":
        low = place.detach().floor()
        above = (place - low).to(x.device, x.real.dtype)
        shares = [(low, 1 - above), (low + 1, above)]
    else:
        raise ValueError(f"there is no method {method!r}, but nearest and linear")
    sums = x.new_zeros(parts * bins, *x.shape[1:])
    counts = weights.new_zeros(parts * bins, *x.shape[1:])
    for bin_, share in shares:
        index = (part * bins + (bin_.long() % bins).to(x.device)).expand_as(x)
        weight = weights if share is None else weights * share
        sums = sums.scatter_add(0, index, x * weight)
        counts = counts.scatter_add(0, index, weight.expand_as(x))
    order = [0, *range(2, x.ndim + 1), 1]
    return tuple(one.reshape(parts, bins, *x.shape[1:]).permute(order) for one in (sums, counts))


def downsample(x: Tensor, factor: int, dim: int = 0, *, weights: Tensor | None = None) -> Tensor:
    """The mean of `factor` numbers that follow each other. What is left at the end is left out.

    With `weights`, numbers with a larger one count more, and where all are 0, the mean is 0.
    """
    x = _real(x)
    count = x.shape[dim] // factor

    def total(numbers: Tensor) -> Tensor:
        return numbers.narrow(dim, 0, count * factor).unflatten(dim, (count, factor)).sum(dim % x.ndim + 1)

    if weights is None:
        return total(x) / factor
    weights = torch.broadcast_to(weights.to(x), x.shape)
    all_weights = total(weights)
    return total(x * weights) / torch.where(all_weights == 0, 1, all_weights)


def moments(x: Tensor, dim: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Mean, variance, skewness and kurtosis, of which the last two are 0 for noise. `outliers` finds bad channels in
    them.
    """
    x = _real(x)
    mean = x.mean(dim, keepdim=True)
    centered = x - mean
    variance = (centered**2).mean(dim, keepdim=True)
    scaled = centered / torch.where(variance > 0, variance, 1).sqrt()
    skewness = (scaled**3).mean(dim)
    kurtosis = torch.where(variance.squeeze(dim) > 0, (scaled**4).mean(dim) - 3, 0)
    return mean.squeeze(dim), variance.squeeze(dim), skewness, kurtosis


def outliers(values: Tensor, threshold: float = 3.0, *, neighbours: int | None = None) -> Tensor:
    """A mask that is true for numbers far from the others on the last axis, such as the variances of bad channels.

    A number is far if it is more than `threshold` standard deviations from the median. The deviations come from the
    median distance to it, which a few bad channels do not change. With `neighbours`, each number is compared with as
    many on both sides instead, which allows a spectrum that is not flat. There it is a bad one if more of them say so
    than it says of others (Morello et al. 2022).
    """
    values = _real(values)
    if neighbours is None:
        distance = values - values.median(-1, keepdim=True).values
        # The median distance of noise is this part of its standard deviation.
        scale = distance.abs().median(-1, keepdim=True).values / 0.6744897501960817
        return distance.abs() > threshold * scale
    count = values.shape[-1]
    place = torch.arange(count, device=values.device)
    lags = torch.tensor([lag for lag in range(-neighbours, neighbours + 1) if lag], device=values.device)
    # Which numbers are compared, with those at the ends for what is outside.
    others = (place[:, None] - lags).clamp(0, count - 1)
    differences = values[..., None] - values[..., others]
    quarters = torch.quantile(differences, torch.tensor([0.25, 0.5, 0.75]).to(values), dim=-2, keepdim=True)
    scale = (quarters[2] - quarters[0]) / 1.3489795003921634
    votes = differences - quarters[1] > threshold * scale
    votes &= others != place[:, None]
    received = votes.sum(-1)
    given = torch.zeros_like(received)
    given.scatter_add_(-1, others.expand(votes.shape).flatten(-2), votes.long().flatten(-2))
    return (votes & (given[..., others] < received[..., None])).any(-1)


def boxcars(x: Tensor, widths: Sequence[int], dim: int = 0) -> Tensor:
    """How strong a pulse of each width is that begins at each sample, in standard deviations of the noise, with the
    widths as a new last axis. `x` has a mean of 0 and a variance of 1. Windows that leave the end are 0.
    """
    x = _real(x).movedim(dim, -1)
    # The sums of long series need more digits than the numbers.
    total = torch.nn.functional.pad(_exact(x).cumsum(-1), (1, 0))
    found = []
    for width in widths:
        if width < 1:
            raise ValueError("a pulse has at least one sample")
        kept = max(x.shape[-1] - width + 1, 0)
        sums = total[..., x.shape[-1] + 1 - kept :] - total[..., :kept]
        found.append(torch.nn.functional.pad(sums / math.sqrt(width), (0, x.shape[-1] - kept)))
    return torch.stack(found, -1).to(x.dtype).movedim(-2, dim % x.ndim)


def quantize(
    x: Tensor, bits: int = 8, *, sigmas: float | None = 6.0, dim: int = 0, signed: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Whole numbers with few bits instead of floats: `x` is about `numbers * scale + offset`.

    All numbers up to `sigmas` standard deviations from the mean along `dim` keep their place, and those further out
    become the lowest or the highest one. With 4 bits and less it is a smaller range, which is best for noise. With None,
    it goes from the lowest to the highest number. That is for folded pulses, as in `quantize(profiles, 16, sigmas=None,
    dim=-1, signed=True)`.

    `write` takes `scale` and `offset` for PSRFITS. With `signed`, half of the numbers are below 0, as in files with
    voltages: `torch.view_as_real` gives both parts of complex ones.
    """
    if not 1 <= bits <= 8 and bits != 16:
        raise ValueError("this is for 1 to 8 bits, or 16")
    x = _real(x)
    levels = (1 << bits) - 1
    if sigmas is None:
        lowest, highest = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
        middle, reach = (lowest + highest) / 2, (highest - lowest) / 2
    else:
        middle = x.mean(dim, keepdim=True)
        # With few levels, noise loses least if they are closer together (Max 1960).
        reach = min(sigmas, {1: 0.798, 2: 1.494, 3: 2.051, 4: 2.514}.get(bits, sigmas)) * x.std(
            dim, keepdim=True, correction=0
        )
    # If all numbers are the same, one of the levels is exactly there.
    is_flat = reach <= 0
    scale = torch.where(is_flat, 1, 2 * reach / levels)
    offset = middle - scale * torch.where(is_flat, levels // 2, levels / 2)
    numbers = ((x - offset) / scale).round().clamp(0, levels)
    if signed:
        half = 1 << bits - 1
        numbers, offset = (numbers - half).to(torch.int8 if bits <= 8 else torch.int16), offset + scale * half
    else:
        numbers = numbers.to(torch.uint8 if bits <= 8 else torch.uint16)
    return numbers, scale.squeeze(dim), offset.squeeze(dim)
