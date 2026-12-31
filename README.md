# torchpulsar

Recordings of pulsars and fast radio bursts straight into tensors of PyTorch and JAX, and back into files. It is written
in Rust, and `import torchpulsar` needs no other package.

| | read | write |
| --- | --- | --- |
| SIGPROC (`.fil`, `.tim`) | 1, 2, 4, 8, 16 and 32 bits | the same |
| PSRFITS (`.fits`, `.sf`) | search data and folded pulses, with scales, offsets and weights | search data |
| GUPPI raw voltages (`.raw`) | 2, 4, 8 and 16 bits, with lost and overlapping blocks | the same, without overlap |
| HDF5 filterbanks of Breakthrough Listen (`.h5`) | 8 to 64 bits, in any packing that torchhdf5 knows | 8, 16 and 32 bits, packed with bitshuffle and LZ4 |
| DADA voltages (`.dada`) | 8, 16 and 32 bits, also the heaps of MeerKAT | 8, 16 and 32 bits |
| VDIF voltages (`.vdif`) | 1 to 8 bits, with threads, and frames that are lost, late or invalid | |

```python
import torchpulsar

file = torchpulsar.open("search.fil")  # or a URL, "s3://…", bytes, an open file
torchpulsar.open("search.fil", library="jax", device="gpu")  # or "numpy". PyTorch has devices as well
file.shape, file.bits  # (262144, 1, 1024), 2: samples, polarizations, channels
file.header["source_name"], file.start, file.step, file.frequencies  # a day and seconds, seconds, and MHz

file[4096:8192, 0]  # a tensor of the numbers in the file, here uint8
file[:, 0, 100:164]  # some channels
file[:, 0, file.channels(1400, 1410)]  # those from 1400 to 1410 MHz, quickly also among millions
file.read(slice(0, 4096), scaled=True)  # float32, after the scales of PSRFITS or the levels of voltages
file.crops([0, 900, 5000], (1024,), scaled=True)  # (3, 1024, 1, 1024): windows that begin at these samples

torchpulsar.open(["b.raw", "a.raw"], gaps=True)  # several files as one, in the order of their dates
for start, x in file.blocks(65536, overlap=2000, scaled=True):  # a long recording, some of it at a time
    ...
```

Voltages with two parts have a last axis for the real and the imaginary one. `scaled=True` gives complex numbers without
it. Samples that were lost are 0, and `file.gaps()` says which ones these are.

## Search and fold, with gradients

`torchpulsar.ops` works on tensors of PyTorch on any device. Gradients go through all sums, and also to the dispersion
measure and to the spin of the pulsar.

```python
from torchpulsar import ops

x = file.read(scaled=True)
mean, variance, _, _ = ops.moments(x)
x = ((x - mean) / variance.clamp_min(1e-9).sqrt()).masked_fill(ops.outliers(variance), 0)  # without bad channels

search = ops.DMTransform(torch.linspace(0, 1000, 1024), file.frequencies, file.step)  # a module of PyTorch
series = search(x)  # samples, polarizations, dispersion measures
strength = ops.boxcars(series / series.std(0), [1, 2, 4, 8, 16, 32])  # pulses with so many samples

dm = torch.tensor(56.7, requires_grad=True)
straight = ops.dedisperse(x, dm, file.frequencies, file.step, method="fourier")
turns = ops.phases(torch.arange(len(x), dtype=torch.float64) * file.step, [1.399, -1.2e-14])
sums, counts = ops.fold(straight, turns, 128, parts=60, method="linear")  # 60 subintegrations with 128 bins

ops.stokes(ops.dedisperse_voltages(volts, 56.7, frequencies, step))  # voltages, within each channel as well
ops.downsample(x, 16), ops.quantize(x, 8)
```

The method "nearest" takes whole samples and whole bins, as other programs do, so it has no gradient for the dispersion
measure or the phase. "linear" and "fourier" have one. `DMTransform` shares the sums that many dispersion measures have
in common, and still adds up the same numbers as "nearest". JAX has no such functions here yet.

## Write

```python
torchpulsar.write("part.fil", file[:4096], like=file)  # with the header, frequencies, step and start of another one

codes, scale, offset = ops.quantize(x, 4)
with torchpulsar.create("new.sf", like=file, bits=4) as new:  # or step=, frequencies=, start=, header=
    new.write(codes, scale=scale, offset=offset)  # as often as you like
```

A file gets its name only when it is complete, and after an error there is none. A number that does not fit into the
bits is an error. With `like`, you say yourself what is not true any more, such as `step` after `downsample`.

`write("a.h5", file[:], like=file)` makes a file as those of Breakthrough Listen, which blimpy reads, and h5py with
hdf5plugin. From SIGPROC to HDF5 and back, the whole header comes along, with `src_raj` and `src_dej` as each of the two
has them.

## Scales

PSRFITS has a scale, an offset and a weight for each channel in each of its rows. `scaled=True` gives `(number -
ZERO_OFF) * DAT_SCL + DAT_OFFS`, and `weighted=True` also multiplies that by `DAT_WTS`, which is 0 for channels that
somebody has left out. It calculates with 64 bits and rounds once. `file.column("DAT_WTS")` has the columns themselves,
and `file.subint_header` the header of their table. Some columns have 64 bits, which the GPU of a Mac does not take, and
JAX only with a setting: `file.column("OFFS_SUB", library="numpy")` works for all files. SIGPROC has no scales, so
`scaled=True` only makes floats. Voltages get the same levels as in baseband.

dspsr and sigpyproc differ from this formula: they take fixed levels for 2 bits, and do not subtract ZERO_OFF from 16
bits.

## Speed

Files in memory, on 4 threads of a 2.1 GHz Xeon, in milliseconds. The best of a few runs, for HDF5 with
`keep_unpacked(0)`, so that nothing comes from the run before:

| | others | torchpulsar |
| --- | ---: | ---: |
| SIGPROC, 2 bits: all 268 million numbers | sigpyproc 394 | 13 |
| 4096 samples of 1024 channels | sigpyproc 2.5 | 0.24 |
| 256 random windows of 1024 samples | sigpyproc 393 | 14 |
| PSRFITS, 4 bits: 134 million numbers, scaled | sigpyproc 4841 | 45 |
| GUPPI, 8 bits: 134 million complex numbers | baseband 1071, blimpy 2058 | 105 |
| DADA, 8 bits: the same | baseband 530 | 50 |
| VDIF, 2 bits: 67 million numbers | baseband 217 | 27 |
| HDF5 as blimpy writes it: 134 million floats | blimpy 416, h5py 347 | 50 |
| 64 windows of 8 samples in 1024 of 65536 channels | h5py 254 | 22 |
| 65536 samples of 1024 channels for 1024 dispersion measures up to 1000 | sigpyproc 29000 | 600 |

## What you can rely on

- Numbers equal those of sigpyproc in real files with 1, 2, 4 and 8 bits from Parkes, those of astropy for the scales
  of a PSRFITS file with 4 bits, and those of baseband in the GUPPI, DADA and VDIF files that come with it.
  Dedispersion, folding and moments equal those of sigpyproc. A recording of Voyager 1 by Breakthrough Listen has the
  same numbers in its two formats, and as in blimpy.
- The tests write files of all types, and compare random windows. sigpyproc, astropy, baseband and blimpy read what
  torchpulsar writes.
- A damaged file gives an error, or the numbers that are in it. A recording that was cut off has the samples that are
  whole, whatever its header says. One that still goes on can be read up to the length it had when it was opened.
- One call reads one version of the file, also while another program writes to it. On macOS and Windows, that is only
  sure if the program puts a new file in the place of the old one.

## What it does not do

It does not read Mark 4 and Mark 5B, folded files of SIGPROC, or time series of PRESTO, and it does not write VDIF or
folded pulses. Like blimpy, it does not look at the dataset `mask` in files of Breakthrough Listen, and
[torchhdf5](https://github.com/astroai/torchhdf5) reads that one. Frequencies are those of the first row of PSRFITS. The
tests run dedispersion, `DMTransform` and folding on the GPU of a Mac as well, but nobody has run `ops` on one of NVIDIA
yet. For the devices of JAX, a second device of the CPU stood in for a GPU.

## Install and develop

It is not on PyPI. `pip install .` needs Rust 1.89 and a compiler for C, and `sh module/wheels.sh FOLDER` builds wheels
for Linux, macOS and Windows. The crate works without Python too, see `src/lib.rs`.

    maturin develop --release && pytest
    cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
    ruff check . && ruff format --check .
    python fuzz/seeds.py fuzz/corpus/file && cargo +nightly fuzz run file -- -max_len=100000 -rss_limit_mb=4000
