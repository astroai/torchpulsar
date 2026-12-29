# torchpulsar

Recordings of pulsars and fast radio bursts straight into tensors of PyTorch and JAX: filterbank files of SIGPROC
(`.fil`), and PSRFITS (`.fits`, `.sf`), both search data and folded pulses. It unpacks numbers of 1, 2 and 4 bits on all
cores. It is written in Rust, needs no other package, and does not write files.

```python
import torchpulsar

file = torchpulsar.open("search.fil")  # or a URL, "s3://…", bytes, an open file. library="jax" or "numpy"
file.shape, file.bits  # (262144, 1, 1024), 2: samples, polarizations, channels
file.header["source_name"], file.step, file.frequencies  # seconds, and MHz for each channel

file[4096:8192, 0]  # a tensor of the numbers in the file, here uint8
file[:, 0, 100:164]  # some channels
file.read(slice(0, 4096), scaled=True)  # float32, after the scales and offsets of PSRFITS
file.crops([0, 900, 5000], (1024,), scaled=True)  # (3, 1024, 1, 1024): windows that begin at these samples
```

## Scales

PSRFITS has a scale, an offset and a weight for each channel in each of its rows. `scaled=True` gives `(number -
ZERO_OFF) * DAT_SCL + DAT_OFFS`, and `weighted=True` also multiplies that by `DAT_WTS`, which is 0 for channels that
somebody has left out. It calculates with 64 bits and rounds once. `file.column("DAT_WTS")` has the columns themselves,
and `file.subint_header` the header of their table. SIGPROC has no scales, so `scaled=True` only makes floats.

dspsr and sigpyproc differ from this formula: they take fixed levels for 2 bits, and do not subtract ZERO_OFF from 16
bits.

## Speed

A recording of 262,144 samples with 1024 channels of 2 bits, in memory, on 4 threads of a 2.3 GHz Xeon, in milliseconds:

| | sigpyproc | torchpulsar |
| --- | ---: | ---: |
| all 268 million numbers | 447 | 22 |
| 4096 samples | 4.7 | 0.7 |
| the same as floats | | 4.0 |
| 256 random windows of 1024 samples | 586 | 24 |

## What you can rely on

- Numbers equal those of sigpyproc in real files with 1, 2, 4 and 8 bits from Parkes, and those of astropy for the
  scales of a PSRFITS file with 4 bits. The tests write files of all types, and compare random windows.
- A damaged file gives an error, or the numbers that are in it. A recording that was cut off has the samples that are
  whole, whatever its header says. One that still goes on can be read up to the length it had when it was opened.
- One call reads one version of the file, also while another program writes to it.

## What it does not do

It does not correct for dispersion, join files, or read raw voltages (GUPPI, DADA), Breakthrough Listen's HDF5, or
folded files of SIGPROC. Frequencies are those of the first row of PSRFITS.

## Install and develop

It is not on PyPI. `pip install .` needs Rust 1.89, and `sh module/wheels.sh FOLDER` builds wheels for Linux, macOS and
Windows. The crate works without Python too, see `src/lib.rs`.

    maturin develop --release && pytest
    cargo clippy --all-targets --all-features -- -D warnings && cargo fmt --check
    ruff check . && ruff format --check .
    python fuzz/seeds.py fuzz/corpus/file && cargo +nightly fuzz run file -- -max_len=30000 -rss_limit_mb=4000
