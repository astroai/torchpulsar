# Handoff: torchpulsar

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads
and writes, what it promises, and how to build and test it.

- **What it is.** Recordings of pulsars and fast radio bursts into tensors and back, in Rust, and what a search needs
  after that in `python/torchpulsar/ops.py`. It stands on [bolide](https://github.com/astroai/bolide) at `8ca5861c`,
  and on [torchhdf5](https://github.com/astroai/torchhdf5) at `dcc4d014` for the files of Breakthrough Listen.
- **State.** Its tests pass on Linux (also ARM), macOS and Windows. io-harness asks 199 questions about public files
  of SIGPROC and PSRFITS: 234 answers equal the truth, none differs, and one is refused, from a server that cannot
  send parts of a file. It is not on PyPI.

## Where things are

- `src/formats/` has a file for each format, with a function that makes a `Layout` of its header, and one that makes the
  header of a new file. `src/layout.rs` says what a `Layout` can be: every format is one of its four kinds of blocks.
  `hdf5.rs` also reads and writes the numbers, because only torchhdf5 knows where chunks are and how they are packed.
- `src/read.rs` reads a box of one file. `src/recording.rs` puts several files together by their dates, and
  `src/write.rs` writes. None of them knows a format by its name, but for what only PSRFITS and HDF5 have.
- `src/shifts.rs` adds up shifted channels for many dispersion measures. It joins neighbouring channels as long as their
  shifts differ by the same number of samples, so that the result is exact, unlike that of a tree with rounded steps.
  `ops.py` follows the same plan with tensors on other devices.

## Decisions that are not obvious

- PSRFITS with 2 bits has the numbers 0 to 3, as in PRESTO. dspsr and sigpyproc take them for fixed levels.
- An NPOL of 2 in a raw file is two polarizations, as in rawspec. baseband takes it for the two parts of one.
- DADA without ORDER has its polarizations next to each other (`TFP`), as in dspsr. baseband has its channels there.
- The last block of a raw file keeps its overlap, as in baseband. NSTOT of PSRFITS counts if it ends in the last row.
- MJD_START of DADA has the part of a second, and UTC_START does not: PICOSECONDS belongs to that one.
- A new file never takes the shape, type, step or start from a header that somebody gives, but from the arguments.
- Two frames of VDIF can have the same number. The one that is where it should be counts, and otherwise the first one,
  so that every window has the same numbers.
- `src_raj` and `src_dej` are 123456.7 for 12:34:56.7 in SIGPROC, and hours and degrees in HDF5. `header` has them as
  the file does, and only `create(like=)` changes the one into the other.
- A file of HDF5 is open twice, once for `bolide_base::files`, which knows when it changes, and once for torchhdf5. What
  the first one keeps cannot have the first one itself.
- A module can only have one bolide, so `Cargo.toml` names the same commit of it as that of torchhdf5 does. A new one
  goes to torchhdf5 first. `fuzz/Cargo.toml` names it as well.

## Open

1. Nobody has run `ops` on a GPU of NVIDIA. Where there is a GPU, seven tests use it by themselves, for dedispersion,
   `DMTransform` and folding, and they pass on that of GitHub's Mac. The other functions run on the CPU only there.
2. It does not read Mark 4 and Mark 5B, folded files of SIGPROC or time series of PRESTO. It does not write VDIF or
   folded pulses. `ops` has no version for JAX.
3. Frequencies are those of the first row of PSRFITS.
4. The tests build it on each system. The wheels of `module/wheels.sh` for the Mac, ARM and Windows have not run
   anywhere.
5. Nobody has read to a GPU with JAX. A second device of the CPU stands for one in the tests.
6. The module has torchhdf5 with all of its codecs, so it went from 1.6 to 5.4 MB, and building it needs a compiler for
   C. torchhdf5 is only for processors with the lowest byte first.
