# Handoff: torchpulsar

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads
and writes, what it promises, and how to build and test it.

- **What it is.** Recordings of pulsars and fast radio bursts into tensors and back, in Rust, and what a search needs
  after that in `python/torchpulsar/ops.py`. It stands on [bolide](https://github.com/astroai/bolide) at `8ca5861c`,
  and on [torchhdf5](https://github.com/astroai/torchhdf5) at `dcc4d014` for the files of Breakthrough Listen.
- **State.** Its tests pass on Linux (also ARM), macOS and Windows. io-harness has asked 199 questions about public
  files, and then about 65 more files. One answer was wrong, the order of the bits below, and is repaired. It is not on
  PyPI.
- **Real files.** Parkes: the [CSIRO Data Access Portal](https://data.csiro.au) gives links for single files. The Long
  Wavelength Array: [PRESTO, `.pfd` and PSRFITS files](https://lda10g.alliance.unm.edu/PulsarArchive/) of the same
  recordings. Breakthrough Listen: [Voyager 1](http://blpd0.ssl.berkeley.edu/Voyager_data/), and
  `http://seti.berkeley.edu/opendata/api/query-files?target=HIP81348` lists the links for a star. To compare folded
  files, conda-forge has PSRCHIVE with its Python module, which reads `.pfd` as well.

## Where things are

- `src/formats/` has a file for each format, with a function that makes a `Layout` of its header, and one that makes the
  header of a new file. `src/layout.rs` says what a `Layout` can be: every format is one of its four kinds of blocks.
  `hdf5.rs` also reads and writes the numbers, because only torchhdf5 knows where chunks are and how they are packed.
- `src/frames.rs` finds the frames of VDIF, Mark 5B and Mark 4 by their dates and numbers, also if some are lost, late
  or twice. The three formats only say how to read a header and how to unpack.
- `src/read.rs` reads a box of one file. `src/recording.rs` puts several files together by their dates, and
  `src/write.rs` writes. None of them knows a format by its name, but for what only PSRFITS and HDF5 have.
- `src/shifts.rs` adds up shifted channels for many dispersion measures. It joins neighbouring channels as long as their
  shifts differ by the same number of samples, so that the result is exact, unlike that of a tree with rounded steps.
  `ops.py` follows the same plan with tensors on other devices.

## Decisions that are not obvious

- bolide and the libraries on it are for reading and writing, with as little maths as possible. So `ops` gets nothing
  new, and has no version for JAX. Where its functions should live is not decided.
- PSRFITS with 2 bits has the numbers 0 to 3, as in PRESTO. dspsr and sigpyproc take them for fixed levels.
- The 2-bit voltages of Breakthrough Listen were packed after they were recorded, and PKTSIZE and PKTIDX still are those
  of the 8 bits before. baseband and blimpy get a wrong start time or wrong gaps there.
- In these files, the first number of a byte is in its lowest bits. blimpy begins with the highest ones, which swaps the
  polarizations and mirrors each channel. The sky says so: a recording from 2016 at 1500 to 1690 MHz only has the lines
  of the satellites where a later spectrum of Breakthrough Listen has them if the lowest bits come first (a correlation
  of 0.40, and 0.12 at best for the other order). In that recording the band also goes down although OBSBW is positive,
  and OBSFREQ lacks half a channel. `frequencies` follows the header, and not the sky.
- Older PSRFITS files from Parkes have OBS_MODE `SRCH`, a column of type X, NCH_FILE and TSAMP in place of NCHAN and
  TBIN, or a ZERO_OFF with the other sign. All of these are read, and `tests/test_recordings.py` has them.
- Folded PSRFITS files written `like` another keep all of its tables, and its HISTORY gets a row for the new shape:
  PSRCHIVE takes the shape of files before version 3 from there. OFFS_SUB and PERIOD only come along as `columns`,
  because nobody can know whether they still are true.
- The channels of Mark 4 are in the order of baseband: by headstack, then odd before even tracks. The samples that its
  headers took the place of are lost, so `gaps()` has them, and reading them without `scaled` is an error.
- Mark 5B has the levels of baseband, whose codes are not in the order of size. Without `scaled`, the numbers are as in
  the file.
- VDIF is written with EDV 1, which has the width of the channels, if that is a whole number of kHz, and otherwise with
  EDV 0. Frames have up to 8192 bytes, and a second always has a whole number of them.
- A time series of PRESTO is found by its name, because `.dat` has no header. A `.dat` without `.inf` beside it can be
  any other format.
- Nothing at its beginning says that a file is a `.pfd` of PRESTO, so it has to be exactly as long as its header says.
  Its frequencies are those of the highest channel in each subband, as in PRESTO's own programs. PSRCHIVE gives the
  middles, and turns each profile by the time between the two (measured with two real files, to 0.004 of a bin).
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
2. It does not read folded files of SIGPROC, the TIMER files of PSRCHIVE (`.ar` from before PSRFITS), the `.hdr` and
   `.dat` of the Parkes multibeam surveys, or GSB. It does not write Mark 4, Mark 5B or `.pfd`, and it does not give the
   lists of dispersion measures, periods and their changes that a `.pfd` has.
3. Frequencies are those of the first row of PSRFITS.
4. The tests build it on each system. The wheels of `module/wheels.sh` for the Mac, ARM and Windows have not run
   anywhere.
5. Nobody has read to a GPU with JAX. A second device of the CPU stands for one in the tests.
6. The module has torchhdf5 with all of its codecs, so it went from 1.6 to 5.4 MB, and building it needs a compiler for
   C. torchhdf5 is only for processors with the lowest byte first.
7. bolide has a newer commit, `952abc6b`, which should make single columns and channels quicker. Its tests passed with
   the `main` of here, without a change of the code. Move there once torchhdf5 names it as well.
