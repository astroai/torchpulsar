//! The classes for Python.

mod shifts;
mod write;

use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::python::index::Selection;
use bolide_base::python::{Goal, Library};
use bolide_base::{Error, recent};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyFileNotFoundError, PyPermissionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyString, PyTuple};

use crate::file::{File as Source, at, small, small_from_store};
use crate::formats::presto::{Series, series_of};
use crate::header::{Header, Value};
use crate::layout::{Hints, Last};
use crate::read::{Numbers, Part, Span};
use crate::recording::Recording;

/// A recording: a file of SIGPROC, PSRFITS, PRESTO, GUPPI, DADA, VDIF, Mark 5B, Mark 4 or HDF5, or several as one.
/// `file[0:4096]` reads these samples.
///
/// Its axes are samples, polarizations and channels. Folded data have subintegrations instead of samples, and the bins
/// of the pulse as a last axis. For voltages with two parts, the last axis has the real and the imaginary one.
#[pyclass(frozen, module = "torchpulsar")]
struct File {
    recording: Recording,
    /// What was given to `open`, for another process.
    source: Py<PyAny>,
    gaps: bool,
    hints: Hints,
    goal: Goal,
}

fn dict_of<'py>(py: Python<'py>, header: &Header) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in &header.0 {
        match value {
            Value::Bool(value) => dict.set_item(name, value)?,
            Value::Int(value) => dict.set_item(name, value)?,
            Value::Float(value) => dict.set_item(name, value)?,
            Value::Text(value) => dict.set_item(name, value)?,
        }
    }
    Ok(dict)
}

impl File {
    /// The axes that tensors have. Complex numbers need none for their parts.
    fn lens(&self, numbers: Numbers) -> Vec<u64> {
        let mut lens = self.recording.shape().to_vec();
        if self.recording.layout.last == Last::Nothing || self.is_complex(numbers) {
            lens.pop();
        }
        lens
    }

    fn is_complex(&self, numbers: Numbers) -> bool {
        self.recording.layout.last == Last::Parts && numbers != Numbers::Raw
    }

    fn get<'py>(&self, py: Python<'py>, wanted: Selection, numbers: Numbers) -> PyResult<Bound<'py, PyAny>> {
        // Nobody wants to hear after a long read that there are no such numbers there.
        self.goal.check(py, numbers.dtype(&self.recording.layout))?;
        let last = Span::all(if self.is_complex(numbers) { 2 } else { 1 });
        let parts = wanted.boxes.iter().map(|spans| [spans[0], spans[1], spans[2], *spans.get(3).unwrap_or(&last)]);
        let parts: Vec<Part> = parts.collect();
        let array = away(py, || self.recording.read(&parts, &wanted.shape, numbers))?;
        self.goal.give(py, array)
    }
}

fn numbers_of(scaled: bool, weighted: bool) -> Numbers {
    if scaled || weighted { Numbers::Scaled { is_weighted: weighted } } else { Numbers::Raw }
}

#[pymethods]
impl File {
    /// What the header says. Of PSRFITS, this is the header of the whole file.
    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        dict_of(py, &self.recording.layout.headers[0])
    }

    /// The header of the table SUBINT of PSRFITS, or None.
    #[getter]
    fn subint_header<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.recording.layout.headers.get(1).map(|header| dict_of(py, header)).transpose()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.lens(Numbers::Raw))
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.lens(Numbers::Raw).len()
    }

    /// "sigproc", "psrfits", "guppi", "dada", "vdif", "mark5b", "mark4", "hdf5", "presto" or "prepfold".
    #[getter]
    fn format(&self) -> &'static str {
        self.recording.layout.format.name()
    }

    /// The type of the numbers in memory without `scaled`.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.recording.layout.dtype.name()
    }

    /// The bits of a number in the file.
    #[getter]
    fn bits(&self) -> u64 {
        self.recording.layout.bits
    }

    /// Seconds from one sample to the next, or None for folded data.
    #[getter]
    fn step(&self) -> Option<f64> {
        self.recording.layout.step
    }

    /// The middles of the channels in MHz, in the order of the file, as an `array.array` of Python. PSRFITS has them in
    /// each row, and these are of the first. For a `.pfd`, they are those of the highest channel in each subband, as in
    /// PRESTO.
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        /// So many at a time, so that they are not in memory twice.
        const AT_ONCE: u64 = 1 << 20;
        let frequencies = &self.recording.layout.frequencies;
        let count = frequencies.count().unwrap_or(0);
        let all = py.import("array")?.getattr("array")?.call1(("d",))?;
        for first in (0..count).step_by(AT_ONCE as usize) {
            let channels = first..count.min(first + AT_ONCE);
            let bytes = PyBytes::new_with(py, 8 * (channels.end - channels.start) as usize, |bytes| {
                let numbers = bytes.as_chunks_mut().0.iter_mut();
                numbers.zip(channels).for_each(|(number, channel)| *number = frequencies.get(channel).to_ne_bytes());
                Ok(())
            })?;
            // A damaged file can claim to have more channels than there is room for, and Python says so.
            all.call_method1("frombytes", (bytes,))?;
        }
        Ok(all)
    }

    /// The channels whose middles are from `low` to `high` MHz, as a slice for an index: `file[:, :, file.channels(1400,
    /// 1410)]`. Unlike `frequencies`, this is quick for files with millions of channels.
    fn channels<'py>(&self, py: Python<'py>, low: f64, high: f64) -> PyResult<Bound<'py, PySlice>> {
        let channels = self.recording.layout.frequencies.within(low, high)?;
        Ok(PySlice::new(py, channels.start as isize, channels.end as isize, 1))
    }

    /// When the first sample began: a day, as a modified Julian date, and the seconds since it began, of the clock
    /// that the file has. None if the file does not tell.
    #[getter]
    fn start(&self) -> Option<(i64, f64)> {
        self.recording.layout.start.map(|start| (start.day, start.seconds))
    }

    /// The samples that were lost, as pairs of a first one and the one behind the last. Read with `scaled`, they are
    /// 0. This looks at all frames of VDIF.
    fn gaps(&self, py: Python<'_>) -> PyResult<Vec<(u64, u64)>> {
        let gaps = away(py, || self.recording.gaps())?;
        Ok(gaps.into_iter().map(|gap| (gap.start, gap.end)).collect())
    }

    fn __len__(&self) -> usize {
        self.recording.samples as usize
    }

    /// Read a window, with the numbers that are in the file.
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.get(key.py(), Selection::of(key, &self.lens(Numbers::Raw))?, Numbers::Raw)
    }

    /// Read a window. With `scaled` it has floats, after `(number - ZERO_OFF) * DAT_SCL + DAT_OFFS` for PSRFITS, and
    /// with the levels of voltages that have few bits. Voltages with two parts are complex then, without a last axis.
    /// With `weighted`, all are also multiplied by `DAT_WTS`, which is 0 for channels that somebody has left out.
    #[pyo3(signature = (index=None, *, scaled=false, weighted=false))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
        scaled: bool,
        weighted: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let numbers = numbers_of(scaled, weighted);
        self.get(py, Selection::of(&index, &self.lens(numbers))?, numbers)
    }

    /// Many windows of the same size as one tensor with a new first axis.
    ///
    /// `starts` has a row for each window, with its first index on the first axes, or is a plain list of first samples.
    /// `size` is how long the window is on the last of these axes. The others are gone in the result. Of axes behind
    /// them, all is read.
    #[pyo3(signature = (starts, size, *, scaled=false, weighted=false))]
    fn crops<'py>(
        &self,
        starts: &Bound<'py, PyAny>,
        size: Vec<usize>,
        scaled: bool,
        weighted: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let numbers = numbers_of(scaled, weighted);
        self.get(starts.py(), Selection::crops(starts, &size, &self.lens(numbers))?, numbers)
    }

    /// All samples from `start` to `stop`, `size` at a time: pairs of a first sample and a tensor. The last tensor can
    /// be shorter. Each has the last `overlap` samples of the one before it again, as dedispersion needs them.
    #[pyo3(signature = (size, *, overlap=0, start=0, stop=None, scaled=false, weighted=false))]
    fn blocks(
        slf: Bound<'_, Self>,
        size: u64,
        overlap: u64,
        start: u64,
        stop: Option<u64>,
        scaled: bool,
        weighted: bool,
    ) -> PyResult<Blocks> {
        if size <= overlap {
            return Err(PyValueError::new_err("a block has to be longer than its overlap"));
        }
        let samples = slf.get().recording.samples;
        let stop = stop.unwrap_or(samples).min(samples);
        Ok(Blocks { file: slf.unbind(), next: start, stop, size, overlap, numbers: numbers_of(scaled, weighted) })
    }

    /// The columns of the table SUBINT of PSRFITS that `column` can read, by their names. A `.pfd` has some as well.
    #[getter]
    fn columns(&self) -> Vec<&str> {
        self.recording.columns()
    }

    /// A column of the table SUBINT of PSRFITS, such as "DAT_WTS" or "OFFS_SUB", with a row for each of its rows. Of
    /// several files, it has the rows of all. For a `.pfd`, it is what PRESTO knows of the samples in each profile, such
    /// as "numdata" or "data_var", with a number for each subband. Many columns have 64 bits, which the GPU of a Mac does not take, and JAX
    /// only with a setting: `library` and `device` are for this column alone.
    #[pyo3(signature = (name, *, library=None, device=None))]
    fn column<'py>(
        &self,
        py: Python<'py>,
        name: String,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let goal = self.goal.or(library, device)?;
        let array = away(py, || self.recording.column(&name))?;
        goal.give(py, array)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let source = self.source.bind(py);
        // The bytes of a whole file are no name.
        let source = match (source.cast::<PyBytes>(), many(source)?) {
            (Ok(bytes), _) => format!("{} bytes", bytes.as_bytes().len()),
            (_, Some(files)) => format!("{} files", files.len()),
            _ => source.repr()?.to_string(),
        };
        let shape = self.shape(py)?.repr()?;
        Ok(format!("<torchpulsar.File {source}: shape {shape}, {} bits>", self.recording.layout.bits))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let open = py.import("torchpulsar._native")?.getattr("open")?;
        let (library, device) = self.goal.names(py)?;
        let Hints { channels, bits, step, day, .. } = self.hints;
        let given = (&self.source, library, device, self.gaps, channels, bits, step, day);
        (open, given.into_pyobject(py)?).into_pyobject(py)
    }
}

/// The tensors of [`File::blocks`], one after the other.
#[pyclass(module = "torchpulsar")]
struct Blocks {
    file: Py<File>,
    next: u64,
    stop: u64,
    size: u64,
    overlap: u64,
    numbers: Numbers,
}

#[pymethods]
impl Blocks {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __len__(&self) -> usize {
        let step = self.size - self.overlap;
        // What only the overlap of the block before has is no block of its own.
        let left = self.stop.saturating_sub(self.next);
        if left == 0 { 0 } else { left.saturating_sub(self.overlap).max(1).div_ceil(step) as usize }
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<(u64, Bound<'py, PyAny>)>> {
        if self.next >= self.stop {
            return Ok(None);
        }
        let file = self.file.bind(py).get();
        let start = self.next;
        let end = start.saturating_add(self.size).min(self.stop);
        let lens = file.lens(self.numbers);
        let mut spans: Vec<Span> = lens.iter().map(|len| Span::all(*len)).collect();
        spans[0] = Span { start, count: (end - start) as usize, step: 1 };
        let shape = spans.iter().map(|span| span.count).collect();
        let tensor = file.get(py, Selection { boxes: vec![spans], shape }, self.numbers)?;
        self.next = if end == self.stop { end } else { end - self.overlap };
        Ok(Some((start, tensor)))
    }
}

/// The items of a list of files, or None if this is a single one.
fn many<'py>(source: &Bound<'py, PyAny>) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let is_list = source.is_instance_of::<PyList>() || source.is_instance_of::<PyTuple>();
    if is_list { source.try_iter()?.collect::<PyResult<_>>().map(Some) } else { Ok(None) }
}

/// A time series of PRESTO is a file `.dat` with nothing but numbers, and `.inf` beside it. The name of either stands
/// for both, and this gives that of the numbers, with what the other one says.
fn series<'py>(source: &Bound<'py, PyAny>) -> PyResult<Option<(Bound<'py, PyAny>, Arc<Series>)>> {
    let py = source.py();
    let name = py.import("os")?.call_method1("fspath", (source,)).and_then(|name| name.extract::<String>());
    let Ok(name) = name else { return Ok(None) };
    let is_header = name.ends_with(".inf");
    let Some(stem) = name.strip_suffix(".inf").or(name.strip_suffix(".dat")) else { return Ok(None) };
    let of = |ending: &str| PyString::new(py, &format!("{stem}.{ending}")).into_any();
    let text = Given::of(&of("inf")).and_then(|given| {
        away(py, || match given {
            Given::Path(path) => small(&path).map_err(|error| at(error, &path.display().to_string())),
            Given::Store(store, name) => small_from_store(store).map_err(|error| at(error, &name)),
            Given::Bytes(_) => unreachable!("a name is not the bytes"),
        })
    });
    match text.map(|text| series_of(&String::from_utf8_lossy(&text))) {
        Ok(Some(series)) => Ok(Some((of("dat"), Arc::new(series)))),
        // Other files end with .dat as well, and need nothing beside them.
        Err(error)
            if !is_header
                && (error.is_instance_of::<PyFileNotFoundError>(py)
                    || error.is_instance_of::<PyPermissionError>(py)) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
        Ok(None) if is_header => Err(Error::File(format!("{name} is no header of PRESTO")).into()),
        Ok(None) => Ok(None),
    }
}

/// Open a path, an address such as "https://…" or "s3://…", a file that is open in Python, or bytes. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch and JAX can
/// have them on another `device`, such as "cuda:1". JAX also takes one of `jax.devices()` or a sharding.
///
/// A list of them is one recording. The dates in the headers say in which order they are, and no sample may be missing
/// between them. With `gaps`, some may be, and these are 0.
///
/// The others are for what a file does not say itself. Mark 5B has no number of `channels`, nor of `bits`, which are 2
/// if nobody gives them. Frames that are shorter than a second need a `step`, the seconds from one sample to the next.
/// The dates of Mark 5B and Mark 4 leave out the thousands of days, or the decade: `near` is a modified Julian date
/// that is less than 500 days from the recording, or 5 years. Without it, `start` is None.
#[pyfunction]
#[pyo3(signature = (
    source, library=Library::PyTorch, device=None, gaps=false, channels=None, bits=None, step=None, near=None
))]
#[allow(clippy::too_many_arguments)]
fn open(
    source: &Bound<'_, PyAny>,
    library: Library,
    device: Option<Bound<'_, PyAny>>,
    gaps: bool,
    channels: Option<u64>,
    bits: Option<u64>,
    step: Option<f64>,
    near: Option<f64>,
) -> PyResult<File> {
    let goal = Goal::new(library, device)?;
    if near.is_some_and(|day| !(1.0..1e7).contains(&day)) {
        return Err(PyValueError::new_err("near= is a modified Julian date, such as 59000"));
    }
    let hints = Hints { channels, bits, step, day: near, series: None };
    let items = many(source)?.unwrap_or_else(|| vec![source.clone()]);
    let mut given = vec![];
    for item in &items {
        given.push(match series(item)? {
            Some((numbers, series)) => (Given::of(&numbers)?, Hints { series: Some(series), ..hints.clone() }),
            None => (Given::of(item)?, hints.clone()),
        });
    }
    let recording = away(source.py(), || {
        let files = given.into_iter().map(|(given, hints)| match given {
            Given::Path(path) => Ok(Source::at(path, hints)),
            Given::Bytes(bytes) => Source::of(Bytes(bytes), "bytes", hints),
            Given::Store(store, name) => Source::from_store(store, &name, hints),
        });
        Recording::open(files.collect::<bolide_base::Result<_>>()?, gaps)
    })?;
    Ok(File { recording, source: source.clone().unbind(), gaps, hints, goal })
}

/// Keeps no more than so many bytes of unpacked chunks of HDF5, for whoever wants another part of them. That is for all
/// files together, and 256 MB if nobody says something else. 0 gives all of them back.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Adds everything to a module. It relies on `gil_used` for the tensors.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_class::<shifts::Shifts>()?;
    module.add_class::<write::Writer>()?;
    module.add_function(wrap_pyfunction!(write::create, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(open, module)?)
}
