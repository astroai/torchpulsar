//! The classes for Python.

mod select;
mod shifts;
mod write;

use bolide_base::file::Bytes;
use bolide_base::python::Library;
use bolide_base::recent;
use bolide_base::{Array, Error};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyTuple};

use crate::file::File as Source;
use crate::header::{Header, Value};
use crate::layout::Last;
use crate::read::{Axis, Numbers, Part};
use crate::recording::Recording;
use select::Selection;

/// What tensors are made, and where.
struct Goal {
    library: Library,
    /// A device of PyTorch, if it is not the memory of this computer.
    device: Option<Py<PyAny>>,
}

impl Goal {
    fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        let Some(device) = device else { return Ok(Goal { library, device: None }) };
        if library != Library::PyTorch {
            return Err(PyTypeError::new_err(
                "device is for tensors of PyTorch. jax.device_put brings arrays of JAX to a GPU",
            ));
        }
        let device = device.py().import("torch")?.getattr("device")?.call1((device,))?;
        let is_here = device.getattr("type")?.extract::<String>()? == "cpu";
        Ok(Goal { library, device: (!is_here).then(|| device.unbind()) })
    }

    fn give<'py>(&self, py: Python<'py>, array: Array) -> PyResult<Bound<'py, PyAny>> {
        match &self.device {
            Some(device) => array.into_torch_on(device.bind(py)),
            None => array.into_python(py, self.library),
        }
    }
}

/// A recording: a file of SIGPROC, PSRFITS, GUPPI, DADA, VDIF or HDF5, or several of them as one. `file[0:4096]` reads these
/// samples.
///
/// Its axes are samples, polarizations and channels. Folded data have subintegrations instead of samples, and the bins
/// of the pulse as a last axis. For voltages with two parts, the last axis has the real and the imaginary one.
#[pyclass(frozen, module = "torchpulsar")]
struct File {
    recording: Recording,
    /// What was given to `open`, for another process.
    source: Py<PyAny>,
    gaps: bool,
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
        let last = Axis::all(if self.is_complex(numbers) { 2 } else { 1 });
        let parts = wanted.boxes.iter().map(|axes| [axes[0], axes[1], axes[2], axes.get(3).copied().unwrap_or(last)]);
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

    /// "sigproc", "psrfits", "guppi", "dada", "vdif" or "hdf5".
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

    /// The middles of the channels in MHz, in the order of the file. PSRFITS has them in each row, and these are of
    /// the first.
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let all = self.recording.layout.frequencies.iter();
        // A damaged file can claim to have more channels than there is room for.
        Vec::<f64>::new()
            .try_reserve_exact(all.len())
            .map_err(|_| Error::Memory(format!("there is no room for the frequencies of {} channels", all.len())))?;
        PyList::new(py, all)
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
        size: Vec<u64>,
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

    /// A column of the table SUBINT of PSRFITS, such as "DAT_WTS" or "OFFS_SUB", with a row for each of its rows. Of
    /// several files, it has the rows of all.
    fn column<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyAny>> {
        let array = away(py, || self.recording.column(&name))?;
        self.goal.give(py, array)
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
        let device = self.goal.device.as_ref().map(|device| device.bind(py).str()).transpose()?;
        (open, (&self.source, self.goal.library.name(), device, self.gaps).into_pyobject(py)?).into_pyobject(py)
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
        let mut axes: Vec<Axis> = lens.iter().map(|len| Axis::all(*len)).collect();
        axes[0] = Axis { start, count: (end - start) as usize, step: 1 };
        let shape = axes.iter().map(|axis| axis.count).collect();
        let tensor = file.get(py, Selection { boxes: vec![axes], shape }, self.numbers)?;
        self.next = if end == self.stop { end } else { end - self.overlap };
        Ok(Some((start, tensor)))
    }
}

/// The items of a list of files, or None if this is a single one.
fn many<'py>(source: &Bound<'py, PyAny>) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let is_list = source.is_instance_of::<PyList>() || source.is_instance_of::<PyTuple>();
    if is_list { source.try_iter()?.collect::<PyResult<_>>().map(Some) } else { Ok(None) }
}

/// Open a path, an address such as "https://…" or "s3://…", a file that is open in Python, or bytes. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch can have
/// them on another `device`.
///
/// A list of them is one recording. The dates in the headers say in which order they are, and no sample may be missing
/// between them. With `gaps`, some may be, and these are 0.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None, gaps=false))]
fn open(source: &Bound<'_, PyAny>, library: Library, device: Option<Bound<'_, PyAny>>, gaps: bool) -> PyResult<File> {
    let goal = Goal::new(library, device)?;
    let items = many(source)?.unwrap_or_else(|| vec![source.clone()]);
    let given = items.iter().map(Given::of).collect::<PyResult<Vec<_>>>()?;
    let recording = away(source.py(), || {
        let files = given.into_iter().map(|given| match given {
            Given::Path(path) => Ok(Source::at(path)),
            Given::Bytes(bytes) => Source::of(Bytes(bytes), "bytes"),
            Given::Store(store, name) => Source::from_store(store, &name),
        });
        Recording::open(files.collect::<bolide_base::Result<_>>()?, gaps)
    })?;
    Ok(File { recording, source: source.clone().unbind(), gaps, goal })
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
