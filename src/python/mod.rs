//! The classes for Python.

mod select;

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::python::Library;
use bolide_base::{Array, Error};
use bolide_far::python::{Given, away};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::file::File as Source;
use crate::header::{Header, Layout, Value};
use crate::read::{Axis, Numbers, Part, column, read};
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

/// A filterbank file of SIGPROC, or one of PSRFITS. `file[0:4096]` reads these samples.
///
/// Its axes are samples, polarizations and channels. For folded data they are subintegrations, polarizations, channels
/// and bins of the pulse.
#[pyclass(frozen, module = "torchpulsar")]
struct File {
    file: Source,
    /// What the file was when somebody opened it.
    layout: Arc<Layout>,
    /// What was given to `open`, for another process.
    source: Py<PyAny>,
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
    fn lens(&self) -> &[u64] {
        &self.layout.shape[..if self.layout.is_folded { 4 } else { 3 }]
    }

    /// Make something of the file as it is now, if it still has the same kind of numbers.
    fn with<T: Hash + Send>(
        &self,
        py: Python<'_>,
        work: impl Fn(&crate::read::Open) -> bolide_base::Result<T> + Send + Sync,
    ) -> PyResult<T> {
        away(py, || {
            self.file.with(|open| {
                // A recording that goes on gets longer.
                let (now, before) = (&open.layout, &self.layout);
                let is_same = (now.dtype, now.bits, &now.shape[1..], now.is_folded)
                    == (before.dtype, before.bits, &before.shape[1..], before.is_folded);
                if !is_same || now.shape[0] < before.shape[0] {
                    return Err(Error::File("this is another recording since it was opened. Open it again".into()));
                }
                work(open)
            })
        })
    }

    fn get<'py>(&self, py: Python<'py>, wanted: Selection, numbers: Numbers) -> PyResult<Bound<'py, PyAny>> {
        let one = Axis { start: 0, count: 1, step: 1 };
        let parts = wanted.boxes.iter().map(|axes| [axes[0], axes[1], axes[2], axes.get(3).copied().unwrap_or(one)]);
        let parts: Vec<Part> = parts.collect();
        let array = self.with(py, |open| read(open, &parts, &wanted.shape, numbers))?;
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
        dict_of(py, &self.layout.headers[0])
    }

    /// The header of the table SUBINT of PSRFITS, or None.
    #[getter]
    fn subint_header<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.layout.headers.get(1).map(|header| dict_of(py, header)).transpose()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.lens())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.lens().len()
    }

    /// The type of the numbers in memory without `scaled`.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.layout.dtype.name()
    }

    /// The bits of a number in the file.
    #[getter]
    fn bits(&self) -> u64 {
        self.layout.bits
    }

    /// Seconds from one sample to the next, or None for folded data.
    #[getter]
    fn step(&self) -> Option<f64> {
        self.layout.step
    }

    /// The middles of the channels in MHz, in the order of the file. PSRFITS has them in each row, and these are of
    /// the first.
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.layout.frequencies)
    }

    fn __len__(&self) -> usize {
        self.layout.shape[0] as usize
    }

    /// Read a window, with the numbers that are in the file.
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.get(key.py(), Selection::of(key, self.lens())?, Numbers::Raw)
    }

    /// Read a window. With `scaled` it has floats, after `(number - ZERO_OFF) * DAT_SCL + DAT_OFFS` for PSRFITS. With
    /// `weighted`, they are also multiplied by `DAT_WTS`, which is 0 for channels that somebody has left out.
    #[pyo3(signature = (index=None, *, scaled=false, weighted=false))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
        scaled: bool,
        weighted: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        self.get(py, Selection::of(&index, self.lens())?, numbers_of(scaled, weighted))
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
        self.get(starts.py(), Selection::crops(starts, &size, self.lens())?, numbers_of(scaled, weighted))
    }

    /// A column of the table SUBINT of PSRFITS, such as "DAT_WTS" or "OFFS_SUB", with a row for each of its rows.
    fn column<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyAny>> {
        let array = self.with(py, |open| column(open, &name))?;
        self.goal.give(py, array)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let source = self.source.bind(py);
        // The bytes of a whole file are no name.
        let source = match source.cast::<PyBytes>() {
            Ok(bytes) => format!("{} bytes", bytes.as_bytes().len()),
            Err(_) => source.repr()?.to_string(),
        };
        let shape = self.shape(py)?.repr()?;
        Ok(format!("<torchpulsar.File {source}: shape {shape}, {} bits>", self.layout.bits))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let open = py.import("torchpulsar._native")?.getattr("open")?;
        let device = self.goal.device.as_ref().map(|device| device.bind(py).str()).transpose()?;
        (open, (&self.source, self.goal.library.name(), device).into_pyobject(py)?).into_pyobject(py)
    }
}

/// The header, of which two readings are compared.
struct Kept(Arc<Layout>);

impl Hash for Kept {
    fn hash<H: Hasher>(&self, state: &mut H) {
        format!("{:?}", self.0).hash(state);
    }
}

/// Open a path, an address such as "https://…" or "s3://…", a file that is open in Python, or bytes. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch can have
/// them on another `device`.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None))]
fn open(source: &Bound<'_, PyAny>, library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<File> {
    let goal = Goal::new(library, device)?;
    let given = Given::of(source)?;
    let (file, Kept(layout)) = away(source.py(), || {
        let file = match given {
            Given::Path(path) => Source::at(path),
            Given::Bytes(bytes) => Source::of(Bytes(bytes), "bytes")?,
            Given::Store(store, name) => Source::from_store(store, &name)?,
        };
        let layout = file.with(|open| Ok(Kept(open.layout.clone())))?;
        Ok((file, layout))
    })?;
    Ok(File { file, layout, source: source.clone().unbind(), goal })
}

/// Adds everything to a module. It relies on `gil_used` for the tensors.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_function(wrap_pyfunction!(open, module)?)
}
