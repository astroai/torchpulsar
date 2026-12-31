//! Writing, for Python.

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use bolide_base::python::View;
use bolide_base::{DType, Error, Result};
use bolide_far::python::away;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use super::File;
use crate::formats::{hdf5, presto};
use crate::header::{Moment, Value};
use crate::layout::{Format, Frequencies, Last, Layout};
use crate::write::{self, Factors, New};

type Values = Vec<(String, Value)>;

/// What is known of a new file before its first samples.
struct Wanted {
    path: PathBuf,
    replaces: bool,
    format: Format,
    step: f64,
    start: Option<Moment>,
    frequencies: Frequencies,
    bits: Option<u64>,
    /// The type and the bits of the numbers of another file, which are used if they fit.
    like: Option<(DType, u64)>,
    headers: [Values; 2],
    block: Option<u64>,
}

enum State {
    Begun(Box<Wanted>),
    Open(Box<write::Writer>),
    /// It is complete, or something went wrong.
    Closed,
}

/// Writes a recording, some samples after the other: `create` makes one. The file has its name only after `close`, or at
/// the end of a `with` block without an error. Otherwise, there is no file.
#[pyclass(frozen, module = "torchpulsar")]
pub struct Writer(Mutex<State>);

fn value_of(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Value::Text(value.extract()?));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Value::Float(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() || value.hasattr("__index__")? {
        return Ok(Value::Int(value.extract()?));
    }
    Err(PyTypeError::new_err(format!("the header has {name:?}, which is no number, text or bool")))
}

/// Add values to others, whose place they take if they have the same name.
fn add(all: &mut Values, header: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    for (name, value) in header.into_iter().flatten() {
        let name: String = name.extract()?;
        let value = value_of(&name, &value)?;
        all.retain(|(known, _)| *known != name);
        all.push((name, value));
    }
    Ok(())
}

/// A day and the seconds since it began, as `File.start` has them, or a modified Julian date.
fn moment_of(start: &Bound<'_, PyAny>) -> PyResult<Moment> {
    let (day, seconds) = if let Ok((day, seconds)) = start.extract::<(i64, f64)>() {
        (day, seconds)
    } else {
        let date: f64 = start.extract()?;
        return Moment::of_date(date).ok_or_else(|| PyValueError::new_err("start is no modified Julian date"));
    };
    if !(0..10_000_000).contains(&day) || !(0.0..1e9).contains(&seconds) {
        return Err(PyValueError::new_err("start is a day, as a modified Julian date, and the seconds since it began"));
    }
    Ok(Moment::of(day, seconds))
}

/// The memory of a tensor, which can be on another device.
fn view_of(numbers: &Bound<'_, PyAny>, name: &'static str) -> PyResult<View> {
    match View::of_argument(numbers, name) {
        // It is a tensor, but not in this memory, or PyTorch keeps it for its gradient.
        Err(error) if !error.is_instance_of::<PyTypeError>(numbers.py()) => View::fetch(numbers),
        answer => answer,
    }
}

/// The bytes of a tensor as if it were contiguous.
fn bytes_of(view: &View) -> Result<std::borrow::Cow<'_, [u8]>> {
    if view.is_contiguous() {
        return Ok(view.native_bytes()?.into());
    }
    let size = view.shape().iter().product::<usize>() * view.dtype().size();
    let mut bytes = vec![0; size];
    view.copy_to(&mut bytes);
    Ok(bytes.into())
}

fn factors_of(numbers: Option<Bound<'_, PyAny>>, name: &'static str) -> PyResult<Vec<f32>> {
    let Some(numbers) = numbers else { return Ok(vec![]) };
    let view = view_of(&numbers, name)?;
    let bytes = bytes_of(&view)?;
    match view.dtype() {
        DType::Float32 => Ok(bytes.as_chunks().0.iter().map(|bytes| f32::from_ne_bytes(*bytes)).collect()),
        DType::Float64 => Ok(bytes.as_chunks().0.iter().map(|bytes| f64::from_ne_bytes(*bytes) as f32).collect()),
        dtype => Err(PyTypeError::new_err(format!("{name} has to be floats, and not {}", dtype.name()))),
    }
}

impl Wanted {
    /// Begin the file, now that its first samples are here.
    fn begin(self, view: &View) -> Result<write::Writer> {
        let (dtype, is_complex) = match view.dtype() {
            DType::Complex64 => (DType::Float32, true),
            dtype => (dtype, false),
        };
        let mut shape = view.shape().iter().map(|len| *len as u64).collect::<Vec<_>>();
        if is_complex {
            shape.push(2);
        }
        let (samples, polarizations, channels, parts) = match shape[..] {
            [samples, polarizations, channels] => (samples, polarizations, channels, 1),
            [samples, polarizations, channels, 2] => (samples, polarizations, channels, 2),
            _ => {
                return Err(Error::Argument(format!(
                    "a recording has the axes samples, polarizations and channels, and for voltages a last one with the \
                     real and the imaginary part, unless they are complex. These numbers have the shape {:?}",
                    view.shape()
                )));
            }
        };
        let mut new = New {
            format: self.format,
            polarizations,
            channels,
            parts,
            dtype,
            bits: self.bits.unwrap_or(dtype.size() as u64 * 8),
            step: self.step,
            start: self.start,
            frequencies: self.frequencies,
            headers: self.headers,
            block: 1,
        };
        if let (None, Some((like, bits))) = (self.bits, self.like)
            && like == dtype
        {
            let usual = std::mem::replace(&mut new.bits, bits);
            new.bits = if new.has() { bits } else { usual };
        }
        new.block = self.block.unwrap_or_else(|| new.best_block(samples));
        write::Writer::create(&self.path, new, self.replaces)
    }
}

#[pymethods]
impl Writer {
    /// Write more samples, as a tensor with the axes that `File` has. `scale` and `offset` have a number for each
    /// channel of each polarization, and `weights` one for each channel: they become `DAT_SCL`, `DAT_OFFS` and `DAT_WTS`
    /// of PSRFITS, and the other formats have none.
    #[pyo3(signature = (data, *, scale=None, offset=None, weights=None))]
    fn write(
        &self,
        data: &Bound<'_, PyAny>,
        scale: Option<Bound<'_, PyAny>>,
        offset: Option<Bound<'_, PyAny>>,
        weights: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let view = view_of(data, "data")?;
        let factors = Factors {
            scales: factors_of(scale, "scale")?,
            offsets: factors_of(offset, "offset")?,
            weights: factors_of(weights, "weights")?,
        };
        away(data.py(), || {
            let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            if let State::Open(writer) = &*state {
                writer.check(view.shape(), view.dtype())?;
            }
            // After any other error, nobody can go on: some of the samples may be in the file.
            let mut writer = match std::mem::replace(&mut *state, State::Closed) {
                State::Begun(wanted) => Box::new(wanted.begin(&view)?),
                State::Open(writer) => writer,
                State::Closed => return Err(Error::Argument("this file is closed".into())),
            };
            writer.append(&bytes_of(&view)?, factors)?;
            *state = State::Open(writer);
            Ok(())
        })
    }

    /// Complete the file and give it its name.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        away(py, || {
            let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            match std::mem::replace(&mut *state, State::Closed) {
                State::Begun(_) => Err(Error::Argument("there are no samples to write".into())),
                State::Open(writer) => writer.finish(),
                State::Closed => Ok(()),
            }
        })
    }

    fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    #[pyo3(signature = (kind, _error, _trace))]
    fn __exit__(
        &self,
        py: Python<'_>,
        kind: Option<Bound<'_, PyAny>>,
        _error: Option<Bound<'_, PyAny>>,
        _trace: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if kind.is_none() {
            return self.close(py);
        }
        away(py, || {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = State::Closed;
            Ok(())
        })
    }
}

/// Begin a new recording, whose samples come later with `Writer.write`.
///
/// The ending of `path` says what file it is, or `format` does: "sigproc" (.fil and .tim), "psrfits" (.fits and .sf),
/// "guppi" (.raw), "dada", "vdif", or "hdf5" (.h5) for a filterbank as those of Breakthrough Listen, packed without
/// loss. VDIF needs a `start`, and has the numbers from 0 to 2^bits - 1 that `File` reads from it. "presto" (.dat) is
/// for a time series of a single channel, and writes its header into `.inf` beside it. There, `frequencies` are those of
/// the channels that were added up, and `header={"DM": …}` says how.
///
/// `step` is in seconds, and `frequencies` has the middle of each channel in MHz. `start` is when the first sample began:
/// a day, as a modified Julian date, and the seconds since then, or a single such date with less precision. All of these
/// come from the file `like` if they are not given, and also the values in the headers if it has the same format, or if
/// one is "sigproc" and the other one "hdf5".
/// `header` and `subint_header` have more of those. What they say about the shape, the type and the times of the numbers
/// is not used, because the numbers themselves and these arguments say so.
///
/// The numbers have the `bits` of their type if nothing else is given. `block` is how many samples are in a row of
/// PSRFITS, in a block of GUPPI, in a frame of VDIF or in a chunk of HDF5.
#[pyfunction]
#[pyo3(signature = (path, *, like=None, step=None, frequencies=None, start=None, bits=None, header=None,
                    subint_header=None, block=None, format=None, overwrite=false))]
#[expect(clippy::too_many_arguments, reason = "they have names in Python")]
pub fn create(
    path: PathBuf,
    like: Option<Bound<'_, File>>,
    step: Option<f64>,
    frequencies: Option<Vec<f64>>,
    start: Option<Bound<'_, PyAny>>,
    bits: Option<u64>,
    header: Option<Bound<'_, PyDict>>,
    subint_header: Option<Bound<'_, PyDict>>,
    block: Option<u64>,
    format: Option<String>,
    overwrite: bool,
) -> PyResult<Writer> {
    let wrong = |text: &str| Err(PyValueError::new_err(text.to_owned()));
    let ending = path.extension().and_then(|ending| ending.to_str());
    let Some(format) = format.as_deref().or(ending).and_then(Format::of) else {
        return wrong(
            "format has to be \"sigproc\", \"psrfits\", \"guppi\", \"dada\", \"vdif\", \"presto\" or \"hdf5\", if the name does not say so",
        );
    };
    if matches!(format, Format::Mark5b | Format::Mark4) {
        return Err(Error::Unsupported(format!("nothing here writes {}", format.name())).into());
    }
    let like: Option<&Layout> = like.as_ref().map(|file| &*file.get().recording.layout);
    let Some(step) = step.or(like.and_then(|like| like.step)) else {
        return wrong("step has to say how many seconds are between two samples");
    };
    let frequencies = match (frequencies, like) {
        (Some(all), _) => Frequencies::listed(all),
        (None, Some(like)) => like.frequencies.clone(),
        (None, None) => Frequencies::Unknown,
    };
    let start = start.map(|start| moment_of(&start)).transpose()?.or(like.and_then(|like| like.start));
    let mut headers = [vec![], vec![]];
    if let Some(like) = like.filter(|like| like.format == format) {
        for (header, like) in headers.iter_mut().zip(&like.headers) {
            header.clone_from(&like.0);
        }
        // Nobody can know whether the numbers are to have it still.
        let zero = like.headers.get(1).and_then(|header| header.float("ZERO_OFF")).unwrap_or(0.0);
        let is_given = subint_header.as_ref().is_some_and(|header| header.contains("ZERO_OFF").unwrap_or(false));
        if zero != 0.0 && !is_given {
            return wrong(&format!(
                "the other file has numbers with a ZERO_OFF of {zero}. subint_header has to say which one the new \
                 numbers have, such as {{\"ZERO_OFF\": 0}}"
            ));
        }
    }
    // These two have the same names.
    match like.map(|like| (like.format, format, &like.headers[0])) {
        Some((Format::Sigproc, Format::Hdf5, header)) => headers[0] = hdf5::from_sigproc(header),
        Some((Format::Hdf5, Format::Sigproc, header)) => headers[0] = hdf5::to_sigproc(header),
        Some((Format::Sigproc, Format::Presto, header)) => headers[0] = presto::from_sigproc(header),
        _ => (),
    }
    if format != Format::Psrfits && subint_header.is_some() {
        return wrong("only PSRFITS has a subint_header");
    }
    for (header, more) in headers.iter_mut().zip([header, subint_header]) {
        add(header, more.as_ref())?;
    }
    // The bins of folded data and lost samples have no place in these files.
    if like.is_some_and(|like| like.last == Last::Bins) {
        return wrong("folded data have no samples, so a recording cannot be like them");
    }
    let like = like.map(|like| (like.dtype, like.bits));
    let wanted = Wanted { path, replaces: overwrite, format, step, start, frequencies, bits, like, headers, block };
    Ok(Writer(Mutex::new(State::Begun(Box::new(wanted)))))
}
