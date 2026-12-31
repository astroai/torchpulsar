//! The sums of shifted channels, for `torchpulsar.ops`.

use bolide_base::python::{Library, View};
use bolide_base::{Array, DType, Error};
use bolide_far::python::away;
use pyo3::prelude::*;

use crate::shifts::{TOGETHER, Tile};

/// How to add channels that are shifted in time, for many dispersion measures at once. `torchpulsar.ops` needs this for
/// tensors in the memory of this computer, and the plan also for those on other devices.
#[pyclass(frozen, module = "torchpulsar._native")]
pub struct Shifts(crate::shifts::Shifts);

/// The channels of a group, its rows as three lists, the lengths of its steps, and the ends as two lists.
type Group = (Vec<usize>, [Vec<i64>; 3], Vec<usize>, [Vec<i64>; 2]);

impl Shifts {
    fn groups(tile: &Tile) -> Vec<Group> {
        let groups = tile.groups.iter().map(|group| {
            let rows = group.rows.iter();
            let rows = [
                rows.clone().map(|row| row.one.into()).collect(),
                rows.clone().map(|row| row.other.into()).collect(),
                rows.map(|row| row.shift).collect(),
            ];
            let (ends, shifts) = group.ends.iter().map(|(row, shift)| (i64::from(*row), *shift)).unzip();
            (group.channels.clone(), rows, group.steps.clone(), [ends, shifts])
        });
        groups.collect()
    }
}

#[pymethods]
impl Shifts {
    /// `delays` has whole numbers, with a row for each dispersion measure and a column for each channel. So many
    /// dispersion measures share their work.
    #[new]
    #[pyo3(signature = (delays, together=TOGETHER))]
    fn new(py: Python<'_>, delays: &Bound<'_, PyAny>, together: usize) -> PyResult<Shifts> {
        let delays = View::of_argument(delays, "delays")?;
        away(py, || {
            let &[_, channels] = delays.shape() else {
                return Err(Error::Argument("delays have two axes".into()));
            };
            Ok(Shifts(crate::shifts::Shifts::new(delays.numbers::<i64>()?, channels, together)?))
        })
    }

    /// The plan: the first dispersion measure of each part, and its groups. Rows are numbered from the channels of a
    /// group on, and each is `one + other[shift:]`.
    #[getter]
    fn parts(&self) -> Vec<(usize, Vec<Group>)> {
        self.0.tiles.iter().map(|tile| (tile.sums.start, Shifts::groups(tile))).collect()
    }

    /// Items with rows of `length` for each dispersion measure, from items with a row for each channel. `spread` goes
    /// the other way, as gradients do.
    #[pyo3(signature = (numbers, length, *, spread=false))]
    fn add<'py>(&self, numbers: &Bound<'py, PyAny>, length: usize, spread: bool) -> PyResult<Bound<'py, PyAny>> {
        let py = numbers.py();
        let numbers = View::of_argument(numbers, "numbers")?;
        let array = away(py, || {
            let &[items, _, samples] = numbers.shape() else {
                return Err(Error::Argument("numbers have three axes".into()));
            };
            let numbers = numbers.numbers::<f32>()?;
            let rows = if spread { self.0.channels() } else { self.0.sums() };
            let mut array = Array::new(DType::Float32, &[items, rows, length])?;
            let out = array.numbers_mut::<f32>();
            if spread {
                self.0.spread(numbers, samples, out, length)?;
            } else {
                self.0.add(numbers, samples, out, length)?;
            }
            Ok(array)
        })?;
        array.into_python(py, Library::PyTorch)
    }
}
