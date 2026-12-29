//! What an index of Python selects.

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PyList, PySlice, PyTuple};

use crate::read::Axis;

/// Boxes of the same shape, which follow each other along the first axis of `shape`, if there can be several.
#[derive(Clone)]
pub struct Selection {
    pub boxes: Vec<Vec<Axis>>,
    pub shape: Vec<usize>,
}

fn all(len: u64) -> Axis {
    Axis { start: 0, count: len as usize, step: 1 }
}

impl Selection {
    /// `key` is what somebody writes in the brackets behind an array.
    pub fn of(key: &Bound<'_, PyAny>, lens: &[u64]) -> PyResult<Selection> {
        let picks: Vec<_> = match key.cast::<PyTuple>() {
            Ok(items) => items.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        let mut gaps = picks.iter().enumerate().filter(|(_, pick)| pick.is_instance_of::<PyEllipsis>()).map(|(i, _)| i);
        let gap = gaps.next();
        if gaps.next().is_some() {
            return Err(PyIndexError::new_err("an index can have one ellipsis"));
        }
        let count = picks.len() - usize::from(gap.is_some());
        let Some(missing) = lens.len().checked_sub(count) else {
            let text = format!("the index has {count} axes, and the array has {}", lens.len());
            return Err(PyIndexError::new_err(text));
        };
        let gap = gap.unwrap_or(count);
        let (mut axes, mut shape) = (vec![], vec![]);
        // The numbers of a list, and the axis they are for.
        let mut listed: Option<(usize, Vec<u64>)> = None;
        for (axis, &len) in lens.iter().enumerate() {
            let pick = match axis {
                _ if axis < gap => &picks[axis],
                _ if axis < gap + missing => {
                    axes.push(all(len));
                    shape.push(len as usize);
                    continue;
                }
                _ => &picks[axis - missing + 1],
            };
            if let Ok(slice) = pick.cast::<PySlice>() {
                let range = slice.indices(len as isize)?;
                if range.step < 1 {
                    return Err(PyValueError::new_err("the step of a slice has to be positive"));
                }
                axes.push(Axis { start: range.start as u64, count: range.slicelength, step: range.step as u64 });
                shape.push(range.slicelength);
            } else if let Some(number) = whole(pick)? {
                axes.push(Axis { start: inside(number, len, axis)?, count: 1, step: 1 });
            } else {
                if listed.is_some() || !shape.is_empty() {
                    return Err(PyIndexError::new_err(
                        "an index can have one list, with only numbers in front of it. Read more, and use the list \
                         after that",
                    ));
                }
                let numbers = list(pick, len, axis)?;
                shape.push(numbers.len());
                listed = Some((axis, numbers));
                axes.push(all(1));
            }
        }
        let boxes = match listed {
            None => vec![axes],
            Some((axis, numbers)) => {
                let mut boxes: Vec<Vec<Axis>> = vec![];
                for start in numbers {
                    // Rows that follow each other are one box. All others have the same shape in memory anyway.
                    match boxes.last_mut().map(|last| &mut last[axis]) {
                        Some(last) if last.start + last.count as u64 == start => last.count += 1,
                        _ => {
                            axes[axis].start = start;
                            boxes.push(axes.clone());
                        }
                    }
                }
                boxes
            }
        };
        Ok(Selection { boxes, shape })
    }

    /// Boxes that begin at these places, each with as many indices on the last of its axes as `size` says.
    pub fn crops(starts: &Bound<'_, PyAny>, size: &[u64], lens: &[u64]) -> PyResult<Selection> {
        let starts = plain(starts)?;
        let rows: Vec<Vec<i64>> = match starts.extract::<Vec<i64>>() {
            // A plain list has the starts on one axis.
            Ok(numbers) if !numbers.is_empty() => numbers.into_iter().map(|number| vec![number]).collect(),
            _ => starts.extract()?,
        };
        let axes = rows.first().map_or(size.len(), Vec::len);
        if rows.iter().any(|row| row.len() != axes) {
            return Err(PyValueError::new_err("all rows of starts have the same length"));
        }
        if axes == 0 || axes > lens.len() || size.len() > axes {
            return Err(PyValueError::new_err(format!(
                "a start on {axes} axes and a size of {} do not fit an array with {} axes",
                size.len(),
                lens.len()
            )));
        }
        let single = axes - size.len();
        let mut boxes = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut one = Vec::with_capacity(lens.len());
            for (axis, &len) in lens.iter().enumerate() {
                one.push(match row.get(axis) {
                    None => all(len),
                    Some(&start) if axis < single => Axis { start: inside(start, len, axis)?, count: 1, step: 1 },
                    Some(&start) => {
                        let count = size[axis - single];
                        if start < 0 || (start as u64).checked_add(count).is_none_or(|end| end > len) {
                            return Err(PyIndexError::new_err(format!(
                                "a box from {start} on with the length {count} leaves axis {axis}, which has the \
                                 length {len}"
                            )));
                        }
                        Axis { start: start as u64, count: count as usize, step: 1 }
                    }
                });
            }
            boxes.push(one);
        }
        let mut shape = vec![rows.len()];
        shape.extend(size.iter().chain(&lens[axes..]).map(|&len| len as usize));
        Ok(Selection { boxes, shape })
    }
}

/// Tensors and arrays of any library as lists.
fn plain<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if object.is_instance_of::<PyList>() || !object.hasattr("tolist")? {
        return Ok(object.clone());
    }
    object.call_method0("tolist")
}

/// A whole number, or None if it is something with several of them.
fn whole(pick: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    if pick.is_exact_instance_of::<PyInt>() {
        return Ok(Some(pick.extract().map_err(|_| PyIndexError::new_err("a number of the index is too large"))?));
    }
    if pick.is_none() || pick.is_instance_of::<PyBool>() {
        return Err(wrong());
    }
    if pick.is_instance_of::<PyList>() || pick.getattr_opt("ndim")?.is_some_and(|axes| axes.gt(0).unwrap_or(true)) {
        return Ok(None);
    }
    Ok(pick.extract().ok())
}

fn wrong() -> PyErr {
    PyTypeError::new_err("an index has numbers, slices, and lists or tensors of numbers")
}

/// Counts from the end if it is negative.
fn inside(number: i64, len: u64, axis: usize) -> PyResult<u64> {
    let place = if number < 0 { number + len as i64 } else { number };
    if place < 0 || place as u64 >= len {
        return Err(PyIndexError::new_err(format!("{number} is not on axis {axis}, which has the length {len}")));
    }
    Ok(place as u64)
}

/// The indices in a list or a tensor, or those where a mask is true.
fn list(pick: &Bound<'_, PyAny>, len: u64, axis: usize) -> PyResult<Vec<u64>> {
    let items = plain(pick)?;
    let items: Vec<Bound<'_, PyAny>> = items.try_iter().map_err(|_| wrong())?.collect::<PyResult<_>>()?;
    if items.first().is_some_and(|item| item.is_instance_of::<PyBool>()) {
        let mask: Vec<bool> = items.iter().map(|item| item.extract()).collect::<PyResult<_>>()?;
        if mask.len() as u64 != len {
            let text = format!("the mask for axis {axis} has {} entries, and the axis has {len}", mask.len());
            return Err(PyIndexError::new_err(text));
        }
        return Ok((0..).zip(mask).filter(|(_, is_wanted)| *is_wanted).map(|(i, _)| i).collect());
    }
    items.iter().map(|item| inside(whole(item)?.ok_or_else(wrong)?, len, axis)).collect()
}
