//! Reads windows of time and channels.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::{Array, DType, Error, Result, pool};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, each_part, swap};

use crate::header::{Column, Layout};

/// A thread reads about so many bytes at a time.
const PART: u64 = 1 << 20;
/// Bytes between two samples that are read as well if there are fewer.
const GAP: u64 = 1 << 14;

/// A file with its header.
pub struct Open {
    pub origin: Arc<dyn Origin>,
    pub layout: Arc<Layout>,
}

/// Some indices of an axis. `step` counts from the one to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    pub start: u64,
    pub count: usize,
    pub step: u64,
}

impl Axis {
    fn indices(self) -> impl Iterator<Item = u64> {
        (0..self.count as u64).map(move |i| self.start + i * self.step)
    }
}

/// Samples, polarizations, channels and bins.
pub type Part = [Axis; 4];

/// What the numbers become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numbers {
    /// Those in the file, of which one with few bits takes a byte.
    Raw,
    /// Floats of 32 bits, after the scales and offsets that the file has for each channel, if it has any.
    Scaled {
        /// Also times the weight of each channel.
        is_weighted: bool,
    },
}

fn len(part: &Part) -> usize {
    part.iter().map(|axis| axis.count).product()
}

/// Read boxes of the same shape, one behind the other in memory. All indices have to be within the file.
pub fn read(open: &Open, boxes: &[Part], shape: &[usize], numbers: Numbers) -> Result<Array> {
    let layout = &*open.layout;
    let dtype = if numbers == Numbers::Raw { layout.dtype } else { DType::Float32 };
    let mut array = Array::new(dtype, shape)?;
    let sample = layout.numbers(1).expect("the layout was checked");
    let mut parts = vec![];
    for one in boxes.iter().filter(|part| len(part) > 0) {
        // The time takes the bytes that are read, and those that are written.
        let row = len(one) / one[0].count * dtype.size();
        let cost = (sample * one[0].step.min(GAP / sample + 1)).max(row as u64);
        let at_once = usize::try_from(PART / cost).unwrap_or(1).max(1);
        for first in (0..one[0].count).step_by(at_once) {
            let mut part = *one;
            part[0].start += first as u64 * one[0].step;
            part[0].count = at_once.min(one[0].count - first);
            parts.push(part);
        }
    }
    let mut rest = array.bytes_mut();
    let mut jobs = Vec::with_capacity(parts.len());
    for part in &parts {
        jobs.push((part, rest.split_off_mut(..len(part) * dtype.size()).expect("the boxes fill the shape")));
    }
    let ask = |i: usize| each_run(layout, parts[i][0], |bytes, _| open.origin.prepare(bytes));
    each_part(jobs, PART as usize, pool::available(), ask, |(part, out)| match numbers {
        Numbers::Raw => raw(open, part, out),
        Numbers::Scaled { is_weighted } => scaled(open, part, is_weighted, out),
    })?;
    Ok(array)
}

/// Calls `take` with samples that are read together: their bytes, and which of the indices they are.
fn each_run(layout: &Layout, time: Axis, mut take: impl FnMut(Range<u64>, Range<usize>)) {
    let sample = layout.numbers(1).expect("the layout was checked");
    let place = |t: u64| layout.at + t / layout.samples * layout.row + t % layout.samples * sample;
    let is_sparse = time.step.saturating_mul(sample) > GAP;
    let mut i = 0;
    while i < time.count {
        let t = time.start + i as u64 * time.step;
        // As many as this row of the file has.
        let left = (layout.samples - t % layout.samples).div_ceil(time.step);
        let count = if is_sparse { 1 } else { (time.count - i).min(usize::try_from(left).unwrap_or(usize::MAX)) };
        let last = t + (count as u64 - 1) * time.step;
        take(place(t)..place(last) + sample, i..i + count);
        i += count;
    }
}

thread_local! {
    /// Memory that the next part needs as well.
    static BYTES: RefCell<Vec<u8>> = const { RefCell::new(vec![]) };
    static NUMBERS: RefCell<Vec<u8>> = const { RefCell::new(vec![]) };
}

fn room(bytes: &mut Vec<u8>, len: usize) -> Result<&mut [u8]> {
    if bytes.len() < len {
        bytes.try_reserve(len - bytes.len()).map_err(|_| Error::Memory(format!("there is no room for {len} bytes")))?;
        bytes.resize(len, 0);
    }
    Ok(&mut bytes[..len])
}

fn raw(open: &Open, part: &Part, out: &mut [u8]) -> Result<()> {
    if open.layout.bits < 8 {
        return few_bits(open, part, out);
    }
    let Open { origin, layout } = open;
    let size = layout.dtype.size();
    let swapped = (size > 1 && layout.is_big != cfg!(target_endian = "big")).then_some(size);
    let mut gather = Gather::new(origin, Encoding::Plain { size, swapped }, Goal::Read(out));
    let [time, inner @ ..] = part;
    // The numbers from one index of each axis to the next one, in the file.
    let mut strides = [1; 3];
    for axis in (0..2).rev() {
        strides[axis] = strides[axis + 1] * layout.shape[axis + 2];
    }
    let sample = strides[0] * layout.shape[1];
    let first: u64 = inner.iter().zip(strides).map(|(axis, stride)| axis.start * stride).sum();
    let mut done = Ok(());
    each_run(layout, *time, |bytes, indices| {
        let mut block = Block::run(bytes.start, first, 0, 1);
        let mut len = 1;
        for (axis, stride) in inner.iter().zip(strides).rev() {
            block.repeat(axis.count, stride * axis.step, len);
            len *= axis.count;
        }
        block.repeat(indices.len(), sample * time.step, len);
        block.to = indices.start * len;
        if done.is_ok() {
            done = gather.add(block);
        }
    });
    done?;
    gather.finish()
}

/// Numbers of 1, 2 or 4 bits.
fn few_bits(open: &Open, part: &Part, out: &mut [u8]) -> Result<()> {
    let layout = &*open.layout;
    let [time, polarizations, channels, _] = *part;
    let sample = layout.numbers(1).expect("the layout was checked");
    let mut done = Ok(());
    let row = len(part) / time.count;
    BYTES.with_borrow_mut(|room| {
        each_run(layout, time, |bytes, indices| {
            if done.is_err() {
                return;
            }
            let out = &mut out[indices.start * row..indices.end * row];
            done = bytes_of(open, bytes, room).map(|bytes| {
                let mut out = out.chunks_exact_mut(channels.count);
                for i in 0..indices.len() as u64 {
                    let bytes = &bytes[(i * time.step * sample) as usize..][..sample as usize];
                    for polarization in polarizations.indices() {
                        let first = polarization * layout.shape[2] + channels.start;
                        let out = out.next().expect("there is one for each");
                        unpack(bytes, first as usize, channels.step as usize, layout.bits, layout.is_big, out);
                    }
                }
            });
        });
    });
    done
}

fn bytes_of<'a>(open: &'a Open, range: Range<u64>, memory: &'a mut Vec<u8>) -> Result<&'a [u8]> {
    if let Some(bytes) = open.origin.view(range.clone()) {
        return Ok(bytes);
    }
    let bytes = room(memory, (range.end - range.start) as usize)?;
    open.origin.read_at(bytes, range.start)?;
    Ok(bytes)
}

/// Numbers from the one with the number `first` on, each with a byte of its own.
fn unpack(bytes: &[u8], first: usize, step: usize, bits: u64, is_big: bool, out: &mut [u8]) {
    match (bits, is_big) {
        (1, true) => spread::<8>(bytes, first, step, out, |byte| {
            [
                byte >> 7,
                byte >> 6 & 1,
                byte >> 5 & 1,
                byte >> 4 & 1,
                byte >> 3 & 1,
                byte >> 2 & 1,
                byte >> 1 & 1,
                byte & 1,
            ]
        }),
        (1, false) => spread::<8>(bytes, first, step, out, |byte| {
            [
                byte & 1,
                byte >> 1 & 1,
                byte >> 2 & 1,
                byte >> 3 & 1,
                byte >> 4 & 1,
                byte >> 5 & 1,
                byte >> 6 & 1,
                byte >> 7,
            ]
        }),
        (2, true) => {
            spread::<4>(bytes, first, step, out, |byte| [byte >> 6, byte >> 4 & 3, byte >> 2 & 3, byte & 3]);
        }
        (2, false) => {
            spread::<4>(bytes, first, step, out, |byte| [byte & 3, byte >> 2 & 3, byte >> 4 & 3, byte >> 6]);
        }
        (_, true) => spread::<2>(bytes, first, step, out, |byte| [byte >> 4, byte & 15]),
        (_, false) => spread::<2>(bytes, first, step, out, |byte| [byte & 15, byte >> 4]),
    }
}

/// `N` is how many numbers a byte has.
fn spread<const N: usize>(bytes: &[u8], first: usize, step: usize, out: &mut [u8], split: impl Fn(u8) -> [u8; N]) {
    let one = |i: usize| split(bytes[i / N])[i % N];
    if step > 1 {
        out.iter_mut().enumerate().for_each(|(i, out)| *out = one(first + i * step));
        return;
    }
    // Up to the next whole byte, all whole bytes, and the rest.
    let (head, rest) = out.split_at_mut((first.next_multiple_of(N) - first).min(out.len()));
    head.iter_mut().enumerate().for_each(|(i, out)| *out = one(first + i));
    let start = first + head.len();
    let (whole, tail) = rest.as_chunks_mut::<N>();
    let tail_start = start + whole.len() * N;
    bytes[(start / N).min(bytes.len())..].iter().zip(whole).for_each(|(byte, out)| *out = split(*byte));
    tail.iter_mut().enumerate().for_each(|(i, out)| *out = one(tail_start + i));
}

/// The columns of a row that have a number for each channel.
struct Factors {
    scales: Option<Vec<f32>>,
    offsets: Option<Vec<f32>>,
    weights: Option<Vec<f32>>,
}

impl Factors {
    fn of(open: &Open, row: u64, is_weighted: bool) -> Result<Factors> {
        let layout = &*open.layout;
        let (Some(scales), Some((table, ..))) = (&layout.scales, &layout.table) else {
            return Ok(Factors { scales: None, offsets: None, weights: None });
        };
        let read = |column: &Option<Column>, count: u64| {
            let Some(column) = column else { return Ok(None) };
            let at = table + row * layout.row + column.at;
            let bytes = open.origin.read_range(at..at + 4 * count)?;
            Ok::<_, Error>(Some(bytes.as_chunks().0.iter().map(|bytes| f32::from_be_bytes(*bytes)).collect()))
        };
        let [_, polarizations, channels, _] = layout.shape;
        Ok(Factors {
            scales: read(&scales.scale, polarizations * channels)?,
            offsets: read(&scales.offset, polarizations * channels)?,
            weights: if is_weighted { read(&scales.weight, channels)? } else { None },
        })
    }
}

fn scaled(open: &Open, part: &Part, is_weighted: bool, out: &mut [u8]) -> Result<()> {
    let layout = &*open.layout;
    let [time, polarizations, channels, bins] = *part;
    let zero = layout.scales.as_ref().map_or(0.0, |scales| scales.zero);
    let count = len(part);
    let row = count / time.count;
    NUMBERS.with_borrow_mut(|numbers| {
        let numbers = room(numbers, count * layout.dtype.size())?;
        raw(open, part, numbers)?;
        into_floats(numbers, layout.dtype, out);
        let mut known: Option<(u64, Factors)> = None;
        for (t, out) in time.indices().zip(out.chunks_exact_mut(row * 4)) {
            let number = t / layout.samples;
            if known.as_ref().is_none_or(|(before, _)| *before != number) {
                known = Some((number, Factors::of(open, number, is_weighted)?));
            }
            let factors = &known.as_ref().expect("it was made just now").1;
            for (polarization, out) in
                polarizations.indices().zip(out.chunks_exact_mut(channels.count * bins.count * 4))
            {
                scale(out, factors, zero, polarization * layout.shape[2], channels, bins.count);
            }
        }
        Ok(())
    })
}

/// One polarization of a sample. `first` is the place of its first channel among the scales.
fn scale(out: &mut [u8], factors: &Factors, zero: f32, first: u64, channels: Axis, bins: usize) {
    let pick = |numbers: &Option<Vec<f32>>, i: u64, otherwise| {
        numbers.as_ref().map_or(otherwise, |numbers| numbers[i as usize])
    };
    let out = out.as_chunks_mut::<4>().0;
    let change = |out: &mut [u8; 4], [scale, offset, weight]: [f32; 3]| {
        // Scale and offset can be large and nearly cancel each other. Floats of 32 bits would lose most digits then.
        let number = (f64::from(f32::from_ne_bytes(*out)) - f64::from(zero)) * f64::from(scale) + f64::from(offset);
        *out = ((number * f64::from(weight)) as f32).to_ne_bytes();
    };
    // Nearly all windows have each channel once, and then the loop is one that the compiler can make quick.
    if let ([Some(scales), Some(offsets)], 1, 1) = ([&factors.scales, &factors.offsets], channels.step, bins) {
        let start = (first + channels.start) as usize;
        let both = scales[start..].iter().zip(&offsets[start..]);
        match &factors.weights {
            None => out.iter_mut().zip(both).for_each(|(out, (scale, offset))| change(out, [*scale, *offset, 1.0])),
            Some(weights) => {
                let all = both.zip(&weights[channels.start as usize..]);
                out.iter_mut()
                    .zip(all)
                    .for_each(|(out, ((scale, offset), weight))| change(out, [*scale, *offset, *weight]));
            }
        }
        return;
    }
    for (channel, out) in channels.indices().zip(out.chunks_exact_mut(bins)) {
        let numbers = [
            pick(&factors.scales, first + channel, 1.0),
            pick(&factors.offsets, first + channel, 0.0),
            pick(&factors.weights, channel, 1.0),
        ];
        out.iter_mut().for_each(|out| change(out, numbers));
    }
}

/// Every number of these types is one of the floats too.
fn into_floats(numbers: &[u8], dtype: DType, out: &mut [u8]) {
    fn each<const N: usize>(numbers: &[u8], out: &mut [u8], make: impl Fn([u8; N]) -> f32) {
        let both = numbers.as_chunks::<N>().0.iter().zip(out.as_chunks_mut::<4>().0);
        both.for_each(|(number, out)| *out = make(*number).to_ne_bytes());
    }
    match dtype {
        DType::UInt8 => each(numbers, out, |[byte]: [u8; 1]| byte.into()),
        DType::Int8 => each(numbers, out, |bytes| i8::from_ne_bytes(bytes).into()),
        DType::UInt16 => each(numbers, out, |bytes| u16::from_ne_bytes(bytes).into()),
        DType::Int16 => each(numbers, out, |bytes| i16::from_ne_bytes(bytes).into()),
        _ => out.copy_from_slice(numbers),
    }
}

/// A whole column of the table SUBINT, with a row for each of its rows.
pub fn column(open: &Open, name: &str) -> Result<Array> {
    let layout = &*open.layout;
    let missing = || Error::Argument(format!("this file has no table with a column {name:?}"));
    let (at, columns, rows) = layout.table.as_ref().ok_or_else(missing)?;
    let column = columns.iter().find(|column| column.name.eq_ignore_ascii_case(name)).ok_or_else(missing)?;
    let Some(dtype) = column.dtype().filter(|_| !column.is_scaled) else {
        return Err(Error::Unsupported(format!("the column {name} has no plain numbers")));
    };
    let count = |len: u64| usize::try_from(len).map_err(|_| Error::Memory("this is too large".into()));
    let mut array = Array::new(dtype, &[count(*rows)?, count(column.count)?])?;
    let len = count(column.count)? * dtype.size();
    if len > 0 {
        let out = array.bytes_mut();
        for (row, out) in (0..*rows).zip(out.chunks_exact_mut(len)) {
            open.origin.read_at(out, at + row * layout.row + column.at)?;
        }
        if cfg!(target_endian = "little") {
            swap(out, (dtype.size() > 1).then_some(dtype.size()));
        }
    }
    Ok(array)
}
