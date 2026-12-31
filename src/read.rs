//! Reads windows of time and channels.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

pub use bolide_base::index::Span;
use bolide_base::{Array, DType, Error, Result, pool};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, Repeat, each_part, scatter, swap};
use torchhdf5::Dataset;

use crate::formats::hdf5;
use crate::formats::mark4::Tracks;
use crate::frames::{Found, Frames, Kind};
use crate::header::unsupported;
use crate::layout::{Blocks, Column, Last, Layout, Levels, Scales};

/// A thread reads about so many bytes at a time.
const PART: u64 = 1 << 20;
/// Bytes between two pieces that are read as well if there are fewer.
const GAP: u64 = 1 << 14;
/// If a channel has its samples together, a part has at least so many bytes of each, but not more than `MOST` of all.
const TOGETHER: u64 = 1 << 16;
const MOST: u64 = 1 << 26;

/// The numbers of a tile take so many bytes in memory.
const TILE: usize = 1 << 15;
/// If a box has only one of so many numbers with few bits, each is read alone, and the others are not unpacked.
const SPARSE: usize = 8;

/// A file with its header.
#[derive(Clone)]
pub struct Open {
    pub origin: Arc<dyn Origin>,
    pub layout: Arc<Layout>,
    /// The numbers, if it is a file of HDF5.
    pub data: Option<Dataset>,
    /// What errors call it.
    pub name: Arc<str>,
}

impl Open {
    /// What somebody has asked for in the wrong way is not a matter of the file.
    pub fn at(&self, error: Error) -> Error {
        crate::file::at(error, &self.name)
    }
}

/// Which places of a span, counted from its first one, lie within such a range.
pub fn within(span: Span, range: Range<u64>) -> Range<usize> {
    let first = |place: u64| (place.saturating_sub(span.start).div_ceil(span.step)).min(span.count as u64) as usize;
    let (start, end) = (first(range.start), first(range.end));
    start..end.max(start)
}

/// Some of the places of a span, counted from its first one.
pub fn part(span: Span, which: Range<usize>) -> Span {
    Span { start: span.start + which.start as u64 * span.step, count: which.len(), step: span.step }
}

/// Samples, polarizations, channels, and bins or parts.
pub type Part = [Span; 4];

/// What the numbers become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numbers {
    /// Those in the file, of which one with few bits takes a byte.
    Raw,
    /// Floats of 32 bits, after the scales and offsets that the file has for each channel, if it has any. Voltages with
    /// two parts become complex numbers of 64 bits.
    Scaled {
        /// Also times the weight of each channel.
        is_weighted: bool,
    },
}

impl Numbers {
    /// What tensors of them have.
    pub fn dtype(self, layout: &Layout) -> DType {
        match self {
            Numbers::Raw => layout.dtype,
            Numbers::Scaled { .. } if layout.last == Last::Parts => DType::Complex64,
            Numbers::Scaled { .. } => DType::Float32,
        }
    }

    /// The bytes of a number of the file in memory. A complex one has two of these.
    pub fn size(self, layout: &Layout) -> usize {
        if self == Numbers::Raw { layout.dtype.size() } else { 4 }
    }
}

pub fn len(part: &Part) -> usize {
    part.iter().map(|axis| axis.count).product()
}

/// A box in one of several files, and where it goes in memory.
pub struct Piece {
    pub file: usize,
    pub part: Part,
    /// So many numbers of the files are before it.
    pub at: usize,
}

/// Read boxes of the same shape, one behind the other in memory. All indices have to be within the file.
pub fn read(open: &Open, boxes: &[Part], shape: &[usize], numbers: Numbers) -> Result<Array> {
    let mut array = Array::new(numbers.dtype(&open.layout), shape)?;
    let mut at = 0;
    let mut pieces = vec![];
    for part in boxes {
        pieces.push(Piece { file: 0, part: *part, at });
        at += len(part);
    }
    read_into(std::slice::from_ref(open), &pieces, numbers, array.bytes_mut())?;
    Ok(array)
}

/// Read pieces of files whose numbers are alike. The pieces are in the order of the memory.
pub fn read_into(files: &[Open], pieces: &[Piece], numbers: Numbers, out: &mut [u8]) -> Result<()> {
    let mut jobs = vec![];
    let mut rest = out;
    let mut done = 0;
    let mut pieces = pieces.iter().filter(|piece| len(&piece.part) > 0).peekable();
    while let Some(piece) = pieces.next() {
        let open = &files[piece.file];
        let size = numbers.size(&open.layout);
        if let Some(data) = &open.data {
            // All that one file has at once, because several boxes can need the same chunk.
            let mut parts = vec![piece.part];
            let mut end = piece.at + len(&piece.part);
            while let Some(next) = pieces.next_if(|next| next.file == piece.file && next.at == end) {
                parts.push(next.part);
                end += len(&next.part);
            }
            rest.split_off_mut(..(piece.at - done) * size).expect("the pieces are in order");
            let out = rest.split_off_mut(..(end - piece.at) * size).expect("the pieces fit into the memory");
            hdf5::read(data, &parts, numbers.dtype(&open.layout), out).map_err(|error| open.at(error))?;
            done = end;
            continue;
        }
        let time = piece.part[0];
        let row = len(&piece.part) / time.count;
        let at_once = samples_at_once(&open.layout, &piece.part, row * size);
        rest.split_off_mut(..(piece.at - done) * size).expect("the pieces are in order");
        for first in (0..time.count).step_by(at_once) {
            let mut part = piece.part;
            part[0] = self::part(time, first..time.count.min(first + at_once));
            let out = rest.split_off_mut(..len(&part) * size).expect("the pieces fit into the memory");
            jobs.push((open, part, out));
        }
        done = piece.at + len(&piece.part);
    }
    let asked: Vec<_> = jobs.iter().map(|(open, part, _)| (*open, *part)).collect();
    let ask = |i: usize| {
        let (open, part) = &asked[i];
        each_range(&open.layout, part, |bytes| open.origin.prepare(bytes));
    };
    each_part(jobs, PART as usize, pool::available(), ask, |(open, part, out)| {
        match numbers {
            Numbers::Raw => raw(open, &part, out).and_then(|lost| match open.layout.levels {
                Levels::Table(_) if !lost.is_empty() => unsupported(
                    "some of these samples were lost, and no number of the file can say that. Read them with \
                     scaled=True, which gives 0",
                ),
                _ => Ok(()),
            }),
            Numbers::Scaled { is_weighted } => scaled(open, &part, is_weighted, out),
        }
        .map_err(|error| open.at(error))
    })
}

/// How many samples one thread reads at a time. `row` is the bytes in memory of one.
fn samples_at_once(layout: &Layout, part: &Part, row: usize) -> usize {
    let [time, _, channels, _] = part;
    let sample = layout.bytes(1).expect("the layout was checked").max(1);
    // The time takes the bytes that are read, and those that are written.
    let (read, least) = if is_by_channel(layout) {
        let sample = (layout.strides[0] * layout.bits).div_ceil(8);
        let least = (TOGETHER / sample.saturating_mul(time.step)).min(MOST / row as u64);
        (sample * channels.count as u64 * time.step.min(GAP), least)
    } else {
        (sample * time.step.min(GAP / sample + 1), 1)
    };
    usize::try_from((PART / read.max(row as u64)).max(least)).unwrap_or(1).max(1)
}

/// Whether each channel has its samples one behind the other.
fn is_by_channel(layout: &Layout) -> bool {
    matches!(layout.blocks, Blocks::Even { .. } | Blocks::Listed(_)) && layout.strides[0] < layout.strides[2]
}

/// Samples of a block, or some that no block has.
struct Run {
    /// The byte where the numbers of the block begin.
    block: Option<u64>,
    /// The first sample, counted from there.
    first: u64,
    /// Which of the wanted indices they are.
    indices: Range<usize>,
}

/// Calls `take` with the samples that are in the same block.
fn each_run(layout: &Layout, time: Span, mut take: impl FnMut(Run)) {
    let mut i = 0;
    while i < time.count {
        let t = time.start + i as u64 * time.step;
        let (block, first, left) = match &layout.blocks {
            Blocks::Even { at, apart, samples, count } => {
                let block = (t / samples).min(count - 1);
                let first = t - block * samples;
                let is_last = block == count - 1;
                (Some(at + block * apart), first, if is_last { u64::MAX } else { samples - first })
            }
            Blocks::Listed(places) => {
                let next = places.partition_point(|place| place.start <= t);
                let place = places[next - 1];
                match (t - place.start, places.get(next)) {
                    (first, _) if first < place.count => (Some(place.at), first, place.count - first),
                    (_, Some(next)) => (None, 0, next.start - t),
                    _ => unreachable!("the last block ends with the last sample"),
                }
            }
            Blocks::Frames(_) | Blocks::Chunks { .. } => unreachable!("these are found in another way"),
        };
        let count = usize::try_from(left.div_ceil(time.step)).unwrap_or(usize::MAX).min(time.count - i);
        take(Run { block, first, indices: i..i + count });
        i += count;
    }
}

/// An axis of a box: how often it goes on, and by how many numbers in the file and in memory.
#[derive(Clone, Copy)]
struct Step {
    axis: usize,
    count: usize,
    from: u64,
    to: usize,
}

/// The first number of a box within its block, and its axes, from the one that takes the smallest steps in the file on.
fn steps(layout: &Layout, part: &Part, first: u64, count: usize) -> (u64, [Step; 4]) {
    let [time, inner @ ..] = part;
    let mut from = first * layout.strides[0];
    let mut to = 1;
    let mut steps = [Step { axis: 0, count: 1, from: 0, to: 0 }; 4];
    for (i, axis) in inner.iter().enumerate().rev() {
        from += axis.start * layout.strides[i + 1];
        // The step of a single index can be any number.
        steps[i + 1] =
            Step { axis: i + 1, count: axis.count, from: layout.strides[i + 1].saturating_mul(axis.step), to };
        to *= axis.count;
    }
    steps[0] = Step { axis: 0, count, from: layout.strides[0].saturating_mul(time.step), to };
    steps.sort_by_key(|step| step.from);
    (from, steps)
}

/// So many numbers lie between the first one and the last one, with both.
fn extent(steps: &[Step]) -> u64 {
    steps.iter().fold(1, |all, step| all + (step.count as u64 - 1) * step.from)
}

/// Calls `take` with pieces of a box that are read together: the first number, its place in memory, and the axes.
fn each_piece(bits: u64, from: u64, to: usize, steps: &[Step], take: &mut dyn FnMut(u64, usize, &[Step])) {
    let Some((outer, inner)) = steps.split_last() else { return take(from, to, steps) };
    if outer.count == 1 {
        return each_piece(bits, from, to, inner, take);
    }
    if outer.from.saturating_sub(extent(inner)) * bits / 8 <= GAP {
        return take(from, to, steps);
    }
    for i in 0..outer.count {
        each_piece(bits, from + i as u64 * outer.from, to + i * outer.to, inner, take);
    }
}

/// The bytes that have so many numbers of a block.
fn bytes_of(block: u64, bits: u64, from: u64, count: u64) -> Range<u64> {
    block + from * bits / 8..block + ((from + count) * bits).div_ceil(8)
}

/// Calls `take` with all bytes that a box needs.
fn each_range(layout: &Layout, part: &Part, mut take: impl FnMut(Range<u64>)) {
    if let Blocks::Frames(frames) = &layout.blocks {
        return each_places(frames, part[0], |places, _| take(frames.bytes(places)));
    }
    each_run(layout, part[0], |run| {
        let Some(block) = run.block else { return };
        let (from, steps) = steps(layout, part, run.first, run.indices.len());
        each_piece(layout.bits, from, 0, &steps, &mut |from, _, steps| {
            take(bytes_of(block, layout.bits, from, extent(steps)));
        });
    });
}

thread_local! {
    /// Memory that the next part needs as well.
    static BYTES: RefCell<Vec<u8>> = const { RefCell::new(vec![]) };
    static NUMBERS: RefCell<Vec<u8>> = const { RefCell::new(vec![]) };
    static UNPACKED: RefCell<Vec<u8>> = const { RefCell::new(vec![]) };
}

fn room(bytes: &mut Vec<u8>, len: usize) -> Result<&mut [u8]> {
    if bytes.len() < len {
        bytes.try_reserve(len - bytes.len()).map_err(|_| Error::Memory(format!("there is no room for {len} bytes")))?;
        bytes.resize(len, 0);
    }
    Ok(&mut bytes[..len])
}

/// Samples that the file does not have, of one polarization or of all.
struct Lost {
    indices: Range<usize>,
    polarization: Option<usize>,
}

/// Write zeros for what is lost. Each number takes `size` bytes.
fn clear(out: &mut [u8], part: &Part, size: usize, lost: &[Lost]) {
    let polarization = part[2].count * part[3].count * size;
    for Lost { indices, polarization: which } in lost {
        for i in indices.clone() {
            let row = &mut out[i * part[1].count * polarization..][..part[1].count * polarization];
            match which {
                None => row.fill(0),
                Some(which) => row[which * polarization..][..polarization].fill(0),
            }
        }
    }
}

/// The numbers of the file, and 0 for those that are lost.
fn raw(open: &Open, part: &Part, out: &mut [u8]) -> Result<Vec<Lost>> {
    let mut lost = vec![];
    found(open, part, out, &mut lost)?;
    clear(out, part, open.layout.dtype.size(), &lost);
    Ok(lost)
}

/// Those that are there.
fn found(open: &Open, part: &Part, out: &mut [u8], lost: &mut Vec<Lost>) -> Result<()> {
    let Open { origin, layout, .. } = open;
    if let Blocks::Frames(frames) = &layout.blocks {
        return in_frames(open, frames, part, out, lost);
    }
    if layout.bits < 8 {
        return few_bits(open, part, out, lost);
    }
    let size = layout.dtype.size();
    let swapped = (size > 1 && layout.is_big != cfg!(target_endian = "big")).then_some(size);
    let encoding = Encoding::Plain { size, swapped };
    let row = len(part) / part[0].count;
    if is_by_channel(layout) && part[2].count > 1 {
        return by_channel(open, part, encoding, out, lost);
    }
    let mut gather = Gather::new(origin, encoding, Goal::Read(out));
    let mut done = Ok(());
    each_run(layout, part[0], |run| {
        let Some(bytes) = run.block else {
            lost.push(Lost { indices: run.indices, polarization: None });
            return;
        };
        if done.is_err() {
            return;
        }
        let (from, steps) = steps(layout, part, run.first, run.indices.len());
        let mut block = Block::run(bytes, from, run.indices.start * row, 1);
        steps.iter().for_each(|step| block.repeat(step.count, step.from, step.to));
        done = gather.add(block);
    });
    done?;
    gather.finish()
}

/// The same if each channel has its samples together. Neighbours in memory are far from each other in the file then. So
/// this first reads what it needs, and turns it in tiles that a cache has room for.
fn by_channel(open: &Open, part: &Part, encoding: Encoding, out: &mut [u8], lost: &mut Vec<Lost>) -> Result<()> {
    let row = len(part) / part[0].count;
    let tile = (TILE / (row * encoding.size())).max(16);
    let mut done = Ok(());
    let mut turn = |block: u64, run: &Run, memory: &mut Vec<u8>| {
        let count = run.indices.len();
        let numbers = room(memory, count * row * encoding.size())?;
        let (from, mut steps) = steps(&open.layout, part, run.first, count);
        // Without what lies between them in the file.
        let mut wanted = Block::run(block, from, 0, 1);
        let mut next = 1;
        for step in &mut steps {
            wanted.repeat(step.count, step.from, next);
            step.from = next as u64;
            next *= step.count;
        }
        let mut gather = Gather::new(&open.origin, encoding, Goal::Read(numbers));
        gather.add(wanted)?;
        gather.finish()?;
        let place = steps.iter().position(|step| step.axis == 0).expect("all axes are there");
        let time = steps[place].from;
        if place > 1 {
            // The innermost loop is the longest one, but both parts of a number stay together.
            steps[1..=place].rotate_right(1);
        }
        for first in (0..count).step_by(tile) {
            let mut block = Block::run(0, first as u64 * time, (run.indices.start + first) * row, 1);
            for step in steps {
                let count = if step.axis == 0 { tile.min(count - first) } else { step.count };
                block.repeat(count, step.from, step.to);
            }
            scatter(numbers, 0, &block, Encoding::Plain { size: encoding.size(), swapped: None }, out)?;
        }
        Ok(())
    };
    UNPACKED.with_borrow_mut(|memory| {
        each_run(&open.layout, part[0], |run| match run.block {
            Some(block) if done.is_ok() => done = turn(block, &run, memory),
            Some(_) => (),
            None => lost.push(Lost { indices: run.indices, polarization: None }),
        });
    });
    done
}

/// Numbers of 1, 2 or 4 bits.
fn few_bits(open: &Open, part: &Part, out: &mut [u8], lost: &mut Vec<Lost>) -> Result<()> {
    let layout = &*open.layout;
    let mut done = Ok(());
    let row = len(part) / part[0].count;
    BYTES.with_borrow_mut(|room| {
        each_run(layout, part[0], |run| {
            let Some(block) = run.block else {
                lost.push(Lost { indices: run.indices, polarization: None });
                return;
            };
            let (from, steps) = steps(layout, part, run.first, run.indices.len());
            each_piece(layout.bits, from, run.indices.start * row, &steps, &mut |from, to, steps| {
                if done.is_ok() {
                    let bytes = view(open, bytes_of(block, layout.bits, from, extent(steps)), room);
                    let first = (from * layout.bits % 8 / layout.bits) as usize;
                    done = bytes.and_then(|bytes| unpack_box(layout, bytes, first, to, steps, out));
                }
            });
        });
    });
    done?;
    if layout.dtype == DType::Int8 {
        // The highest bit is the sign.
        let shift = 8 - layout.bits;
        out.iter_mut().for_each(|out| *out = ((*out << shift) as i8 >> shift) as u8);
    }
    Ok(())
}

fn view<'a>(open: &'a Open, range: Range<u64>, memory: &'a mut Vec<u8>) -> Result<&'a [u8]> {
    if let Some(bytes) = open.origin.view(range.clone()) {
        return Ok(bytes);
    }
    let bytes = room(memory, (range.end - range.start) as usize)?;
    open.origin.read_at(bytes, range.start)?;
    Ok(bytes)
}

/// Give each number of a box a byte of its own. `first` counts from the first number of `bytes`.
fn unpack_box(layout: &Layout, bytes: &[u8], first: usize, to: usize, steps: &[Step], out: &mut [u8]) -> Result<()> {
    let mut block = Block::run(0, first as u64, to, 1);
    steps.iter().for_each(|step| block.repeat(step.count, step.from, step.to));
    let (bits, is_big, run) = (layout.bits, layout.is_big, block.run);
    let all = extent(steps) as usize;
    let wanted = steps.iter().map(|step| step.count).product::<usize>();
    if block.repeats.is_empty() || run >= 16 {
        // Rows that are long enough go straight to their place.
        each_place(&block.repeats, first, to, &mut |from, to| {
            unpack(bytes, from, bits, is_big, &mut out[to..to + run]);
        });
    } else if all / SPARSE >= wanted {
        each_place(&block.repeats, first, to, &mut |from, to| {
            for (i, out) in out[to..to + run].iter_mut().enumerate() {
                *out = one(bytes, from + i, bits as usize, is_big);
            }
        });
    } else {
        return UNPACKED.with_borrow_mut(|memory| {
            let unpacked = room(memory, all)?;
            unpack(bytes, first, bits, is_big, unpacked);
            scatter(unpacked, first as u64, &block, Encoding::Plain { size: 1, swapped: None }, out)
        });
    }
    Ok(())
}

/// Calls `take` with each place of a run, in the file and in memory.
fn each_place(repeats: &[Repeat], from: usize, to: usize, take: &mut impl FnMut(usize, usize)) {
    let Some((outer, inner)) = repeats.split_last() else { return take(from, to) };
    for i in 0..outer.count {
        let (from, to) = (from + i * outer.from as usize, to + i * outer.to);
        if inner.is_empty() { take(from, to) } else { each_place(inner, from, to, take) }
    }
}

/// A single number.
fn one(bytes: &[u8], at: usize, bits: usize, is_big: bool) -> u8 {
    let place = at * bits % 8;
    let shift = if is_big { 8 - bits - place } else { place };
    bytes[at * bits / 8] >> shift & (u8::MAX >> (8 - bits))
}

/// Calls `take` with places of frames that are read together, and which of the indices are in them.
fn each_places(frames: &Frames, time: Span, mut take: impl FnMut(Range<u64>, Range<usize>)) {
    let place = |i: usize| (time.start + i as u64 * time.step) / frames.samples;
    let is_sparse = time.step / frames.samples * frames.threads.len() as u64 * frames.size > GAP;
    let at_once = if is_sparse { 1 } else { time.count };
    for first in (0..time.count).step_by(at_once) {
        take(place(first)..place(first + at_once - 1) + 1, first..first + at_once);
    }
}

/// Numbers in frames.
fn in_frames(open: &Open, frames: &Frames, part: &Part, out: &mut [u8], lost: &mut Vec<Lost>) -> Result<()> {
    let layout = &*open.layout;
    let [time, threads, ..] = *part;
    // Each frame has a single thread.
    let mut one = *part;
    one[1] = Span { start: 0, count: 1, step: 1 };
    let (thread_len, row) = (len(&one) / time.count, len(part) / time.count);
    let mut done = Ok(());
    each_places(frames, time, |places, indices| {
        if done.is_err() {
            return;
        }
        done = BYTES.with_borrow_mut(|memory| {
            let mut found: Vec<Option<Found>> = vec![None; (places.end - places.start) as usize * frames.threads.len()];
            let range = frames.bytes(places.clone());
            let mut bytes = view(open, range.clone(), memory)?;
            frames.find(bytes, range.start, places.clone(), false, &mut found)?;
            if found.iter().any(Option::is_none) {
                let range = frames.bytes_around(&*open.origin, places.clone())?;
                bytes = view(open, range.clone(), memory)?;
                frames.find(bytes, range.start, places.clone(), true, &mut found)?;
            }
            for (place, found) in places.zip(found.chunks_exact(frames.threads.len())) {
                let start = place * frames.samples;
                let wanted = |samples: Range<u64>| {
                    let within = within(time, start + samples.start..start + samples.end);
                    let start = within.start.max(indices.start);
                    start..within.end.min(indices.end).max(start)
                };
                // Some may have a header in their place.
                let (hidden, within) = (wanted(0..frames.hidden), wanted(frames.hidden..frames.samples));
                if hidden.is_empty() && within.is_empty() {
                    continue;
                }
                let first = time.start + within.start as u64 * time.step - start;
                let (from, steps) = steps(layout, &one, first, within.len().max(1));
                // The other threads are between two samples.
                let steps = steps.map(|step| if step.to == thread_len { Step { to: row, ..step } } else { step });
                for (i, thread) in threads.places().enumerate() {
                    let Some(at) = found[thread as usize].and_then(Found::numbers) else {
                        lost.push(Lost {
                            indices: hidden.start.min(within.start)..within.end.max(hidden.end),
                            polarization: Some(i),
                        });
                        continue;
                    };
                    if !hidden.is_empty() {
                        lost.push(Lost { indices: hidden.clone(), polarization: Some(i) });
                    }
                    if within.is_empty() {
                        continue;
                    }
                    if let Kind::Mark4(tracks) = &frames.kind {
                        let frame = &bytes[at..at + frames.size as usize];
                        in_tracks(tracks, frame, from, &steps, within.start * row, out)?;
                        continue;
                    }
                    let numbers = bytes_of(at as u64, layout.bits, from, extent(&steps));
                    let numbers = &bytes[numbers.start as usize..numbers.end as usize];
                    let first = (from * layout.bits % 8 / layout.bits) as usize;
                    unpack_box(layout, numbers, first, within.start * row + i * thread_len, &steps, out)?;
                }
            }
            Ok(())
        });
    });
    done
}

/// The numbers of a box within a frame whose bits are in several tracks.
fn in_tracks(tracks: &Tracks, frame: &[u8], from: u64, steps: &[Step], to: usize, out: &mut [u8]) -> Result<()> {
    let time = steps.iter().position(|step| step.axis == 0).expect("all axes are there");
    let (bytes, numbers) = tracks.word();
    // As many samples at a time as a cache has room for.
    let at_once = (TILE as u64 / steps[time].from).max(1) as usize;
    let mut some = steps.to_vec();
    UNPACKED.with_borrow_mut(|memory| {
        for first in (0..steps[time].count).step_by(at_once) {
            some[time].count = at_once.min(steps[time].count - first);
            let from = from + first as u64 * steps[time].from;
            let words = from / numbers..(from + extent(&some)).div_ceil(numbers);
            let unpacked = room(memory, ((words.end - words.start) * numbers) as usize)?;
            tracks.unpack(&frame[(words.start * bytes) as usize..(words.end * bytes) as usize], unpacked);
            let mut block = Block::run(0, from, to + first * steps[time].to, 1);
            some.iter().for_each(|step| block.repeat(step.count, step.from, step.to));
            scatter(unpacked, words.start * numbers, &block, Encoding::Plain { size: 1, swapped: None }, out)?;
        }
        Ok(())
    })
}

/// Numbers from the one with the number `first` on, each with a byte of its own.
fn unpack(bytes: &[u8], first: usize, bits: u64, is_big: bool, out: &mut [u8]) {
    match (bits, is_big) {
        (1, true) => spread::<8>(bytes, first, out, |byte| {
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
        (1, false) => spread::<8>(bytes, first, out, |byte| {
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
            spread::<4>(bytes, first, out, |byte| [byte >> 6, byte >> 4 & 3, byte >> 2 & 3, byte & 3]);
        }
        (2, false) => {
            spread::<4>(bytes, first, out, |byte| [byte & 3, byte >> 2 & 3, byte >> 4 & 3, byte >> 6]);
        }
        (4, true) => spread::<2>(bytes, first, out, |byte| [byte >> 4, byte & 15]),
        (4, false) => spread::<2>(bytes, first, out, |byte| [byte & 15, byte >> 4]),
        _ => out.copy_from_slice(&bytes[first..first + out.len()]),
    }
}

/// `N` is how many numbers a byte has.
fn spread<const N: usize>(bytes: &[u8], first: usize, out: &mut [u8], split: impl Fn(u8) -> [u8; N]) {
    let one = |i: usize| split(bytes[i / N])[i % N];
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
    fn of(open: &Open, scales: &Scales, row: u64, is_weighted: bool) -> Result<Factors> {
        let layout = &*open.layout;
        let table = layout.table.as_ref().expect("only a table has scales");
        let read = |column: &Option<Column>, count: u64| {
            let Some(column) = column else { return Ok(None) };
            let at = table.at + row * table.row + column.at;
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
    let count = len(part);
    let row = count / time.count;
    NUMBERS.with_borrow_mut(|numbers| {
        let numbers = room(numbers, count * layout.dtype.size())?;
        let lost = raw(open, part, numbers)?;
        match (&layout.levels, &layout.blocks) {
            (Levels::Table(levels), _) => {
                let (out, _) = out.as_chunks_mut::<4>();
                // No number has more bits than there are levels for.
                out.iter_mut().zip(&*numbers).for_each(|(out, code)| *out = levels[*code as usize].to_ne_bytes());
            }
            (Levels::Scales(scales), Blocks::Even { samples, .. }) => {
                into_floats(numbers, layout.dtype, out);
                let mut known: Option<(u64, Factors)> = None;
                for (t, out) in time.places().zip(out.chunks_exact_mut(row * 4)) {
                    let number = t / samples;
                    if known.as_ref().is_none_or(|(before, _)| *before != number) {
                        known = Some((number, Factors::of(open, scales, number, is_weighted)?));
                    }
                    let factors = &known.as_ref().expect("it was made just now").1;
                    for (polarization, out) in
                        polarizations.places().zip(out.chunks_exact_mut(channels.count * bins.count * 4))
                    {
                        let first = polarization * layout.shape[2];
                        scale(out, factors, scales.zero, first, channels, bins.count);
                    }
                }
            }
            _ => into_floats(numbers, layout.dtype, out),
        }
        clear(out, part, 4, &lost);
        Ok(())
    })
}

/// One polarization of a sample. `first` is the place of its first channel among the scales.
fn scale(out: &mut [u8], factors: &Factors, zero: f32, first: u64, channels: Span, bins: usize) {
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
    for (channel, out) in channels.places().zip(out.chunks_exact_mut(bins)) {
        let numbers = [
            pick(&factors.scales, first + channel, 1.0),
            pick(&factors.offsets, first + channel, 0.0),
            pick(&factors.weights, channel, 1.0),
        ];
        out.iter_mut().for_each(|out| change(out, numbers));
    }
}

/// Every number of these types is one of the floats too, but for those with 64 bits, which become the nearest one.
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
        DType::Float64 => each(numbers, out, |bytes| f64::from_ne_bytes(bytes) as f32),
        _ => out.copy_from_slice(numbers),
    }
}

/// A whole column of the table SUBINT, or of another one in its place, with a row for each of its rows.
pub fn column(open: &Open, name: &str) -> Result<Array> {
    let layout = &*open.layout;
    let missing = || Error::Argument(format!("this file has no table with a column {name:?}"));
    let table = layout.table.as_ref().ok_or_else(missing)?;
    let column = table.columns.iter().find(|column| column.name.eq_ignore_ascii_case(name)).ok_or_else(missing)?;
    let Some(dtype) = column.numbers() else {
        return Err(Error::Unsupported(format!("the column {name} has no plain numbers")));
    };
    let count = |len: u64| usize::try_from(len).map_err(|_| Error::Memory("this is too large".into()));
    let mut array = Array::new(dtype, &[count(table.rows)?, count(column.count)?])?;
    let size = dtype.size();
    let len = count(column.count)? * size;
    if let (Some(apart), true) = (column.apart, len > 0) {
        // Such rows are short, and all of their numbers are read.
        let from = table.at..table.at + table.rows * table.row;
        let bytes = open.origin.read_range(from).map_err(|error| open.at(error))?;
        for (out, row) in array.bytes_mut().chunks_exact_mut(len).zip(bytes.chunks_exact(count(table.row)?)) {
            let numbers = row[column.at as usize..].chunks(apart as usize);
            out.chunks_exact_mut(size).zip(numbers).for_each(|(out, number)| out.copy_from_slice(&number[..size]));
        }
    } else if len > 0 {
        let out = array.bytes_mut();
        let at = |row: u64| table.at + row * table.row + column.at;
        // A server can take a while for each, so all are asked for at once.
        let ask = |row: usize| open.origin.prepare(at(row as u64)..at(row as u64) + len as u64);
        let rows = (0..table.rows).zip(out.chunks_exact_mut(len)).collect();
        each_part(rows, len, pool::available(), ask, |(row, out)| open.origin.read_at(out, at(row)))
            .map_err(|error| open.at(error))?;
    }
    if layout.is_big != cfg!(target_endian = "big") {
        swap(array.bytes_mut(), (size > 1).then_some(size));
    }
    Ok(array)
}
