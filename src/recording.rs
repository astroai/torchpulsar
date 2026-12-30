//! Several files as one recording.

use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::steady::filled;
use bolide_base::{Array, Error, Result};

use crate::file::{File, with_all};
use crate::formats::vdif::Frames;
use crate::layout::{Blocks, Layout};
use crate::read::{self, Axis, Numbers, Part, Piece, len, read_into};

/// So many files are open at the same time. Processes can have about 1000, and this may not be the only thing they do.
const AT_ONCE: usize = 64;

/// A file, or several of them with one behind the other.
pub struct Recording {
    parts: Vec<Item>,
    /// Of the first file, when somebody opened it.
    pub layout: Arc<Layout>,
    /// All samples, or rows of folded pulses.
    pub samples: u64,
}

/// A file of a recording.
struct Item {
    file: File,
    /// The place of its first sample in the recording.
    start: u64,
    /// Its samples, without those at the end that the next file has again.
    count: u64,
    rows: u64,
}

/// A header, of which two readings are compared.
struct Seen(Arc<Layout>);

impl Hash for Seen {
    fn hash<H: Hasher>(&self, state: &mut H) {
        format!("{:?}", self.0).hash(state);
    }
}

fn wrong<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Argument(what.into()))
}

impl Recording {
    /// Several files follow each other by the dates in their headers. If some have none, their order is the one here.
    /// Without `gaps`, all samples have to be there, and with it, those between two files are 0.
    pub fn open(files: Vec<File>, gaps: bool) -> Result<Recording> {
        let mut seen = Vec::with_capacity(files.len());
        for files in files.chunks(AT_ONCE) {
            let files: Vec<_> = files.iter().collect();
            seen.extend(with_all(&files, |opened| {
                Ok(opened.iter().map(|open| Seen(open.layout.clone())).collect::<Vec<_>>())
            })?);
        }
        let mut items: Vec<_> = files.into_iter().zip(seen.into_iter().map(|seen| seen.0)).collect();
        let Some((_, first)) = items.first() else { return wrong("a recording has at least one file") };
        for (file, layout) in &items {
            let is_same = first.is_like(layout)
                && match (first.step, layout.step) {
                    (Some(one), Some(other)) => (one - other).abs() <= 1e-6 * one.abs(),
                    (one, other) => one.is_some() == other.is_some(),
                }
                && first.frequencies.len() == layout.frequencies.len()
                && {
                    let width = first.frequencies.get(1).map_or(0.0, |second| (second - first.frequencies[0]).abs());
                    let both = first.frequencies.iter().zip(&layout.frequencies);
                    both.into_iter().all(|(one, other)| (one - other).abs() <= 0.01 * width.max(1e-6 * one.abs()))
                };
            if !is_same {
                return wrong(format!(
                    "{} has other channels, polarizations, bits or steps than the first file, so they are no single \
                     recording",
                    file.name()
                ));
            }
        }
        if items.len() > 1 && items.iter().all(|(_, layout)| layout.start.is_some()) {
            items.sort_by(|(_, one), (_, other)| {
                let (one, other) = (one.start.expect("all have one"), other.start.expect("all have one"));
                one.since(other).total_cmp(&0.0)
            });
        }
        Recording::join(items, gaps)
    }

    fn join(items: Vec<(File, Arc<Layout>)>, gaps: bool) -> Result<Recording> {
        let mut parts: Vec<Item> = vec![];
        let mut first: Option<Arc<Layout>> = None;
        for (file, layout) in items {
            let all = layout.shape[0];
            let rows = layout.table.as_ref().map_or(0, |table| table.rows);
            let mut start = 0;
            if let (Some(first), Some(last)) = (&first, parts.last_mut()) {
                let end = last.start + last.count;
                start = end;
                if let (Some(from), Some(to), Some(step)) = (first.start, layout.start, first.step) {
                    let place = to.since(from) / step;
                    let name = file.name();
                    if (place - end as f64).abs() > 0.5 + (from.error + to.error) / step {
                        start = place.round().max(0.0) as u64;
                    }
                    if start < end {
                        // Only as many samples come twice as the header says.
                        if start < last.start || end - start > layout.overlap {
                            return wrong(format!("{name} begins before the file in front of it ends"));
                        }
                        last.count = start - last.start;
                    } else if start > end && !gaps {
                        let lost = start - end;
                        return wrong(format!(
                            "there are {lost} samples missing in front of {name}. With gaps=True, they are 0"
                        ));
                    }
                }
            }
            first.get_or_insert_with(|| layout.clone());
            parts.push(Item { file, start, count: all, rows });
        }
        let samples = parts.last().map_or(0, |last| last.start + last.count);
        let layout = first.expect("there is a file");
        if samples > 1 << 62 {
            return wrong("the dates of these files are too far from each other");
        }
        Ok(Recording { parts, layout, samples })
    }

    fn has_gaps(&self) -> bool {
        self.parts.windows(2).any(|two| two[0].start + two[0].count < two[1].start)
    }

    /// All axes, as somebody sees them.
    pub fn shape(&self) -> [u64; 4] {
        let [_, polarizations, channels, last] = self.layout.shape;
        [self.samples, polarizations, channels, last]
    }

    /// Read boxes of the same shape, one behind the other in memory.
    pub fn read(&self, boxes: &[Part], shape: &[usize], numbers: Numbers) -> Result<Array> {
        // Nothing writes to what is between two files.
        let new = if self.has_gaps() { Array::zeros } else { Array::new };
        let mut array = new(numbers.dtype(&self.layout), shape)?;
        let mut pieces = vec![];
        let mut at = 0;
        for part in boxes.iter().filter(|part| len(part) > 0) {
            let time = part[0];
            let row = len(part) / time.count;
            let last = time.start + (time.count as u64 - 1) * time.step;
            let from = self.parts.partition_point(|item| item.start + item.count <= time.start);
            for (file, item) in self.parts.iter().enumerate().skip(from) {
                if item.start > last {
                    break;
                }
                let within = time.within(item.start..item.start + item.count);
                if within.is_empty() {
                    continue;
                }
                let mut one = *part;
                one[0] = time.part(within.clone());
                one[0].start -= item.start;
                pieces.push(Piece { file, part: one, at: at + within.start * row });
            }
            at += len(part);
        }
        self.read_pieces(pieces, numbers, array.bytes_mut())?;
        Ok(array)
    }

    fn read_pieces(&self, mut pieces: Vec<Piece>, numbers: Numbers, out: &mut [u8]) -> Result<()> {
        // As many files at a time as can be open.
        let mut files: Vec<usize> = pieces.iter().map(|piece| piece.file).collect();
        files.sort_unstable();
        files.dedup();
        for group in files.chunks(AT_ONCE) {
            let mut some = pieces.extract_if(.., |piece| group.binary_search(&piece.file).is_ok()).collect::<Vec<_>>();
            some.iter_mut()
                .for_each(|piece| piece.file = group.binary_search(&piece.file).expect("it is in the group"));
            let opened: Vec<_> = group.iter().map(|file| &self.parts[*file].file).collect();
            with_all(&opened, |opened| {
                for (open, file) in opened.iter().zip(group) {
                    self.is_same(&open.layout, *file)?;
                }
                read_into(opened, &some, numbers, out)?;
                Ok(filled(out))
            })?;
        }
        Ok(())
    }

    /// Whether a file is still the one that somebody has opened. A recording that goes on gets longer.
    fn is_same(&self, now: &Layout, file: usize) -> Result<()> {
        if now.is_like(&self.layout) && now.shape[0] >= self.parts[file].count {
            return Ok(());
        }
        Err(Error::File("this is another recording since it was opened. Open it again".into()))
    }

    /// A column of the table SUBINT, with the rows of all files.
    pub fn column(&self, name: &str) -> Result<Array> {
        let mut all: Vec<Array> = vec![];
        for (i, item) in self.parts.iter().enumerate() {
            all.push(item.file.with(|open| {
                self.is_same(&open.layout, i)?;
                let column = read::column(open, name)?;
                if column.shape()[0] as u64 != item.rows && self.parts.len() > 1 {
                    return Err(Error::File("this is another recording since it was opened. Open it again".into()));
                }
                Ok(column)
            })?);
        }
        if all.len() == 1 {
            return Ok(all.remove(0));
        }
        let first = &all[0];
        if all.iter().any(|one| one.dtype() != first.dtype() || one.shape()[1..] != first.shape()[1..]) {
            return wrong(format!("the files have different columns {name:?}"));
        }
        let mut shape = first.shape().to_vec();
        shape[0] = all.iter().map(|one| one.shape()[0]).sum();
        let mut joined = Array::new(first.dtype(), &shape)?;
        let mut rest = joined.bytes_mut();
        for one in &all {
            rest.split_off_mut(..one.bytes().len()).expect("they fill the shape").copy_from_slice(one.bytes());
        }
        Ok(joined)
    }

    /// The samples that no file has, for any polarization, as ranges in their order.
    pub fn gaps(&self) -> Result<Vec<Range<u64>>> {
        let mut gaps: Vec<Range<u64>> = vec![];
        let mut end = 0;
        for (i, item) in self.parts.iter().enumerate() {
            if item.start > end {
                gaps.push(end..item.start);
            }
            let within = item.file.with(|open| {
                self.is_same(&open.layout, i)?;
                match &open.layout.blocks {
                    Blocks::Even { .. } => Ok(vec![]),
                    Blocks::Listed(places) => Ok(places
                        .windows(2)
                        .map(|two| two[0].start + two[0].count..two[1].start)
                        .filter(|gap| !gap.is_empty())
                        .collect()),
                    Blocks::Frames(frames) => lost_frames(open, frames, item.count).map_err(|error| open.at(error)),
                }
            })?;
            for gap in within {
                let gap = item.start + gap.start..item.start + gap.end.min(item.count);
                match gaps.last_mut() {
                    Some(last) if last.end == gap.start => last.end = gap.end,
                    _ => gaps.push(gap),
                }
            }
            end = item.start + item.count;
        }
        Ok(gaps)
    }

    /// The files, and the first sample of each.
    pub fn files(&self) -> impl Iterator<Item = (&File, u64)> {
        self.parts.iter().map(|item| (&item.file, item.start))
    }

    /// All of an axis for each, to read everything.
    pub fn all(&self) -> Part {
        self.shape().map(Axis::all)
    }
}

/// The samples of all frames that are missing, or that are not valid.
fn lost_frames(open: &read::Open, frames: &Frames, samples: u64) -> Result<Vec<Range<u64>>> {
    let there = frames.there(&open.origin, samples / frames.samples)?;
    let mut lost: Vec<Range<u64>> = vec![];
    for (place, _) in there.iter().enumerate().filter(|(_, is_there)| !**is_there) {
        let gap = place as u64 * frames.samples..(place as u64 + 1) * frames.samples;
        match lost.last_mut() {
            Some(last) if last.end == gap.start => last.end = gap.end,
            _ => lost.push(gap),
        }
    }
    Ok(lost)
}
