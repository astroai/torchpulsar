//! Folded pulses of PRESTO, `.pfd`: a header, the profiles of each subband in each part, and what is known of the samples
//! in each of them. Nothing at the beginning says that it is one, but the header says how long the file is.

use bolide_base::{DType, Result, Source};

use crate::header::{Header, Moment, Value, up_to};
use crate::layout::{Blocks, Column, Format, Frequencies, Last, Layout, Levels, Table};

/// The names are those of PRESTO's own programs.
const COUNTS: [&str; 12] = [
    "numdms",
    "numperiods",
    "numpdots",
    "nsub",
    "npart",
    "proflen",
    "numchan",
    "pstep",
    "pdstep",
    "dmstep",
    "ndmfact",
    "npfact",
];
const TEXTS: [&str; 4] = ["filenm", "candnm", "telescope", "pgdev"];
const PLACES: [&str; 2] = ["rastr", "decstr"];
const FLOATS: [&str; 28] = [
    "dt",
    "startT",
    "endT",
    "tepoch",
    "bepoch",
    "avgvoverc",
    "lofreq",
    "chan_wid",
    "bestdm",
    "topo_pow",
    "topo_p1",
    "topo_p2",
    "topo_p3",
    "bary_pow",
    "bary_p1",
    "bary_p2",
    "bary_p3",
    "fold_pow",
    "fold_p1",
    "fold_p2",
    "fold_p3",
    "orb_p",
    "orb_e",
    "orb_x",
    "orb_w",
    "orb_t",
    "orb_pd",
    "orb_wd",
];
/// Of each profile, behind all of them.
const STATISTICS: [&str; 7] = ["numdata", "data_avg", "data_var", "numprof", "prof_avg", "prof_var", "redchi"];
/// A header is not longer, but for its lists of numbers.
const LONGEST: u64 = 1 << 16;

/// The bytes of a header, one after the other.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    is_big: bool,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let bytes = self.bytes.get(self.at..self.at.checked_add(count)?)?;
        self.at += count;
        Some(bytes)
    }

    fn int(&mut self) -> Option<i32> {
        let bytes = *self.take(4)?.first_chunk()?;
        Some(if self.is_big { i32::from_be_bytes(bytes) } else { i32::from_le_bytes(bytes) })
    }

    fn float(&mut self) -> Option<f64> {
        let bytes = *self.take(8)?.first_chunk()?;
        Some(if self.is_big { f64::from_be_bytes(bytes) } else { f64::from_le_bytes(bytes) })
    }

    /// A number with 32 bits in a place for one with 64.
    fn half(&mut self) -> Option<f64> {
        let bytes = *self.take(8)?.first_chunk()?;
        Some(if self.is_big { f32::from_be_bytes(bytes) } else { f32::from_le_bytes(bytes) }.into())
    }

    fn text(&mut self, count: usize) -> Option<Value> {
        let bytes = self.take(count)?.split(|byte| *byte == 0).next()?;
        Some(Value::Text(bytes.iter().map(|byte| char::from(*byte)).collect()))
    }

    /// The header, and the byte where the profiles begin. The oldest files have no place in the sky.
    fn header(&mut self, has_place: bool) -> Option<(Header, u64)> {
        let mut all = vec![];
        for name in COUNTS {
            all.push((name.into(), Value::Int(self.int()?.into())));
        }
        for name in TEXTS {
            let count = usize::try_from(self.int()?).ok()?;
            all.push((name.into(), self.text(count)?));
        }
        for name in PLACES.into_iter().filter(|_| has_place) {
            all.push((name.into(), self.text(16)?));
        }
        for name in FLOATS {
            let value = if name.ends_with("_pow") { self.half()? } else { self.float()? };
            all.push((name.into(), Value::Float(value)));
        }
        let header = Header(all);
        // The dispersion measures, periods and their changes that were tried.
        let tried = COUNTS[..3].iter().try_fold(0u64, |all, name| all.checked_add(header.count(name).ok()?))?;
        Some((header, self.at as u64 + tried * 8))
    }
}

/// None if this is another file. `head` has its first bytes.
pub fn find(file: &dyn Source, head: &[u8]) -> Result<Option<Layout>> {
    for is_big in [false, true] {
        let mut first = Reader { bytes: head, at: 0, is_big };
        if !(0..7).all(|_| first.int().is_some_and(|count| (1..1 << 24).contains(&count))) {
            continue;
        }
        let bytes = up_to(file, 0, LONGEST)?;
        for has_place in [true, false] {
            let found = Reader { bytes: &bytes, at: 0, is_big }.header(has_place);
            if let Some(layout) = found.and_then(|(header, at)| layout(file, header, at, is_big)) {
                return Ok(Some(layout));
            }
        }
    }
    Ok(None)
}

/// None if the file is not exactly as long as its header says.
fn layout(file: &dyn Source, header: Header, at: u64, is_big: bool) -> Option<Layout> {
    let [parts, channels, bins] = ["npart", "nsub", "proflen"].map(|name| header.count(name).unwrap_or(0));
    let profiles = parts.checked_mul(channels)?;
    // The statistics of a profile.
    let one = STATISTICS.len() as u64 * 8;
    let table = at.checked_add(profiles.checked_mul(bins)?.checked_mul(8)?)?;
    if table.checked_add(profiles.checked_mul(one)?) != Some(file.size()) {
        return None;
    }
    let columns = STATISTICS.iter().zip(0..).map(|(name, i)| Column {
        name: (*name).into(),
        at: i * 8,
        count: channels,
        apart: Some(one),
        kind: b'D',
        is_scaled: false,
    });
    let date = |name: &str| header.float(name).and_then(Moment::of_date);
    Some(Layout {
        format: Format::Prepfold,
        step: None,
        start: date("tepoch").or_else(|| date("bepoch")),
        shape: [parts, 1, channels, bins],
        last: Last::Bins,
        bits: 64,
        dtype: DType::Float64,
        is_big,
        blocks: Blocks::Even { at, apart: 0, samples: parts, count: 1 },
        strides: [channels * bins, channels * bins, bins, 1],
        overlap: 0,
        table: Some(Table { at: table, columns: columns.collect(), rows: parts, row: channels * one }),
        levels: Levels::Same,
        frequencies: frequencies(&header, channels, file),
        headers: vec![header],
    })
}

/// Those of the highest channel in each subband, because the pulses are where that one has them. PRESTO's own programs
/// take them as well.
fn frequencies(header: &Header, subbands: u64, file: &dyn Source) -> Frequencies {
    let (Some(low), Some(width), Ok(channels)) =
        (header.float("lofreq"), header.float("chan_wid"), header.count("numchan"))
    else {
        return Frequencies::Unknown;
    };
    if low <= 0.0 || channels < subbands {
        return Frequencies::Unknown;
    }
    let step = (channels / subbands) as f64 * width;
    Frequencies::even(low + step - width, step, subbands, file)
}
