//! The tables of PSRFITS, with a search or with folded pulses.

use bolide_base::{DType, Result, Source};

use crate::header::{Header, Moment, card, damaged, unsupported};
use crate::layout::{Blocks, Column, Last, Layout, Levels, Scales, Table};

const BLOCK: u64 = 2880;
/// No header is longer. A damaged file could have none that ends.
const MOST_BLOCKS: u64 = 10_000;

/// The cards of a header, and the first byte behind it.
fn cards(file: &dyn Source, mut at: u64) -> Result<(Header, u64)> {
    let mut header = Header::default();
    for _ in 0..MOST_BLOCKS {
        if at + BLOCK > file.size() {
            return damaged("it ends within a header");
        }
        let block = file.read_range(at..at + BLOCK)?;
        at += BLOCK;
        for bytes in block.as_chunks::<80>().0 {
            match card(bytes) {
                (name, _) if name == "END" => return Ok((header, at)),
                (name, Some(value)) => header.0.push((name, value)),
                _ => (),
            }
        }
    }
    damaged("a header has no end")
}

/// The bytes of what is behind a header, with the ones that fill up its last block.
fn size_of_data(header: &Header) -> Option<u64> {
    let axes = header.count("NAXIS").ok()?;
    if axes == 0 {
        return Some(0);
    }
    let bits = header.int("BITPIX")?.unsigned_abs();
    let other = |name, usual| header.count_or(name, usual).ok();
    let mut count = 1u64;
    for axis in 1..=axes.min(999) {
        count = count.checked_mul(header.count(&format!("NAXIS{axis}")).ok()?)?;
    }
    let count = count.checked_add(other("PCOUNT", 0)?)?.checked_mul(other("GCOUNT", 1)?)?;
    count.checked_mul(bits / 8)?.checked_next_multiple_of(BLOCK)
}

/// The columns of a table. Each has a number of values and a letter for their type, such as `416E`.
fn columns_of(header: &Header) -> Result<Vec<Column>> {
    let mut columns = vec![];
    let mut at = 0u64;
    for i in 1..=header.count("TFIELDS")?.min(999) {
        let form = header.text(&format!("TFORM{i}")).unwrap_or_default();
        let digits = form.bytes().take_while(u8::is_ascii_digit).count();
        let count = if digits == 0 { Ok(1) } else { form[..digits].parse::<u64>() };
        let (Ok(count), Some(&kind)) = (count, form.as_bytes().get(digits)) else {
            return damaged(format!("column {i} of its table has no type"));
        };
        let size = match kind {
            b'X' => Some(count.div_ceil(8)),
            b'L' | b'B' | b'A' => Some(count),
            b'I' => count.checked_mul(2),
            b'J' | b'E' => count.checked_mul(4),
            b'K' | b'D' | b'C' | b'P' => count.checked_mul(8),
            b'M' | b'Q' => count.checked_mul(16),
            _ => return damaged(format!("column {i} of its table has the unknown type {form:?}")),
        };
        let is = |name: String, usual: f64| {
            header.get(&name).is_none_or(|value| value.float().is_some_and(|value| value == usual))
        };
        let name = header.text(&format!("TTYPE{i}")).unwrap_or_default();
        let is_scaled = !(is(format!("TSCAL{i}"), 1.0) && is(format!("TZERO{i}"), 0.0));
        columns.push(Column { name: name.to_ascii_uppercase(), at, count, kind, is_scaled });
        let Some(end) = size.and_then(|size| at.checked_add(size)) else {
            return damaged("the rows of its table are too long");
        };
        at = end;
    }
    if at != header.count("NAXIS1")? {
        return damaged("the columns of its table are not as long as a row");
    }
    Ok(columns)
}

pub fn layout(file: &dyn Source) -> Result<Layout> {
    let (first, mut at) = cards(file, 0)?;
    let mut skipped = size_of_data(&first);
    let header = loop {
        let next = skipped.and_then(|size| at.checked_add(size));
        let Some(start) = next.filter(|next| *next < file.size()) else {
            return unsupported("this FITS file has no table SUBINT, so it is not of the kind PSRFITS");
        };
        let (header, end) = cards(file, start)?;
        at = end;
        if header.text("EXTNAME") == Some("SUBINT") {
            break header;
        }
        skipped = size_of_data(&header);
    };
    let columns = columns_of(&header)?;
    let row = header.count("NAXIS1")?;
    let rows = header.count("NAXIS2")?;
    // A file whose observation was cut off has fewer rows than it says, and those that are whole are right.
    let rows = rows.min((file.size() - at).checked_div(row).unwrap_or(0));
    let find = |name: &str| columns.iter().find(|column| column.name == name).cloned();
    let Some(data) = find("DATA") else { return damaged("its table SUBINT has no column DATA") };
    let (polarizations, channels) = (header.count("NPOL")?, header.count("NCHAN")?);
    let number = |name| header.int(name).and_then(|number| u64::try_from(number).ok());
    let bins = number("NBIN").unwrap_or(1).max(1);
    let is_folded = bins > 1 || first.text("OBS_MODE").is_some_and(|mode| mode != "SEARCH");
    let samples = if is_folded { 1 } else { header.count("NSBLK")? };
    if data.is_scaled {
        return unsupported("the numbers of this file have the scales TSCAL and TZERO, which PSRFITS does not");
    }
    let is_signed = number("SIGNINT") == Some(1);
    let (bits, dtype) = match (data.kind, number("NBITS").filter(|_| !is_folded)) {
        (b'B' | b'X', Some(bits @ (1 | 2 | 4))) => (bits, DType::UInt8),
        (b'B', None | Some(8)) if is_signed => (8, DType::Int8),
        (b'B', None | Some(8)) => (8, DType::UInt8),
        (b'I', _) => (16, DType::Int16),
        (b'E', _) => (32, DType::Float32),
        (kind, bits) => {
            let bits = bits.map_or(String::new(), |bits| format!(" with {bits} bits"));
            return unsupported(format!("numbers of the type {:?}{bits}", char::from(kind)));
        }
    };
    let values = [polarizations, channels, bins].iter().try_fold(samples, |all, len| all.checked_mul(*len));
    let sample = [polarizations, channels, bins].iter().try_fold(bits, |all, len| all.checked_mul(*len));
    let has = if data.kind == b'X' { data.count / bits } else { data.count.saturating_mul(8.max(bits) / bits) };
    if values.is_none_or(|values| values > has) {
        return damaged("a row of its table has fewer numbers than its header says");
    }
    if sample.is_none_or(|sample| !sample.is_multiple_of(8)) {
        return unsupported("a sample of this file does not end with a whole byte");
    }
    let per_channel = |name: &str, count: Option<u64>| match find(name) {
        Some(column) if column.kind != b'E' || column.is_scaled => {
            unsupported(format!("the column {name} is not of the type E"))
        }
        Some(column) if count.is_none_or(|count| column.count < count) => {
            damaged(format!("the column {name} has fewer numbers than there are channels"))
        }
        found => Ok(found),
    };
    let scales = Scales {
        zero: header.float("ZERO_OFF").unwrap_or(0.0) as f32,
        scale: per_channel("DAT_SCL", polarizations.checked_mul(channels))?,
        offset: per_channel("DAT_OFFS", polarizations.checked_mul(channels))?,
        weight: per_channel("DAT_WTS", Some(channels))?,
    };
    let mut frequencies = vec![];
    if let Some(column) = find("DAT_FREQ").filter(|column| column.count >= channels && rows > 0) {
        let from = at + column.at;
        frequencies = match column.kind {
            b'D' => numbers(file, from, channels, f64::from_be_bytes)?,
            b'E' => numbers(file, from, channels, |bytes| f32::from_be_bytes(bytes).into())?,
            _ => vec![],
        };
    }
    let Some(all) = rows.checked_mul(samples) else { return damaged("it has an impossible shape") };
    let step = header.float("TBIN").filter(|_| !is_folded);
    Ok(Layout {
        step,
        start: start(&first, &header, step.unwrap_or(0.0) * samples as f64),
        headers: vec![first, header],
        shape: [all, polarizations, channels, bins],
        last: if is_folded { Last::Bins } else { Last::Nothing },
        bits,
        dtype,
        is_big: true,
        blocks: Blocks::Even { at: at + data.at, apart: row, samples: samples.max(1), count: rows },
        // They are numbers, because all of them together are not more than a row has.
        strides: [polarizations * channels * bins, channels * bins, bins, 1],
        overlap: 0,
        table: Some(Table { at, columns, rows, row }),
        levels: Levels::Scales(scales),
        frequencies,
    })
}

/// When the first row began. A long search has many files, all with the date of the first one, and each says how many
/// rows were before its own.
fn start(first: &Header, table: &Header, row: f64) -> Option<Moment> {
    let day = first.int("STT_IMJD").filter(|day| (1..10_000_000).contains(day))?;
    let seconds = first.float("STT_SMJD").unwrap_or(0.0) + first.float("STT_OFFS").unwrap_or(0.0);
    let before = table.int("NSUBOFFS").filter(|rows| *rows > 0).unwrap_or(0);
    Some(Moment::of(day, seconds).later(before as f64 * row))
}

fn numbers<const N: usize>(file: &dyn Source, at: u64, count: u64, make: fn([u8; N]) -> f64) -> Result<Vec<f64>> {
    let bytes = file.read_range(at..at + count * N as u64)?;
    Ok(bytes.as_chunks::<N>().0.iter().map(|bytes| make(*bytes)).collect())
}
