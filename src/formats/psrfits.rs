//! The tables of PSRFITS, with a search or with folded pulses.

use bolide_base::{DType, Error, Result, Source};

use crate::header::{Header, Moment, Value, calendar, card, card_of, damaged, joined, unsupported};
use crate::layout::{Blocks, Column, Format, Frequencies, Last, Layout, Levels, Scales, Table};
use crate::write::{Factors, New};

pub const BLOCK: u64 = 2880;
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
    // Older files write SRCH for a search, but no folded one has more than a sample in a row.
    let is_other = first.text("OBS_MODE").is_some_and(|mode| mode != "SEARCH");
    let is_folded = bins > 1 || (is_other && number("NSBLK").is_none_or(|samples| samples <= 1));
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
    let zero = header.float("ZERO_OFF").unwrap_or(0.0) as f32;
    let scales = Scales {
        // Files from before 3.7 of the format was final have it with the other sign. No number is below 0 there.
        zero: if dtype == DType::UInt8 { zero.abs() } else { zero },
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
    let Some(mut all) = rows.checked_mul(samples) else { return damaged("it has an impossible shape") };
    // The last row can have less samples than the others.
    if let Some(count) = number("NSTOT").filter(|count| !is_folded && *count < all && all - count < samples) {
        all = count;
    }
    let step = header.float("TBIN").filter(|_| !is_folded);
    Ok(Layout {
        format: Format::Psrfits,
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
        frequencies: Frequencies::listed(frequencies),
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

/// The columns of a new table: their names and units, how many numbers they have, their type and its bytes.
fn columns_for(new: &New) -> [(&'static str, &'static str, u64, char, u64); 7] {
    let all = new.polarizations * new.channels;
    let (kind, size) = match new.dtype {
        DType::Int16 => ('I', 2),
        DType::Float32 => ('E', 4),
        _ => ('B', 1),
    };
    [
        ("TSUBINT", "s", 1, 'D', 8),
        ("OFFS_SUB", "s", 1, 'D', 8),
        ("DAT_FREQ", "MHz", new.channels, 'D', 8),
        ("DAT_WTS", "", new.channels, 'E', 4),
        ("DAT_OFFS", "", all, 'E', 4),
        ("DAT_SCL", "", all, 'E', 4),
        ("DATA", "Jy", new.bytes(new.block) / size, kind, size),
    ]
}

/// The bytes of a row of a new table.
pub fn row_bytes(new: &New) -> u64 {
    columns_for(new).iter().map(|(.., count, _, size)| count * size).sum()
}

/// What a row of a new table has in front of its samples.
pub fn row_for(new: &New, factors: &Factors, row: u64, out: &mut Vec<u8>) {
    let length = new.block as f64 * new.step;
    out.extend(length.to_be_bytes());
    // The middle of the row.
    out.extend(((row as f64 + 0.5) * length).to_be_bytes());
    let frequencies = new.frequencies.iter().chain(std::iter::repeat(0.0));
    frequencies.take(new.channels as usize).for_each(|number| out.extend(number.to_be_bytes()));
    let all = new.polarizations * new.channels;
    let factors = [(&factors.weights, new.channels, 1f32), (&factors.offsets, all, 0.0), (&factors.scales, all, 1.0)];
    for (numbers, count, usual) in factors {
        let numbers = numbers.iter().copied().chain(std::iter::repeat(usual));
        numbers.take(count as usize).for_each(|number| out.extend(number.to_be_bytes()));
    }
}

/// Both headers of a new file with so many samples.
pub fn header_for(new: &New, samples: u64) -> Result<Vec<u8>> {
    let int = |number: u64| Value::Int(number as i64);
    let text = |text: &str| Value::Text(text.into());
    let Some(middle) = new.middle()? else {
        return Err(Error::Argument("PSRFITS needs the frequencies of the channels".into()));
    };
    let start = new.start.unwrap_or(Moment::of(0, 0.0));
    let ((year, month, day), seconds) = (calendar(start.day), start.seconds);
    // This one has whole milliseconds, and STT_OFFS the rest.
    let time = (seconds * 1000.0 + 1e-3) as i64;
    let [hours, minutes, time] = [time / 3_600_000, time / 60_000 % 60, time % 60_000];
    let date = format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{:02}.{:03}", time / 1000, time % 1000);
    let first = vec![
        ("SIMPLE", Value::Bool(true)),
        ("BITPIX", int(8)),
        ("NAXIS", int(0)),
        ("EXTEND", Value::Bool(true)),
        ("HDRVER", text("6.1")),
        ("FITSTYPE", text("PSRFITS")),
        // Programs ask for these, also if nobody knows them.
        ("OBSERVER", text("")),
        ("PROJID", text("")),
        ("TELESCOP", text("")),
        ("ANT_X", Value::Float(0.0)),
        ("ANT_Y", Value::Float(0.0)),
        ("ANT_Z", Value::Float(0.0)),
        ("FRONTEND", text("")),
        ("NRCVR", int(new.polarizations.min(2))),
        ("FD_POLN", text("LIN")),
        ("FD_HAND", int(1)),
        ("FD_SANG", Value::Float(0.0)),
        ("FD_XYPH", Value::Float(0.0)),
        ("BACKEND", text("")),
        ("BECONFIG", text("")),
        ("BE_PHASE", int(0)),
        ("BE_DCC", int(0)),
        ("BE_DELAY", Value::Float(0.0)),
        ("TCYCLE", Value::Float(0.0)),
        ("OBS_MODE", text("SEARCH")),
        ("DATE-OBS", text(&date)),
        ("OBSFREQ", Value::Float(middle.0)),
        ("OBSBW", Value::Float(middle.1)),
        ("OBSNCHAN", int(new.channels)),
        ("CHAN_DM", Value::Float(0.0)),
        ("SRC_NAME", text("")),
        ("COORD_MD", text("J2000")),
        ("EQUINOX", Value::Float(2000.0)),
        ("RA", text("00:00:00")),
        ("DEC", text("+00:00:00")),
        ("BMAJ", Value::Float(0.0)),
        ("BMIN", Value::Float(0.0)),
        ("TRK_MODE", text("TRACK")),
        ("FD_MODE", text("FA")),
        ("FA_REQ", Value::Float(0.0)),
        ("STT_IMJD", Value::Int(start.day)),
        ("STT_SMJD", Value::Int(seconds as i64)),
        ("STT_OFFS", Value::Float(seconds.fract())),
        ("STT_LST", Value::Float(0.0)),
    ];
    const FIRST: [&str; 13] = [
        "SIMPLE", "BITPIX", "NAXIS", "EXTEND", "FITSTYPE", "OBS_MODE", "DATE-OBS", "OBSFREQ", "OBSBW", "OBSNCHAN",
        "STT_IMJD", "STT_SMJD", "STT_OFFS",
    ];
    let mut header = cards_for(joined(first, &new.headers[0], |name| FIRST.contains(&name)))?;
    let columns = columns_for(new);
    let mut table = vec![
        ("XTENSION".to_owned(), text("BINTABLE")),
        ("BITPIX".to_owned(), int(8)),
        ("NAXIS".to_owned(), int(2)),
        ("NAXIS1".to_owned(), int(row_bytes(new))),
        ("NAXIS2".to_owned(), int(samples.div_ceil(new.block))),
        ("PCOUNT".to_owned(), int(0)),
        ("GCOUNT".to_owned(), int(1)),
        ("TFIELDS".to_owned(), int(columns.len() as u64)),
    ];
    for (i, (name, unit, count, kind, _)) in (1..).zip(columns) {
        table.push((format!("TTYPE{i}"), text(name)));
        table.push((format!("TFORM{i}"), text(&format!("{count}{kind}"))));
        if !unit.is_empty() {
            table.push((format!("TUNIT{i}"), text(unit)));
        }
        let bits = new.block * new.bits.min(8);
        if name == "DATA" && bits.is_multiple_of(8) {
            let samples = bits / 8;
            table.push((format!("TDIM{i}"), text(&format!("({},{},{samples})", new.channels, new.polarizations))));
        }
    }
    let kind = match new.polarizations {
        1 => "AA+BB",
        2 => "AABB",
        _ => "AABBCRCI",
    };
    let own = vec![
        ("EXTNAME", text("SUBINT")),
        ("EXTVER", int(1)),
        ("INT_TYPE", text("TIME")),
        ("INT_UNIT", text("SEC")),
        ("SCALE", text("FluxDen")),
        ("POL_TYPE", text(kind)),
        ("NPOL", int(new.polarizations)),
        ("TBIN", Value::Float(new.step)),
        ("NBIN", int(1)),
        ("NBITS", int(new.bits)),
        ("ZERO_OFF", Value::Float(0.0)),
        ("SIGNINT", int(u64::from(new.dtype == DType::Int8))),
        ("NSUBOFFS", int(0)),
        ("NCHAN", int(new.channels)),
        ("CHAN_BW", Value::Float(middle.1 / new.channels as f64)),
        ("NCHNOFFS", int(0)),
        ("NSBLK", int(new.block)),
        ("NSTOT", int(samples)),
    ];
    const SECOND: [&str; 20] = [
        "XTENSION", "BITPIX", "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "EXTNAME", "INT_TYPE", "INT_UNIT", "NPOL",
        "TBIN", "NBIN", "NBITS", "SIGNINT", "NSUBOFFS", "NCHAN", "CHAN_BW", "NCHNOFFS", "NSBLK", "NSTOT",
    ];
    // Also all that is about a column.
    let is_own = |name: &str| {
        let start = name.trim_end_matches(|letter: char| letter.is_ascii_digit());
        let is_column = ["NAXIS", "TTYPE", "TFORM", "TUNIT", "TDIM", "TSCAL", "TZERO", "TNULL", "TDISP"];
        SECOND.contains(&name) || is_column.contains(&start)
    };
    table.extend(joined(own, &new.headers[1], is_own));
    header.extend(cards_for(table)?);
    Ok(header)
}

/// Blocks with these cards.
fn cards_for(values: Vec<(String, Value)>) -> Result<Vec<u8>> {
    let mut header = vec![];
    for (name, value) in values {
        header.extend(card_of(&name, &value)?);
    }
    header.extend(b"END");
    header.resize(header.len().next_multiple_of(BLOCK as usize), b' ');
    Ok(header)
}
