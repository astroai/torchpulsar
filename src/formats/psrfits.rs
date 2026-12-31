//! The tables of PSRFITS, with a search or with folded pulses.

use std::time::SystemTime;

use bolide_base::file::Bytes;
use bolide_base::{DType, Error, Result, Source};
use bolide_gather::swap;

use crate::header::{Header, Moment, Value, calendar, card, card_of, damaged, joined, unsupported};
use crate::layout::{Blocks, Column, Format, Frequencies, Last, Layout, Levels, Scales, Table};
use crate::write::{Beside, Cells, New};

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
        columns.push(Column { name: name.to_ascii_uppercase(), at, count, apart: None, kind, is_scaled });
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
    // Files from before 2008 have other names for the channels, and for the time of a sample.
    let of_channels =
        if header.get("NCHAN").is_none() && header.get("NCH_FILE").is_some() { "NCH_FILE" } else { "NCHAN" };
    let (polarizations, channels) = (header.count("NPOL")?, header.count(of_channels)?);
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
    let step = header.float("TBIN").or_else(|| header.float("TSAMP")).filter(|_| !is_folded);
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

/// A column of a new table.
struct Place {
    name: String,
    count: u64,
    dtype: DType,
}

/// The ones that each new table has, in front of the numbers of its samples. The others are behind the first of them.
fn usual(new: &New) -> Vec<(&'static str, u64, DType)> {
    let all = new.polarizations * new.channels;
    let mut columns = vec![
        ("TSUBINT", 1, DType::Float64),
        ("OFFS_SUB", 1, DType::Float64),
        ("DAT_FREQ", new.channels, DType::Float64),
        ("DAT_WTS", new.channels, DType::Float32),
        ("DAT_OFFS", all, DType::Float32),
        ("DAT_SCL", all, DType::Float32),
    ];
    if new.bins.is_some() && new.has_period {
        columns.insert(1, ("PERIOD", 1, DType::Float64));
    }
    columns
}

fn columns_for(new: &New) -> Vec<Place> {
    let place = |(name, count, dtype): (&str, u64, DType)| Place { name: name.into(), count, dtype };
    let mut all: Vec<_> = usual(new).into_iter().map(place).collect();
    all.splice(1..1, new.columns.iter().map(|(name, count, dtype)| place((name, *count, *dtype))));
    let dtype = if new.dtype.size() == 1 { DType::UInt8 } else { new.dtype };
    all.push(place(("DATA", new.bytes(new.block) / dtype.size() as u64, dtype)));
    all
}

/// The units in the definition of the format.
fn unit_of(name: &str) -> &'static str {
    match name {
        "TSUBINT" | "OFFS_SUB" | "LST_SUB" | "PERIOD" => "s",
        "DAT_FREQ" => "MHz",
        "DATA" => "Jy",
        "RA_SUB" | "DEC_SUB" | "GLON_SUB" | "GLAT_SUB" | "FD_ANG" | "POS_ANG" | "PAR_ANG" | "TEL_AZ" | "TEL_ZEN" => {
            "deg"
        }
        "AUX_DM" => "CM-3 PC",
        "AUX_RM" => "RAD M-2",
        _ => "",
    }
}

/// The letter of a type in a table.
fn letter_of(dtype: DType) -> Option<char> {
    Some(match dtype {
        DType::UInt8 => 'B',
        DType::Int16 => 'I',
        DType::Int32 => 'J',
        DType::Int64 => 'K',
        DType::Float32 => 'E',
        DType::Float64 => 'D',
        _ => return None,
    })
}

/// The columns that somebody gives beside the ones that each new table has.
pub fn more_columns(given: &[Beside], is_folded: bool) -> Result<Vec<(String, u64, DType)>> {
    let mut all: Vec<(String, u64, DType)> = vec![];
    for one in given {
        let name = one.name.to_ascii_uppercase();
        let is_known = ["TSUBINT", "OFFS_SUB", "DAT_FREQ", "DAT_WTS", "DAT_OFFS", "DAT_SCL"].contains(&&*name)
            || (is_folded && name == "PERIOD");
        let is_name = !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        if !is_name || name == "DATA" || all.iter().any(|(known, ..)| *known == name) {
            return Err(Error::Argument(format!("a table cannot have {name:?} as one more column")));
        }
        if !is_known {
            all.push((name, one.shape.iter().skip(1).product::<usize>() as u64, one.dtype));
        }
    }
    Ok(all)
}

/// The numbers of a column as the file has them, for so many rows.
pub fn cells(new: &New, given: Beside, rows: usize) -> Result<Cells> {
    let wrong = |text: String| Err(Error::Argument(text));
    let name = given.name.to_ascii_uppercase();
    let known = usual(new).into_iter().find(|(known, ..)| *known == name).map(|(_, count, dtype)| (count, dtype));
    let own = || new.columns.iter().find(|(known, ..)| *known == name).map(|(_, count, dtype)| (*count, *dtype));
    let Some((count, dtype)) = known.or_else(own) else {
        return wrong(format!("the first part of the file had no column {name}"));
    };
    let mut bytes = given.bytes;
    bytes = match (given.dtype, dtype) {
        (from, to) if from == to => bytes,
        (DType::Float64, DType::Float32) => {
            bytes.as_chunks().0.iter().flat_map(|bytes| (f64::from_ne_bytes(*bytes) as f32).to_ne_bytes()).collect()
        }
        (DType::Float32, DType::Float64) => {
            bytes.as_chunks().0.iter().flat_map(|bytes| f64::from(f32::from_ne_bytes(*bytes)).to_ne_bytes()).collect()
        }
        (from, to) => {
            return wrong(format!("the column {name} has numbers of {}, and not of {}", to.name(), from.name()));
        }
    };
    let size = count as usize * dtype.size();
    if bytes.len() != size && bytes.len() != size * rows {
        let has = bytes.len() / dtype.size();
        return wrong(format!(
            "the column {name} needs {count} numbers for each of {rows} rows, or for all, and not {has}"
        ));
    }
    if cfg!(target_endian = "little") {
        swap(&mut bytes, (dtype.size() > 1).then_some(dtype.size()));
    }
    Ok(Cells { name, size, bytes })
}

/// The bytes of a row of a new table.
pub fn row_bytes(new: &New) -> u64 {
    columns_for(new).iter().map(|column| column.count * column.dtype.size() as u64).sum()
}

/// What a row of a new table has in front of its samples. `beside` has it at `at`, and the file at `row`.
pub fn row_for(new: &New, beside: &[Cells], at: usize, row: u64, out: &mut Vec<u8>) {
    let length = new.block as f64 * new.step;
    for Place { name, count, .. } in columns_for(new) {
        let count = count as usize;
        if let Some(cells) = beside.iter().find(|cells| cells.name == name) {
            out.extend_from_slice(cells.row(at));
            continue;
        }
        match &*name {
            "TSUBINT" => out.extend(length.to_be_bytes()),
            "PERIOD" => out.extend(new.period.unwrap_or(0.0).to_be_bytes()),
            // The middle of the row.
            "OFFS_SUB" => out.extend(((row as f64 + 0.5) * length).to_be_bytes()),
            "DAT_FREQ" => {
                let frequencies = new.frequencies.iter().chain(std::iter::repeat(0.0));
                frequencies.take(count).for_each(|number| out.extend(number.to_be_bytes()));
            }
            "DAT_OFFS" => out.extend(std::iter::repeat_n(0f32.to_be_bytes(), count).flatten()),
            "DAT_WTS" | "DAT_SCL" => out.extend(std::iter::repeat_n(1f32.to_be_bytes(), count).flatten()),
            // `Writer::append` takes no rows without the others.
            _ => (),
        }
    }
}

/// All tables but SUBINT, as they are: the ephemeris and the predicted phases that pulses were folded with, what was done
/// with them since then, and what the receiver measured.
pub fn tables_of(file: &dyn Source) -> Result<Vec<u8>> {
    /// A damaged file could say that they are longer.
    const MOST: u64 = 1 << 26;
    let mut all = vec![];
    let (first, mut at) = cards(file, 0)?;
    let mut size = size_of_data(&first);
    while let Some(start) = size.and_then(|size| at.checked_add(size)).filter(|start| *start < file.size()) {
        // What is behind the last table can be anything.
        let Ok((header, behind)) = cards(file, start) else { break };
        (at, size) = (behind, size_of_data(&header));
        let Some(end) = size.and_then(|size| at.checked_add(size)).filter(|end| *end <= file.size()) else { break };
        if header.text("EXTNAME") != Some("SUBINT") {
            if all.len() as u64 + (end - start) > MOST {
                return unsupported("the other tables of this file are too long");
            }
            all.extend(file.read_range(start..end)?);
        }
    }
    Ok(all)
}

/// The tables of another file with folded pulses. The one with the history gets one more row, for this file: programs
/// take the shape of older files from there.
fn tables_for(new: &New, table: &Header, rows: u64) -> Result<Vec<u8>> {
    let file = Bytes(new.tables.clone());
    let (mut all, mut at) = (vec![], 0);
    while at < file.size() {
        let (header, behind) = cards(&file, at)?;
        let end = size_of_data(&header).and_then(|size| behind.checked_add(size)).filter(|end| *end <= file.size());
        let Some(end) = end else { return damaged("it ends within a table") };
        let axes = [header.count("NAXIS1")?, header.count("NAXIS2").unwrap_or(0)];
        let is_plain = axes[0].checked_mul(axes[1]).is_some_and(|size| size > 0 && size <= end - behind);
        if header.text("EXTNAME") == Some("HISTORY") && is_plain {
            all.extend(history(new, table, rows, &header, &new.tables[at as usize..end as usize], behind - at)?);
        } else {
            all.extend_from_slice(&new.tables[at as usize..end as usize]);
        }
        at = end;
    }
    Ok(all)
}

/// The table with the history, and a last row that is like the one before it but for what `table` says of this file.
fn history(new: &New, table: &Header, rows: u64, header: &Header, old: &[u8], data: u64) -> Result<Vec<u8>> {
    let (row, count) = (header.count("NAXIS1")? as usize, header.count("NAXIS2")? as usize);
    let end = data as usize + row * count;
    let mut made = old[..end].to_vec();
    let name = b"NAXIS2  =";
    if let Some(card) = made[..data as usize].as_chunks_mut::<80>().0.iter_mut().find(|card| card.starts_with(name)) {
        card.copy_from_slice(&card_of("NAXIS2", &Value::Int(count as i64 + 1))?);
    }
    let mut last = old[end - row..end].to_vec();
    let columns = columns_of(header)?;
    let float = |name: &str| {
        let column = columns.iter().find(|column| column.name == name && column.kind == b'D')?;
        last[column.at as usize..].first_chunk().map(|bytes| f64::from_be_bytes(*bytes))
    };
    let int = |name: &str| {
        let column = columns.iter().find(|column| column.name == name && column.kind == b'I')?;
        last[column.at as usize..].first_chunk().map(|bytes| f64::from(i16::from_be_bytes(*bytes)))
    };
    let bins = new.bins.unwrap_or(1) as f64;
    // The bins are longer if there are less of them.
    let length = float("TBIN").zip(int("NBIN")).map(|(length, before)| length * before / bins);
    let length = new.period.map(|period| period / bins).or(length);
    let middle = new.middle()?.filter(|_| !new.has_band);
    let seconds = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |time| time.as_secs());
    let ((year, month, day), time) = (calendar(40_587 + (seconds / 86_400) as i64), seconds % 86_400);
    let date = format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}", time / 3600, time / 60 % 60, time % 60);
    for column in &columns {
        let known = |name: &str| table.get(name).cloned();
        let value = match &*column.name {
            "DATE_PRO" => Some(Value::Text(date.clone())),
            "PROC_CMD" => Some(Value::Text("torchpulsar".into())),
            "NSUB" => Some(Value::Int(rows as i64)),
            "SCALE" | "POL_TYPE" | "NPOL" | "NBIN" | "NBIN_PRD" | "NCHAN" => known(&column.name),
            "TBIN" => length.map(Value::Float),
            "CTR_FREQ" => middle.map(|(middle, _)| Value::Float(middle)),
            "CHAN_BW" => middle.map(|(_, width)| Value::Float(width / new.channels as f64)),
            _ => None,
        };
        let count = column.count as usize;
        let place = &mut last[column.at as usize..];
        match (column.kind, value) {
            (b'A', Some(Value::Text(text))) => {
                let letters = text.bytes().chain(std::iter::repeat(0));
                place[..count].iter_mut().zip(letters).for_each(|(letter, new)| *letter = new);
            }
            (b'I', Some(Value::Int(number))) if count == 1 => {
                place[..2].copy_from_slice(&i16::try_from(number).unwrap_or(-1).to_be_bytes());
            }
            (b'J', Some(Value::Int(number))) if count == 1 => {
                place[..4].copy_from_slice(&i32::try_from(number).unwrap_or(-1).to_be_bytes());
            }
            (b'D', Some(Value::Float(number))) if count == 1 => place[..8].copy_from_slice(&number.to_be_bytes()),
            _ => (),
        }
    }
    made.extend(last);
    made.resize(made.len().next_multiple_of(BLOCK as usize), 0);
    Ok(made)
}

/// Everything in front of the first row of a new file with so many samples.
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
        ("OBS_MODE", text(if new.bins.is_some() { "PSR" } else { "SEARCH" })),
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
    const FIRST: [&str; 9] =
        ["SIMPLE", "BITPIX", "NAXIS", "EXTEND", "FITSTYPE", "DATE-OBS", "STT_IMJD", "STT_SMJD", "STT_OFFS"];
    // Another file with the same channels may count the band in another way.
    let is_band = |name: &str| matches!(name, "OBSFREQ" | "OBSBW" | "OBSNCHAN" | "CHAN_BW");
    // Calibrations are folded as well, with the mode CAL.
    let is_search = |value: &Value| value.text().is_none_or(|mode| mode.starts_with('S'));
    let has_mode = |(name, value): &(String, Value)| name == "OBS_MODE" && new.bins.is_some() && !is_search(value);
    let has_mode = new.headers[0].iter().any(has_mode);
    let is_own =
        |name: &str| FIRST.contains(&name) || (is_band(name) && !new.has_band) || (name == "OBS_MODE" && !has_mode);
    let mut header = cards_for(joined(first, &new.headers[0], is_own))?;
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
    for (i, Place { name, count, dtype }) in (1..).zip(columns) {
        let Some(letter) = letter_of(dtype) else {
            return Err(Error::Argument(format!("the column {name} cannot have numbers of {}", dtype.name())));
        };
        table.push((format!("TTYPE{i}"), text(&name)));
        table.push((format!("TFORM{i}"), text(&format!("{count}{letter}"))));
        if !unit_of(&name).is_empty() {
            table.push((format!("TUNIT{i}"), text(unit_of(&name))));
        }
        let bits = new.block * new.bits.min(8);
        let axes = match new.bins {
            _ if name != "DATA" => continue,
            Some(bins) => format!("({bins},{},{})", new.channels, new.polarizations),
            None if bits.is_multiple_of(8) => format!("({},{},{})", new.channels, new.polarizations, bits / 8),
            None => continue,
        };
        table.push((format!("TDIM{i}"), text(&axes)));
    }
    let kind = match new.polarizations {
        1 => "AA+BB",
        2 => "AABB",
        _ => "AABBCRCI",
    };
    // Folded pulses have 1 in place of all that is only for a search.
    let of_search = |number: u64| int(if new.bins.is_some() { 1 } else { number });
    let bins = new.bins.unwrap_or(1);
    let mut own = vec![
        ("EXTNAME", text("SUBINT")),
        ("EXTVER", int(1)),
        ("INT_TYPE", text("TIME")),
        ("INT_UNIT", text("SEC")),
        ("SCALE", text("FluxDen")),
        ("POL_TYPE", text(kind)),
        ("NPOL", int(new.polarizations)),
        ("TBIN", Value::Float(if new.bins.is_some() { new.period.unwrap_or(0.0) / bins as f64 } else { new.step })),
        ("NBIN", int(bins)),
        ("NBITS", of_search(new.bits)),
        ("ZERO_OFF", Value::Float(0.0)),
        ("SIGNINT", int(u64::from(new.dtype == DType::Int8))),
        ("NSUBOFFS", int(0)),
        ("NCHAN", int(new.channels)),
        ("CHAN_BW", Value::Float(middle.1 / new.channels as f64)),
        ("NCHNOFFS", int(0)),
        ("NSBLK", int(new.block)),
        ("NSTOT", of_search(samples)),
    ];
    if new.bins.is_some() {
        own.extend([("NBIN_PRD", int(bins)), ("PHS_OFFS", Value::Float(0.0))]);
        // If another file does not say what its times are, nobody here knows either.
        if new.headers[1].iter().all(|(name, _)| name != "NBIN") {
            own.push(("EPOCHS", text("MIDTIME")));
        }
    }
    const SECOND: [&str; 21] = [
        "NCH_FILE", "TSAMP", "NCH_STRT", "XTENSION", "BITPIX", "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "EXTNAME",
        "INT_TYPE", "INT_UNIT", "NPOL", "NBIN", "NBITS", "SIGNINT", "NSUBOFFS", "NCHAN", "NCHNOFFS", "NSBLK", "NSTOT",
    ];
    // With other bins than those of another file, what that says about the part of a turn is not true any more.
    let has_others = new.headers[1].iter().any(|(name, value)| name == "NBIN" && value.int() != Some(bins as i64));
    // Also all that is about a column.
    let is_own = |name: &str| {
        match name {
            "NBIN_PRD" | "PHS_OFFS" => return has_others,
            "CHAN_BW" => return !new.has_band,
            "TBIN" => return new.bins.is_none() || new.period.is_some(),
            _ => (),
        }
        let start = name.trim_end_matches(|letter: char| letter.is_ascii_digit());
        let is_column = ["NAXIS", "TTYPE", "TFORM", "TUNIT", "TDIM", "TSCAL", "TZERO", "TNULL", "TDISP"];
        SECOND.contains(&name) || is_column.contains(&start)
    };
    table.extend(joined(own, &new.headers[1], is_own));
    let table = Header(table);
    header.extend(tables_for(new, &table, samples)?);
    header.extend(cards_for(table.0)?);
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
