//! What the headers of files say.

use bolide_base::{DType, Error, Result, Source};

/// A value of a header.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl Value {
    pub fn int(&self) -> Option<i64> {
        match self {
            Value::Int(number) => Some(*number),
            _ => None,
        }
    }

    pub fn float(&self) -> Option<f64> {
        match self {
            Value::Int(number) => Some(*number as f64),
            Value::Float(number) => Some(*number),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Value::Text(text) => Some(text),
            _ => None,
        }
    }
}

/// Names and values, in the order of the file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header(pub Vec<(String, Value)>);

impl Header {
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.0.iter().find(|(known, _)| known == name).map(|(_, value)| value)
    }

    /// A whole number that has to be there, and is not negative.
    pub fn count(&self, name: &str) -> Result<u64> {
        let count = self.get(name).and_then(Value::int).and_then(|count| u64::try_from(count).ok());
        count.map_or_else(|| damaged(format!("its header has no number {name}")), Ok)
    }
}

/// A column of the table SUBINT.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    /// The first byte in a row.
    pub at: u64,
    /// So many numbers, or bytes of what is no number.
    pub count: u64,
    /// The letter of its type in FITS.
    pub kind: u8,
    /// Whether its numbers are to be scaled as any column of FITS can be.
    pub is_scaled: bool,
}

impl Column {
    pub fn dtype(&self) -> Option<DType> {
        Some(match self.kind {
            b'B' => DType::UInt8,
            b'I' => DType::Int16,
            b'J' => DType::Int32,
            b'K' => DType::Int64,
            b'E' => DType::Float32,
            b'D' => DType::Float64,
            _ => return None,
        })
    }
}

/// How to make numbers of the ones in PSRFITS: `((number - zero) * scale + offset) * weight`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scales {
    pub zero: f32,
    /// Columns with a number for each channel of each polarization, and with one for each channel.
    pub scale: Option<Column>,
    pub offset: Option<Column>,
    pub weight: Option<Column>,
}

/// A row of the file has some samples, each of which has all polarizations, each of which has all channels, each of
/// which has all bins of a pulse.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    /// For PSRFITS those of the file and of SUBINT, and for SIGPROC a single one.
    pub headers: Vec<Header>,
    /// Samples or subintegrations, polarizations, channels, and bins.
    pub shape: [u64; 4],
    /// Whether the last axis means something.
    pub is_folded: bool,
    /// The bits of a number.
    pub bits: u64,
    /// What the numbers are in memory.
    pub dtype: DType,
    /// Whether the numbers begin with the highest byte, or in a byte with the highest bits.
    pub is_big: bool,
    /// The first number of the file.
    pub at: u64,
    /// The bytes from one row to the next, and the samples in a row.
    pub row: u64,
    pub samples: u64,
    /// The first byte of the table, its columns and rows. SIGPROC has none.
    pub table: Option<(u64, Vec<Column>, u64)>,
    pub scales: Option<Scales>,
    /// In MHz.
    pub frequencies: Vec<f64>,
    /// Seconds from one sample to the next.
    pub step: Option<f64>,
}

pub fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

fn unsupported<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(what.into()))
}

impl Layout {
    pub fn of(file: &dyn Source) -> Result<Layout> {
        let head = file.read_range(0..file.size().min(16))?;
        let layout = if head.starts_with(b"SIMPLE  =") {
            psrfits(file)
        } else if head.get(4..) == Some(b"HEADER_START") {
            sigproc(file)
        } else {
            return Err(Error::File("this is neither a SIGPROC filterbank file nor a FITS file".into()));
        }?;
        // A small file can claim to have very many channels, and nobody should make memory for them.
        if layout.numbers(layout.samples).is_none() {
            return damaged("it has an impossible shape");
        }
        Ok(layout)
    }

    /// The bytes of so many samples, if that is a number.
    pub fn numbers(&self, samples: u64) -> Option<u64> {
        let count = self.shape[1..].iter().try_fold(samples, |all, len| all.checked_mul(*len))?;
        count.checked_mul(self.bits).map(|bits| bits.div_ceil(8))
    }
}

/// Reads one value after the other.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let found = self.bytes[self.at..].first_chunk().copied();
        self.at += N;
        found.map_or_else(|| damaged("it ends within its header"), Ok)
    }

    fn int(&mut self) -> Result<i64> {
        self.take().map(|bytes| i32::from_le_bytes(bytes).into())
    }

    fn float(&mut self) -> Result<f64> {
        self.take().map(f64::from_le_bytes)
    }

    fn text(&mut self) -> Result<String> {
        let len = self.int()?;
        // SIGPROC itself has room for 80 letters. Some programs write longer paths.
        let Some(len) = usize::try_from(len).ok().filter(|len| *len < 4096) else {
            return damaged("its header has a text of an impossible length");
        };
        let Some(text) = self.bytes[self.at..].get(..len) else { return damaged("it ends within its header") };
        self.at += len;
        Ok(String::from_utf8_lossy(text).into_owned())
    }
}

/// The longest header of SIGPROC. Only a table of frequencies makes one long.
const LONGEST: u64 = 1 << 20;

fn sigproc(file: &dyn Source) -> Result<Layout> {
    let bytes = file.read_range(0..file.size().min(LONGEST))?;
    let mut reader = Reader { bytes: &bytes, at: 0 };
    let mut header = Header::default();
    let mut frequencies = vec![];
    reader.text()?;
    loop {
        let name = reader.text()?;
        let value = match name.as_str() {
            "HEADER_END" => break,
            "FREQUENCY_START" | "FREQUENCY_END" => continue,
            "fchannel" => {
                frequencies.push(reader.float()?);
                continue;
            }
            "telescope_id" | "machine_id" | "data_type" | "barycentric" | "pulsarcentric" | "nbits" | "nsamples"
            | "nchans" | "nifs" | "nbeams" | "ibeam" | "nbins" => Value::Int(reader.int()?),
            "npuls" => Value::Int(i64::from_le_bytes(reader.take()?)),
            "signed" => Value::Int(i8::from_le_bytes(reader.take()?).into()),
            "az_start" | "za_start" | "src_raj" | "src_dej" | "tstart" | "tsamp" | "fch1" | "foff" | "refdm"
            | "period" => Value::Float(reader.float()?),
            "rawdatafile" | "source_name" => Value::Text(reader.text()?),
            // Nobody knows how many bytes follow such a name.
            _ => return unsupported(format!("the header of this file has the unknown name {name:?}")),
        };
        header.0.push((name, value));
    }
    if header.get("nbins").and_then(Value::int).is_some_and(|bins| bins > 1) {
        return unsupported("this file of SIGPROC has folded pulses, which are not read");
    }
    let channels = header.count("nchans")?;
    let polarizations = if header.get("nifs").is_some() { header.count("nifs")? } else { 1 };
    let bits = header.count("nbits")?;
    let is_signed = header.get("signed").and_then(Value::int).is_some_and(|signed| signed != 0);
    let dtype = match (bits, is_signed) {
        (1 | 2 | 4 | 8, false) => DType::UInt8,
        (8, true) => DType::Int8,
        (16, false) => DType::UInt16,
        (16, true) => DType::Int16,
        (32, _) => DType::Float32,
        _ => return unsupported(format!("numbers of {bits} bits")),
    };
    let sample = channels.checked_mul(polarizations).and_then(|count| count.checked_mul(bits));
    let Some(sample @ 1..) = sample else { return damaged("it has an impossible number of channels") };
    if !sample.is_multiple_of(8) {
        return unsupported("a sample of this file does not end with a whole byte");
    }
    let at = reader.at as u64;
    // The number in the header is often wrong, also in files of SIGPROC itself, so the length of the file counts.
    let samples = file.size().saturating_sub(at) / (sample / 8);
    if frequencies.is_empty()
        && let (Some(first), Some(step)) = (header.get("fch1"), header.get("foff"))
        && let (Some(first), Some(step)) = (first.float(), step.float())
        // Of a damaged file, only what is in the file can be large.
        && channels <= 8 * file.size()
    {
        frequencies = (0..channels).map(|i| first + i as f64 * step).collect();
    }
    Ok(Layout {
        step: header.get("tsamp").and_then(Value::float),
        headers: vec![header],
        shape: [samples, polarizations, channels, 1],
        is_folded: false,
        bits,
        dtype,
        is_big: false,
        at,
        row: sample / 8 * samples,
        samples: samples.max(1),
        table: None,
        scales: None,
        frequencies,
    })
}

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
        for card in block.as_chunks::<80>().0 {
            let card: String = card.iter().map(|&byte| char::from(byte)).collect();
            let (name, rest) = card.split_at(card.char_indices().nth(8).map_or(card.len(), |(i, _)| i));
            let name = name.trim_end();
            if name == "END" {
                return Ok((header, at));
            }
            if let Some(value) = rest.strip_prefix("= ").and_then(value_of) {
                header.0.push((name.into(), value));
            }
        }
    }
    damaged("a header has no end")
}

/// The value in front of the comment of a card.
fn value_of(text: &str) -> Option<Value> {
    let text = text.trim_start();
    if let Some(quoted) = text.strip_prefix('\'') {
        let mut value = String::new();
        let mut letters = quoted.chars().peekable();
        while let Some(letter) = letters.next() {
            // Two quotes stand for one.
            if letter == '\'' && letters.next_if_eq(&'\'').is_none() {
                break;
            }
            value.push(letter);
        }
        value.truncate(value.trim_end().len());
        return Some(Value::Text(value));
    }
    let word = text.split('/').next()?.trim();
    match word {
        "" => None,
        "T" => Some(Value::Bool(true)),
        "F" => Some(Value::Bool(false)),
        _ => word.parse().map(Value::Int).or_else(|_| word.replace(['D', 'd'], "E").parse().map(Value::Float)).ok(),
    }
}

/// The bytes of what is behind a header, with the ones that fill up its last block.
fn size_of_data(header: &Header) -> Option<u64> {
    let axes = header.count("NAXIS").ok()?;
    if axes == 0 {
        return Some(0);
    }
    let bits = header.get("BITPIX")?.int()?.unsigned_abs();
    let other = |name, otherwise| header.get(name).map_or(Some(otherwise), |_| header.count(name).ok());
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
        let form = header.get(&format!("TFORM{i}")).and_then(Value::text).unwrap_or_default();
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
        let name = header.get(&format!("TTYPE{i}")).and_then(Value::text).unwrap_or_default();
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

fn psrfits(file: &dyn Source) -> Result<Layout> {
    let (first, mut at) = cards(file, 0)?;
    let mut skipped = size_of_data(&first);
    let header = loop {
        let next = skipped.and_then(|size| at.checked_add(size));
        let Some(start) = next.filter(|next| *next < file.size()) else {
            return unsupported("this FITS file has no table SUBINT, so it is not of the kind PSRFITS");
        };
        let (header, end) = cards(file, start)?;
        at = end;
        if header.get("EXTNAME").and_then(Value::text) == Some("SUBINT") {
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
    let number = |name| header.get(name).and_then(Value::int).and_then(|number| u64::try_from(number).ok());
    let bins = number("NBIN").unwrap_or(1).max(1);
    let is_folded = bins > 1 || first.get("OBS_MODE").and_then(Value::text).is_some_and(|mode| mode != "SEARCH");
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
        zero: header.get("ZERO_OFF").and_then(Value::float).filter(|zero| zero.is_finite()).unwrap_or(0.0) as f32,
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
    let Some(shape) = rows.checked_mul(samples) else { return damaged("it has an impossible shape") };
    Ok(Layout {
        step: header.get("TBIN").and_then(Value::float).filter(|_| !is_folded),
        headers: vec![first, header],
        shape: [shape, polarizations, channels, bins],
        is_folded,
        bits,
        dtype,
        is_big: true,
        at: at + data.at,
        row,
        samples: samples.max(1),
        table: Some((at, columns, rows)),
        scales: Some(scales),
        frequencies,
    })
}

fn numbers<const N: usize>(file: &dyn Source, at: u64, count: u64, make: fn([u8; N]) -> f64) -> Result<Vec<f64>> {
    let bytes = file.read_range(at..at + count * N as u64)?;
    Ok(bytes.as_chunks::<N>().0.iter().map(|bytes| make(*bytes)).collect())
}
