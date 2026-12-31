//! Headers: names and values, and the dates in them.

use bolide_base::{Error, Result, Source};

/// A value of a header.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl Value {
    /// A whole number. The headers of voltages have some of them in quotes.
    pub fn int(&self) -> Option<i64> {
        match self {
            Value::Int(number) => Some(*number),
            Value::Text(text) => text.trim().parse().ok(),
            _ => None,
        }
    }

    pub fn float(&self) -> Option<f64> {
        match self {
            Value::Int(number) => Some(*number as f64),
            Value::Float(number) => Some(*number),
            Value::Text(text) => text.trim().parse().ok(),
            Value::Bool(_) => None,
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

    pub fn int(&self, name: &str) -> Option<i64> {
        self.get(name).and_then(Value::int)
    }

    /// A number that is neither infinite nor missing.
    pub fn float(&self, name: &str) -> Option<f64> {
        self.get(name).and_then(Value::float).filter(|number| number.is_finite())
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(Value::text)
    }

    /// A whole number that has to be there, and is not negative.
    pub fn count(&self, name: &str) -> Result<u64> {
        let count = self.int(name).and_then(|count| u64::try_from(count).ok());
        count.map_or_else(|| damaged(format!("its header has no number {name}")), Ok)
    }

    /// The same for one that has a usual value, if the header does not say it.
    pub fn count_or(&self, name: &str, usual: u64) -> Result<u64> {
        if self.get(name).is_some() { self.count(name) } else { Ok(usual) }
    }
}

pub fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

pub fn unsupported<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(what.into()))
}

/// The name of a card with 80 letters, and its value, if it has one.
pub fn card(bytes: &[u8; 80]) -> (String, Option<Value>) {
    let card: String = bytes.iter().map(|&byte| char::from(byte)).collect();
    let (name, rest) = card.split_at(card.char_indices().nth(8).map_or(card.len(), |(i, _)| i));
    // The headers of voltages can have a value right behind the sign.
    (name.trim_end().into(), rest.strip_prefix('=').and_then(value_of))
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
    match text.split('/').next()?.trim() {
        "" => None,
        "T" => Some(Value::Bool(true)),
        "F" => Some(Value::Bool(false)),
        word => number(word),
    }
}

/// A number, or None if this is something else.
pub fn number(word: &str) -> Option<Value> {
    // Rust would also take "inf" and "nan".
    if !word.bytes().any(|byte| byte.is_ascii_digit()) {
        return None;
    }
    word.parse().map(Value::Int).or_else(|_| word.replace(['D', 'd'], "E").parse().map(Value::Float)).ok()
}

/// A moment: a day, as a modified Julian date, and the seconds since it began. Together they are exact to less than a
/// nanosecond, which a single number is not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub day: i64,
    pub seconds: f64,
    /// It can be wrong by so many seconds, because a file has it as a single number.
    pub error: f64,
}

/// The seconds of a day.
pub const DAY: f64 = 86400.0;

impl Moment {
    pub fn of(day: i64, seconds: f64) -> Moment {
        Moment { day, seconds: 0.0, error: 0.0 }.later(seconds)
    }

    /// From a date with the part of the day behind the point. None for 0, which stands for no date, and for others
    /// that no recording has.
    pub fn of_date(date: f64) -> Option<Moment> {
        (1.0..1e7).contains(&date).then(|| Moment { error: 2e-6, ..Moment::of(date as i64, date.fract() * DAY) })
    }

    pub fn later(self, seconds: f64) -> Moment {
        let all = self.seconds + seconds;
        let days = (all / DAY).floor();
        Moment { day: self.day.saturating_add(days as i64), seconds: all - days * DAY, error: self.error }
    }

    /// The seconds from another moment to this one.
    pub fn since(self, other: Moment) -> f64 {
        self.day.saturating_sub(other.day) as f64 * DAY + (self.seconds - other.seconds)
    }

    pub fn date(self) -> f64 {
        self.day as f64 + self.seconds / DAY
    }
}

/// The modified Julian date of a day of the calendar.
pub fn day_of(year: i64, month: i64, day: i64) -> i64 {
    // Years begin in March here, so that the day that only some of them have is the last one.
    let (year, month) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
    let days = 365 * year + year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400);
    days + (153 * month + 2) / 5 + day - 1 - 678_881
}

/// A year, a month and a day, from a modified Julian date.
pub fn calendar(day: i64) -> (i64, i64, i64) {
    // The other direction of `day_of`, also with years from March on, in periods of 400 years.
    let days = day + 678_881;
    let period = days.div_euclid(146_097);
    let days = days.rem_euclid(146_097);
    let year = (days - days / 1460 + days / 36_524 - days / 146_096) / 365;
    let days = days - (365 * year + year / 4 - year / 100);
    let month = (5 * days + 2) / 153;
    let day = days - (153 * month + 2) / 5 + 1;
    let (year, month) = if month < 10 { (year, month + 3) } else { (year + 1, month - 9) };
    (year + 400 * period, month, day)
}

/// A card with 80 letters, for the headers of PSRFITS and of voltages.
pub fn card_of(name: &str, value: &Value) -> Result<[u8; 80]> {
    let is_name = |letter: u8| letter.is_ascii_uppercase() || letter.is_ascii_digit() || matches!(letter, b'-' | b'_');
    let value = match value {
        Value::Bool(value) => format!("{:>20}", if *value { "T" } else { "F" }),
        Value::Int(value) => format!("{value:>20}"),
        Value::Float(value) if value.is_finite() => format!("{:>20}", float(*value)),
        Value::Float(_) => return refused(name, "a number that is infinite or none"),
        Value::Text(text) => format!("'{:<8}'", text.replace('\'', "''")),
    };
    if name.is_empty() || name.len() > 8 || !name.bytes().all(is_name) || name == "END" {
        return refused(name, "a name that is not of up to 8 capital letters, digits, - and _");
    }
    if value.len() > 70 || !value.bytes().all(|letter| matches!(letter, b' '..=b'~')) {
        return refused(name, "a text that is too long, or has letters that are not in ASCII");
    }
    let card = format!("{:<80}", format!("{name:<8}= {value}"));
    Ok(*card.as_bytes().first_chunk().expect("it has 80 letters"))
}

fn refused<T>(name: &str, why: &str) -> Result<T> {
    Err(Error::Argument(format!("the header cannot have {name:?}: it would be {why}")))
}

/// The shortest text for a number that gives the same one again.
pub fn float(number: f64) -> String {
    if number == 0.0 || (1e-4..1e15).contains(&number.abs()) { format!("{number:?}") } else { format!("{number:E}") }
}

/// Values that follow from the numbers, and then all others that have none of these names.
pub fn joined(
    own: Vec<(&str, Value)>,
    others: &[(String, Value)],
    is_own: impl Fn(&str) -> bool,
) -> Vec<(String, Value)> {
    let mut all: Vec<_> = own.into_iter().map(|(name, value)| (name.to_owned(), value)).collect();
    for (name, value) in others {
        match all.iter_mut().find(|(known, _)| known == name) {
            _ if is_own(name) => (),
            Some(known) => known.1 = value.clone(),
            None => all.push((name.clone(), value.clone())),
        }
    }
    all
}

/// Reads one value after the other.
pub struct Reader<'a> {
    bytes: &'a [u8],
    pub at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, at: 0 }
    }

    pub fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let found = self.bytes[self.at..].first_chunk().copied();
        let found = found.map_or_else(|| damaged("it ends within its header"), Ok)?;
        self.at += N;
        Ok(found)
    }

    pub fn int(&mut self) -> Result<i64> {
        self.take().map(|bytes| i32::from_le_bytes(bytes).into())
    }

    pub fn float(&mut self) -> Result<f64> {
        self.take().map(f64::from_le_bytes)
    }

    pub fn text(&mut self) -> Result<String> {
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

/// Up to so many bytes from a place on, or as many as there are.
pub fn up_to(file: &dyn Source, at: u64, count: u64) -> Result<Vec<u8>> {
    file.read_range(at.min(file.size())..at.saturating_add(count).min(file.size()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(day_of(1858, 11, 17), 0);
        assert_eq!(day_of(2000, 1, 1), 51544);
        assert_eq!(day_of(2000, 7, 1), 51726);
        assert_eq!(day_of(2024, 2, 29), 60369);
        for day in (-700_000..700_000).step_by(37) {
            let (year, month, date) = calendar(day);
            assert_eq!(day_of(year, month, date), day);
            assert!((1..=12).contains(&month) && (1..=31).contains(&date));
        }
        // A damaged file can have any number.
        assert_eq!(Moment::of(59000, 0.0).later(1e300).day, i64::MAX);
        let moment = Moment::of(59000, 86399.5).later(1.0);
        assert_eq!(moment, Moment::of(59001, 0.5));
        assert_eq!(moment.since(Moment::of(59000, 0.5)), DAY);
        assert_eq!(Moment::of_date(0.0), None);
    }

    #[test]
    fn cards() {
        let card = |text: &str| super::card(format!("{text:80}").as_bytes().first_chunk().unwrap());
        assert_eq!(card("A       = 'it''s  '  / b").1, Some(Value::Text("it's".into())));
        assert_eq!(card("TBIN    = 3.2D-07").1, Some(Value::Float(3.2e-7)));
        assert_eq!(card("NBITS   = '8       '").1.unwrap().int(), Some(8));
        assert_eq!(card("END"), ("END".into(), None));
        assert_eq!(card("X       = inf").1, None);
        for value in [
            Value::Bool(true),
            Value::Int(-7),
            Value::Float(1.234_567_890_123_456_7e-300),
            Value::Float(0.1),
            Value::Float(3e20),
            Value::Text("it's / 'so'".into()),
        ] {
            assert_eq!(super::card(&card_of("A_NAME-1", &value).unwrap()), ("A_NAME-1".into(), Some(value)));
        }
        for (name, value) in [("", 1.0), ("TOO_LONG_", 1.0), ("a", 1.0), ("X", f64::NAN)] {
            assert!(card_of(name, &Value::Float(value)).is_err());
        }
        assert!(card_of("X", &Value::Text("x".repeat(69))).is_err());
    }
}
