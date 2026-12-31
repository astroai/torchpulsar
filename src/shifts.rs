//! Sums of all channels, each with a shift in time, for many dispersion measures at once.
//!
//! Channels that are close to each other have the same shifts against each other for many dispersion measures. Their sum
//! is made only once here for all of these, then the sums of two such groups, and so on. The results are the same as
//! those of adding all channels for each dispersion measure, but for the last digits, and take a small part of the
//! work.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use bolide_base::{Error, Result, pool};

/// Groups are joined as long as they have less different sums than this part of the dispersion measures.
const WORTH: f64 = 0.7;
/// So many numbers of the sums of a group fit into the cache of a processor.
const CACHE: usize = 1 << 17;
/// The samples that a thread makes at a time at least, because it needs some more than those of its own.
const LEAST: usize = 1 << 12;
/// So many dispersion measures are done together in the memory of this computer. Fewer have less in common, and the
/// sums of more do not fit into the cache.
pub const TOGETHER: usize = 256;

/// The sum of two rows, of which the other one comes from so many samples later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Row {
    pub one: u32,
    pub other: u32,
    pub shift: i64,
}

/// Channels whose sums are made together.
#[derive(Debug)]
pub struct Group {
    /// The first rows are these channels.
    pub channels: Vec<usize>,
    /// The rows behind them. Each needs only rows that are before it.
    pub rows: Vec<Row>,
    /// How many of `rows` can be made at the same time, one step after the other.
    pub steps: Vec<usize>,
    /// For each dispersion measure the row that it takes, and from how many samples later.
    pub ends: Vec<(u32, i64)>,
    /// A sample of a row has parts of samples up to so many before it, and behind it.
    before: usize,
    behind: usize,
}

/// Some dispersion measures that follow each other.
#[derive(Debug)]
pub struct Tile {
    pub sums: Range<usize>,
    pub groups: Vec<Group>,
    /// The sums take their rows from samples that are up to so many apart.
    spread: usize,
}

/// How to add channels with these shifts.
#[derive(Debug)]
pub struct Shifts {
    channels: usize,
    sums: usize,
    pub tiles: Vec<Tile>,
}

/// Channels that follow each other, and the different ways in which they are shifted against the first of them.
struct Node {
    channels: Range<usize>,
    /// Which way each dispersion measure has.
    ways: Vec<u32>,
    /// The two halves, and the rows that add ways of the one and of the other. A single channel has none.
    halves: Option<(Box<Node>, Box<Node>, Vec<Row>)>,
}

impl Node {
    /// How many sums are above a single channel.
    fn height(&self) -> usize {
        self.halves.as_ref().map_or(0, |(one, other, _)| 1 + one.height().max(other.height()))
    }

    /// Both together, or each alone if that is less work.
    fn join(one: Node, other: Node, shift_of: impl Fn(usize) -> i64) -> Vec<Node> {
        let most = ((one.ways.len() as f64 * WORTH) as usize).max(1);
        let mut known: HashMap<Row, u32> = HashMap::new();
        let mut rows = vec![];
        let mut ways = Vec::with_capacity(one.ways.len());
        for (i, (a, b)) in one.ways.iter().zip(&other.ways).enumerate() {
            let row = Row { one: *a, other: *b, shift: shift_of(i) };
            ways.push(match known.entry(row) {
                Entry::Occupied(found) => *found.get(),
                Entry::Vacant(_) if rows.len() == most => return vec![one, other],
                Entry::Vacant(new) => {
                    rows.push(row);
                    *new.insert(rows.len() as u32 - 1)
                }
            });
        }
        let channels = one.channels.start..other.channels.end;
        vec![Node { channels, ways, halves: Some((Box::new(one), Box::new(other), rows)) }]
    }

    /// The nodes below this one, with this one, from the lowest on.
    fn all<'a>(&'a self, found: &mut Vec<Vec<&'a Node>>) {
        if let Some((one, other, _)) = &self.halves {
            one.all(found);
            other.all(found);
            let height = self.height();
            if found.len() < height {
                found.resize(height, vec![]);
            }
            found[height - 1].push(self);
        }
    }
}

impl Group {
    /// `delays` has all channels for each dispersion measure, and `order` says which channel is where in the node.
    fn of(node: &Node, delays: &[i64], order: &[usize]) -> Group {
        let channels = order[node.channels.clone()].to_vec();
        let mut nodes = vec![];
        node.all(&mut nodes);
        // Where the rows of each node begin.
        let mut starts: HashMap<Range<usize>, u32> =
            node.channels.clone().map(|i| (i..i + 1, (i - node.channels.start) as u32)).collect();
        let (mut rows, mut steps) = (vec![], vec![]);
        for step in nodes {
            let count = rows.len();
            for node in step {
                let (one, other, own) = node.halves.as_ref().expect("a single channel is in no step");
                starts.insert(node.channels.clone(), (channels.len() + rows.len()) as u32);
                let (one, other) = (starts[&one.channels], starts[&other.channels]);
                rows.extend(own.iter().map(|row| Row { one: one + row.one, other: other + row.other, ..*row }));
            }
            steps.push(rows.len() - count);
        }
        let start = starts[&node.channels];
        let (mut before, mut behind) = (0, 0);
        let mut ends = Vec::with_capacity(node.ways.len());
        for (delays, way) in delays.chunks_exact(order.len()).zip(&node.ways) {
            let first = delays[channels[0]];
            for channel in &channels {
                before = before.max(first - delays[*channel]);
                behind = behind.max(delays[*channel] - first);
            }
            ends.push((start + way, first));
        }
        Group { channels, rows, steps, ends, before: before as usize, behind: behind as usize }
    }

    fn all_rows(&self) -> usize {
        self.channels.len() + self.rows.len()
    }

    /// So many samples of all rows are made at once.
    fn at_once(&self) -> usize {
        (CACHE / self.all_rows()).max(self.before + self.behind).max(64)
    }

    /// The lowest and the highest shift of a sum.
    fn shifts(&self) -> (i64, i64) {
        let shifts = || self.ends.iter().map(|(_, shift)| *shift);
        (shifts().min().unwrap_or(0), shifts().max().unwrap_or(0))
    }

    /// The samples of its rows that some samples of the sums need, and that are not all zeros. `samples` is how many
    /// each channel has.
    fn span(&self, sums: Range<usize>, samples: usize) -> Range<i64> {
        let (low, high) = self.shifts();
        let start = (sums.start as i64 + low).max(-(self.behind as i64));
        start..(sums.end as i64 + high).min((samples + self.before) as i64)
    }
}

/// Where two pieces overlap, of which the second one begins `ahead` later: the same numbers in both.
fn overlap(one: usize, other: usize, ahead: i64) -> (Range<usize>, Range<usize>) {
    let skip = |ahead: i64| usize::try_from(ahead).unwrap_or(0);
    let (first, second) = (skip(ahead).min(one), skip(-ahead).min(other));
    let count = (one - first).min(other - second);
    (first..first + count, second..second + count)
}

fn add(out: &mut [f32], numbers: &[f32]) {
    out.iter_mut().zip(numbers).for_each(|(out, number)| *out += number);
}

/// Add numbers to a piece that begins `ahead` before them. What does not fit is left out.
fn add_at(out: &mut [f32], numbers: &[f32], ahead: i64) {
    let (to, from) = overlap(out.len(), numbers.len(), ahead);
    add(&mut out[to], &numbers[from]);
}

/// Each thread has some samples of all rows of one item: which ones, and where they are.
struct Job<'a> {
    item: usize,
    samples: Range<usize>,
    rows: Vec<&'a mut [f32]>,
}

/// Cut some rows with so many samples each into pieces of about `len` samples.
fn cut<'a>(jobs: &mut Vec<Job<'a>>, item: usize, out: &'a mut [f32], samples: usize, len: usize) {
    let (first, rows) = (jobs.len(), out.len() / samples);
    for start in (0..samples).step_by(len) {
        jobs.push(Job { item, samples: start..samples.min(start + len), rows: Vec::with_capacity(rows) });
    }
    for row in out.chunks_exact_mut(samples) {
        jobs[first..].iter_mut().zip(row.chunks_mut(len)).for_each(|(job, piece)| job.rows.push(piece));
    }
}

impl Tile {
    /// `delays` has all channels for each of these dispersion measures.
    fn new(sums: Range<usize>, delays: &[i64], channels: usize) -> Tile {
        // Channels with similar delays are close to each other in the order of the largest dispersion measure.
        let range = |row: &&[i64]| row.iter().max().zip(row.iter().min()).map_or(0, |(high, low)| high - low);
        let widest = delays.chunks_exact(channels).max_by_key(range).expect("there is a row");
        let mut order: Vec<usize> = (0..channels).collect();
        order.sort_by_key(|channel| widest[*channel]);
        let mut nodes: Vec<Vec<Node>> =
            (0..channels).map(|i| vec![Node { channels: i..i + 1, ways: vec![0; sums.len()], halves: None }]).collect();
        while nodes.len() > 1 {
            let mut rest = nodes.into_iter();
            nodes = vec![];
            while let Some(mut one) = rest.next() {
                nodes.push(match rest.next() {
                    Some(mut other) if one.len() == 1 && other.len() == 1 => {
                        let (one, other) = (one.remove(0), other.remove(0));
                        let (a, b) = (order[one.channels.start], order[other.channels.start]);
                        Node::join(one, other, |sum| delays[sum * channels + b] - delays[sum * channels + a])
                    }
                    other => {
                        one.extend(other.into_iter().flatten());
                        one
                    }
                });
            }
        }
        let groups: Vec<Group> = nodes.iter().flatten().map(|node| Group::of(node, delays, &order)).collect();
        let spreads = groups.iter().map(|group| (group.shifts().1 - group.shifts().0) as usize);
        Tile { sums, spread: spreads.max().unwrap_or(0), groups }
    }
}

impl Shifts {
    /// `delays` has a row for each dispersion measure, with a number of samples for each channel. So many dispersion
    /// measures share their work.
    pub fn new(delays: &[i64], channels: usize, together: usize) -> Result<Shifts> {
        let together = together.max(1);
        if channels == 0 || delays.is_empty() || !delays.len().is_multiple_of(channels) || channels > 1 << 24 {
            return Err(Error::Argument("there are no delays, or not one for each channel".into()));
        }
        // Then any sum of two of them, and of a number of samples, is a number.
        if delays.iter().any(|delay| delay.unsigned_abs() > 1 << 40) {
            return Err(Error::Argument("a delay is too long".into()));
        }
        let sums = delays.len() / channels;
        let parts = (0..sums).step_by(together).map(|first| first..sums.min(first + together)).collect();
        let tiles = pool::map_each(parts, pool::available(), |sums: Range<usize>| {
            let delays = &delays[sums.start * channels..sums.end * channels];
            Ok::<_, Error>(Tile::new(sums, delays, channels))
        })?;
        Ok(Shifts { channels, sums, tiles })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The dispersion measures.
    pub fn sums(&self) -> usize {
        self.sums
    }

    fn check(&self, numbers: usize, out: usize, samples: usize, length: usize) -> Result<()> {
        let count = |rows: usize, samples: usize| rows.checked_mul(samples).filter(|count| *count > 0);
        let items = |all: usize, size: Option<usize>| match size {
            Some(size) => all.is_multiple_of(size).then_some(all / size),
            None => (all == 0).then_some(0),
        };
        let (channels, sums) = (count(self.channels, samples), count(self.sums, length));
        match (items(numbers, channels), items(out, sums)) {
            (Some(one), Some(other)) if one == other || channels.is_none() || sums.is_none() => Ok(()),
            _ => Err(Error::Argument("the numbers do not have the shape that the delays say".into())),
        }
    }

    /// The sums of `length` samples. `numbers` has items with a row of `samples` numbers for each channel, and `out`
    /// has items with a row of `length` for each dispersion measure. A sample that no channel has counts as 0.
    pub fn add(&self, numbers: &[f32], samples: usize, out: &mut [f32], length: usize) -> Result<()> {
        self.check(numbers.len(), out.len(), samples, length)?;
        out.fill(0.0);
        if numbers.is_empty() || out.is_empty() {
            return Ok(());
        }
        let size = self.channels * samples;
        // A thread also needs the rows for the samples that other sums take earlier or later.
        let mut all = vec![];
        for (item, mut out) in out.chunks_exact_mut(self.sums * length).enumerate() {
            for tile in &self.tiles {
                let rows = out.split_off_mut(..tile.sums.len() * length).expect("the tiles have all sums");
                let mut jobs = vec![];
                // A thread also needs the rows for the samples that other sums take earlier or later.
                cut(&mut jobs, item, rows, length, LEAST.max(8 * tile.spread));
                all.extend(jobs.into_iter().map(|job| (tile, job)));
            }
        }
        pool::run_each(all, pool::available(), |(tile, mut job)| {
            let numbers = &numbers[job.item * size..][..size];
            let mut memory = vec![];
            for group in &tile.groups {
                let (span, at_once) = (group.span(job.samples.clone(), samples), group.at_once());
                let width = group.before + at_once + group.behind;
                memory.resize(memory.len().max(group.all_rows() * width), 0.0);
                let mut start = span.start;
                while start < span.end {
                    let end = span.end.min(start + at_once as i64);
                    let first = start - group.before as i64;
                    for (row, channel) in memory.chunks_exact_mut(width).zip(&group.channels) {
                        row.fill(0.0);
                        add_at(row, &numbers[channel * samples..][..samples], -first);
                    }
                    for (i, row) in group.rows.iter().enumerate() {
                        let (made, rest) = memory.split_at_mut((group.channels.len() + i) * width);
                        let row_of = |i: u32| &made[i as usize * width..][..width];
                        sum(&mut rest[..width], row_of(row.one), row_of(row.other), row.shift);
                    }
                    let center = group.before..group.before + (end - start) as usize;
                    for (out, (row, shift)) in job.rows.iter_mut().zip(&group.ends) {
                        let row = &memory[*row as usize * width..][center.clone()];
                        add_at(out, row, start - shift - job.samples.start as i64);
                    }
                    start = end;
                }
            }
            Ok(())
        })
    }

    /// The other direction, for gradients: each channel gets the numbers of all sums that it is in. `numbers` has
    /// items with a row of `length` for each dispersion measure, and `out` has those with a row of `samples` for each
    /// channel.
    pub fn spread(&self, numbers: &[f32], length: usize, out: &mut [f32], samples: usize) -> Result<()> {
        self.check(out.len(), numbers.len(), samples, length)?;
        out.fill(0.0);
        if numbers.is_empty() || out.is_empty() {
            return Ok(());
        }
        let size = self.sums * length;
        let mut jobs = vec![];
        for (item, out) in out.chunks_exact_mut(self.channels * samples).enumerate() {
            cut(&mut jobs, item, out, samples, LEAST);
        }
        pool::run_each(jobs, pool::available(), |mut job| {
            let numbers = &numbers[job.item * size..][..size];
            let mut memory: Vec<f32> = vec![];
            for (tile, group) in self.tiles.iter().flat_map(|tile| tile.groups.iter().map(move |group| (tile, group))) {
                let numbers = &numbers[tile.sums.start * length..tile.sums.end * length];
                let at_once = group.at_once();
                let width = group.behind + at_once + group.before;
                for start in job.samples.clone().step_by(at_once) {
                    let end = job.samples.end.min(start + at_once);
                    let first = start as i64 - group.behind as i64;
                    memory.clear();
                    memory.resize(group.all_rows() * width, 0.0);
                    for (sum, (row, shift)) in numbers.chunks_exact(length).zip(&group.ends) {
                        add_at(&mut memory[*row as usize * width..][..width], sum, shift - first);
                    }
                    for (i, row) in group.rows.iter().enumerate().rev() {
                        let (made, rest) = memory.split_at_mut((group.channels.len() + i) * width);
                        let rest = &rest[..width];
                        add(&mut made[row.one as usize * width..][..width], rest);
                        add_at(&mut made[row.other as usize * width..][..width], rest, row.shift);
                    }
                    for (row, channel) in memory.chunks_exact(width).zip(&group.channels) {
                        let out = &mut job.rows[*channel][start - job.samples.start..end - job.samples.start];
                        add(out, &row[group.behind..]);
                    }
                }
            }
            Ok(())
        })
    }
}

/// One row, and another one from `shift` samples later.
fn sum(out: &mut [f32], one: &[f32], other: &[f32], shift: i64) {
    let (to, from) = overlap(out.len(), other.len(), -shift);
    // The numbers outside of both are never used, but have to be the same each time.
    out[..to.start].copy_from_slice(&one[..to.start]);
    out[to.end..].copy_from_slice(&one[to.end..]);
    let both = one[to.clone()].iter().zip(&other[from]);
    out[to].iter_mut().zip(both).for_each(|(out, (one, other))| *out = one + other);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that are not random, but look like it.
    fn some(count: usize, seed: u64) -> impl Iterator<Item = u64> {
        (0..count as u64).map(move |i| {
            let mixed = (i + seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            (mixed ^ mixed >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 40
        })
    }

    #[test]
    fn all_sums_are_those_of_the_channels() {
        for (channels, sums, longest, samples, length, sign) in [
            (1, 1, 0, 10, 10, 1),
            (1, 3, 5, 20, 30, 1),
            (7, 40, 60, 300, 300, 1),
            (64, 50, 200, 500, 420, -1),
            (100, 33, 40_000, 30_000, 20_000, 1),
            (33, 5, 9, 4, 4, 1),
        ] {
            let mut delays: Vec<i64> = vec![];
            for sum in 0..sums {
                for channel in 0..channels {
                    // Not in the order of the channels, and not all of one sign.
                    let place = (channel * 5 % channels.max(1)) as f64 / channels as f64;
                    let delay = place * place * longest as f64 * (sum as f64 / sums as f64) - 3.0;
                    delays.push(sign * delay.round() as i64);
                }
            }
            let shifts = Shifts::new(&delays, channels, 16).unwrap();
            let items = 2;
            let numbers: Vec<f32> = some(items * channels * samples, 1).map(|n| (n % 100) as f32).collect();
            let mut found = vec![1.0; items * sums * length];
            shifts.add(&numbers, samples, &mut found, length).unwrap();
            let others: Vec<f32> = some(items * sums * length, 7).map(|n| (n % 100) as f32).collect();
            let mut spread = vec![1.0; numbers.len()];
            shifts.spread(&others, length, &mut spread, samples).unwrap();
            let mut wanted = vec![0.0; numbers.len()];
            for item in 0..items {
                for sum in 0..sums {
                    for t in 0..length {
                        let mut all = 0.0;
                        for channel in 0..channels {
                            let from = t as i64 + delays[sum * channels + channel];
                            if (0..samples as i64).contains(&from) {
                                let from = (item * channels + channel) * samples + from as usize;
                                all += numbers[from];
                                wanted[from] += others[(item * sums + sum) * length + t];
                            }
                        }
                        assert_eq!(found[(item * sums + sum) * length + t], all);
                    }
                }
            }
            assert!(spread == wanted);
        }
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        assert!(Shifts::new(&[], 3, 1).is_err());
        assert!(Shifts::new(&[1, 2, 3, 4], 3, 1).is_err());
        assert!(Shifts::new(&[1, i64::MAX], 2, 1).is_err());
        let shifts = Shifts::new(&[0, 1, 0, 2], 2, 1).unwrap();
        assert!(shifts.add(&[0.0; 6], 3, &mut [0.0; 5], 3).is_err());
        assert!(shifts.add(&[0.0; 7], 3, &mut [0.0; 6], 3).is_err());
        assert!(shifts.add(&[0.0; 12], 3, &mut [0.0; 6], 3).is_err());
        let mut out = [1.0; 6];
        shifts.add(&[], 0, &mut out, 3).unwrap();
        assert_eq!(out, [0.0; 6]);
    }
}
