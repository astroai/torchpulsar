//! Opens files, and reads them again if another program writes to them meanwhile.

use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::Once;
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, Source, files};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Origin};
use torchhdf5::Dataset;

use crate::formats::hdf5;
use crate::frames::Kind;
use crate::header::up_to;
use crate::layout::{Blocks, Frequencies, Hints, Layout};
use crate::read::Open;

/// No header that has a file for itself is longer.
const SMALL: u64 = 1 << 20;

/// What is in a file: its layout, and its numbers if it is HDF5.
type Contents = (Arc<Layout>, Option<Dataset>);

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts {
    /// With what somebody knew about it when it was opened for the first time.
    contents: Once<(Hints, Contents)>,
}

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.contents.get().map_or(0, |(_, (layout, _))| match (&layout.frequencies, &layout.blocks) {
            (Frequencies::Listed(all), _) => 8 * all.len(),
            (_, Blocks::Frames(frames)) => match &frames.kind {
                Kind::Mark4(tracks) => tracks.memory(),
                _ => 0,
            },
            _ => 0,
        })
    }
}

/// Look what a file is. `hdf5` opens it for the library that knows HDF5.
fn look(file: &dyn Source, hints: &Hints, hdf5: impl FnOnce() -> Result<Arc<torchhdf5::File>>) -> Result<Contents> {
    let head = up_to(file, 0, 4096)?;
    let (layout, data) = if hints.series.is_none() && hdf5::is_one(&head) {
        let (layout, data) = hdf5::open(&hdf5()?)?;
        (layout, Some(data))
    } else {
        (Layout::of(file, &head, hints)?, None)
    };
    hints.check(&layout)?;
    Ok((Arc::new(layout), data))
}

/// A file, wherever it is.
pub struct File(Place);

enum Place {
    /// Each request looks at the file that is there now.
    Path(PathBuf, Hints),
    /// Bytes in memory, or a file on a server, which stay as they are.
    Kept(Open),
}

impl File {
    /// A file on a disk. This opens nothing yet.
    pub fn at(path: impl Into<PathBuf>, hints: Hints) -> File {
        File(Place::Path(path.into(), hints))
    }

    /// Bytes that somebody has, such as [`bolide_base::file::Bytes`].
    pub fn of(origin: impl Origin + 'static, name: &str, hints: Hints) -> Result<File> {
        let origin: Arc<dyn Origin> = Arc::new(origin);
        let near = torchhdf5::Place::Near(origin.clone());
        File::kept(origin, near, name, hints)
    }

    fn kept(origin: Arc<dyn Origin>, place: torchhdf5::Place, name: &str, hints: Hints) -> Result<File> {
        let hdf5 = || torchhdf5::File::new(place, None, torchhdf5::Options::default());
        let (layout, data) = look(&*origin, &hints, hdf5).map_err(|error| at(error, name))?;
        Ok(File(Place::Kept(Open { origin, layout, data, name: name.into() })))
    }

    /// A file on a server.
    pub fn from_store(store: Arc<dyn Store>, name: &str, hints: Hints) -> Result<File> {
        let file = Arc::new(FarFile::open(store).map_err(|error| error.at(name))?);
        // `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
        File::kept(Arc::new(Timed(file.clone())), torchhdf5::Place::Far(file), name, hints)
    }

    /// Make something of the file, and again if another program writes to it meanwhile.
    pub fn with<T: Hash>(&self, work: impl Fn(&Open) -> Result<T>) -> Result<T> {
        with_all(&[self], |files| work(&files[0]))
    }

    /// What errors call it.
    pub fn name(&self) -> Arc<str> {
        match &self.0 {
            Place::Path(path, _) => path.display().to_string().into(),
            Place::Kept(open) => open.name.clone(),
        }
    }
}

/// The bytes of a small file, such as one that has only the header of another.
pub fn small(path: &Path) -> Result<Vec<u8>> {
    let origin = Disk::from(files::open(path)?);
    up_to(&origin, 0, SMALL)
}

/// The same for one on a server.
pub fn small_from_store(store: Arc<dyn Store>) -> Result<Vec<u8>> {
    up_to(&FarFile::open(store)?, 0, SMALL)
}

/// Make something of several files, and again if another program writes to one of them meanwhile. All of them are open
/// at the same time, and a process can have only some hundred.
pub fn with_all<T: Hash>(files: &[&File], mut work: impl FnMut(&[Open]) -> Result<T>) -> Result<T> {
    steady(|| {
        let mut on_disk = vec![];
        let mut open = || {
            let mut opened = Vec::with_capacity(files.len());
            for file in files {
                let (path, hints) = match &file.0 {
                    Place::Kept(open) => {
                        opened.push(open.clone());
                        continue;
                    }
                    Place::Path(path, hints) => (path, hints),
                };
                let name = file.name();
                // If somebody has read this file before, it is still open, and its header is known.
                let file = files::open(path).map_err(|error| at(error, &name))?;
                on_disk.push((file.clone(), name.clone()));
                let known = file.known::<Facts>();
                let origin: Arc<dyn Origin> = Arc::new(Disk::from(file.clone()));
                // This one is open twice, because what is known about a file cannot have the file itself.
                let hdf5 = || torchhdf5::File::open(path, torchhdf5::Options::default());
                let first = known.contents.get_or_try_init(|| Ok((hints.clone(), look(&*origin, hints, hdf5)?)));
                let (layout, data) = match first.map_err(|error| at(error, &name))? {
                    (same, contents) if same == hints => contents.clone(),
                    _ => look(&*origin, hints, hdf5).map_err(|error| at(error, &name))?,
                };
                opened.push(Open { origin, layout, data, name });
            }
            Ok::<_, Error>(opened)
        };
        let opened = open();
        let made = opened.and_then(|opened| work(&opened));
        // This comes last, and also after an error, because half of a new file looks like a damaged one.
        for (file, name) in on_disk {
            file.check().map_err(|error| at(error, &name))?;
        }
        made
    })
}

/// What somebody has asked for in the wrong way is not a matter of the file.
pub fn at(error: Error, name: &str) -> Error {
    match error {
        Error::Missing(_) | Error::Forbidden(_) | Error::Argument(_) => error,
        error => error.at(name),
    }
}
