//! Opens files, and reads them again if another program writes to them meanwhile.

use std::hash::Hash;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::Once;
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, files};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Origin};

use crate::header::Layout;
use crate::read::Open;

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts {
    layout: Once<Arc<Layout>>,
}

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.layout.get().map_or(0, |layout| 8 * layout.frequencies.len())
    }
}

/// A file, wherever it is.
pub struct File(Place);

enum Place {
    /// Each request looks at the file that is there now.
    Path(PathBuf),
    /// Bytes in memory, or a file on a server, which stay as they are.
    Kept(Open, String),
}

impl File {
    /// A file on a disk. This opens nothing yet.
    pub fn at(path: impl Into<PathBuf>) -> File {
        File(Place::Path(path.into()))
    }

    /// Bytes that somebody has, such as [`bolide_base::file::Bytes`].
    pub fn of(origin: impl Origin + 'static, name: &str) -> Result<File> {
        let origin: Arc<dyn Origin> = Arc::new(origin);
        let layout = Arc::new(Layout::of(&*origin).map_err(|error| error.at(name))?);
        Ok(File(Place::Kept(Open { origin, layout }, name.into())))
    }

    /// A file on a server.
    pub fn from_store(store: Arc<dyn Store>, name: &str) -> Result<File> {
        // `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
        File::of(Timed(FarFile::open(store).map_err(|error| error.at(name))?), name)
    }

    /// Make something of the file, and again if another program writes to it meanwhile.
    pub fn with<T: Hash>(&self, work: impl Fn(&Open) -> Result<T>) -> Result<T> {
        let path = match &self.0 {
            Place::Path(path) => path,
            Place::Kept(open, name) => return work(open).map_err(|error| at(error, name)),
        };
        let made = steady(|| {
            // If somebody has read this file before, it is still open, and its header is known.
            let file = files::open(path)?;
            let known = file.known::<Facts>();
            let origin: Arc<dyn Origin> = Arc::new(Disk::from(file.clone()));
            let layout = known.layout.get_or_try_init(|| Layout::of(&*origin).map(Arc::new));
            let made = layout.and_then(|layout| {
                let layout = layout.clone();
                work(&Open { origin, layout })
            });
            // This comes last, and also after an error, because half of a new file looks like a damaged one.
            file.check()?;
            made
        });
        made.map_err(|error| at(error, &path.display().to_string()))
    }
}

/// What somebody has asked for in the wrong way is not a matter of the file.
fn at(error: Error, name: &str) -> Error {
    match error {
        Error::Missing(_) | Error::Forbidden(_) | Error::Argument(_) => error,
        error => error.at(name),
    }
}
