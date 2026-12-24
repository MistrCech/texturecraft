use std::sync::{OnceLock, Weak};

use crate::tile::{ReadTiles, TileSlots};

/// Identity of the current pixels without retaining the shared table or lazy source.
#[derive(Clone, Debug)]
pub struct TileIdentity(pub(crate) TileOrigin);

#[derive(Clone, Debug)]
pub(crate) enum TileOrigin {
    Table(Weak<OnceLock<Option<TileSlots>>>),
    Source(Weak<ReadTiles>),
}
