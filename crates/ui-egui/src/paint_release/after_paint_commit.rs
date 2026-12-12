use crate::uv_paint_point::UvPaintPoint;

pub(crate) enum AfterPaintCommit {
    None,
    Scripted,
    UvAnchor(UvPaintPoint),
}
