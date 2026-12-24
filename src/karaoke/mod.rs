//! Karaoke production: accompaniment, melody, timed lyrics and video.
pub mod audio;
pub mod catalog;
pub mod pitch;

use std::path::PathBuf;

/// Font file for a family of Japanese typefaces.
pub fn font(_family: &str) -> Option<PathBuf> {
    None
}
