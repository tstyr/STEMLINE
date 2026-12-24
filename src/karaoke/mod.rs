//! Karaoke production: accompaniment, melody, timed lyrics and video.
//!
//! The folder `karaoke` of a job holds what the user edits (`settings.json`, `melody.json`,
//! `lyrics.json`, the background) and generated audio below `audio/`.
pub mod audio;
mod canvas;
pub mod catalog;
pub mod pitch;
pub mod readings;
pub mod scene;
pub mod settings;
mod text;
pub mod video;
pub mod worker;

pub use text::font;

pub const STEMS: [&str; 4] = ["vocals", "bass", "drums", "other"];
