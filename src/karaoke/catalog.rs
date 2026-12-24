use serde_json::{Map, Value};
use std::path::Path;

pub fn track_metadata(_path: &Path, _name: &str) -> Map<String, Value> {
    Map::new()
}
