use super::{audio::Report, worker::Request};
use anyhow::{Result, bail};
use std::path::Path;
pub fn encode(_work: &Path, _request: &Request, _mix: &Path, _report: Report) -> Result<&'static str> {
    bail!("未移植です")
}
