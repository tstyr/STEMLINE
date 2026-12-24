//! Data that is stored on disk and exchanged with the browser.
//!
//! Every type accepts what the Python version accepted, including numbers written as text,
//! and reports the same messages.
pub mod articulation;
pub mod lyrics;
pub mod music;
pub mod options;
pub mod timeline;

use serde::{Deserialize, Deserializer, de::DeserializeOwned};
use serde_json::Value;

/// Why a value was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum Invalid {
    /// A rule of the application was broken; the text is meant for the user.
    Rule(String),
    /// Wrong type, missing field or a number out of range.
    Shape(String),
}
impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Rule(text) | Self::Shape(text)) = self;
        f.write_str(text)
    }
}
impl std::error::Error for Invalid {}
pub type Checked = Result<(), Invalid>;

pub fn rule(text: impl Into<String>) -> Invalid {
    Invalid::Rule(text.into())
}
/// `Err(Rule(text))` unless `holds`.
pub fn require(holds: bool, text: &str) -> Checked {
    if holds { Ok(()) } else { Err(rule(text)) }
}
/// `Err(Shape(..))` unless `holds`.
pub fn limit(holds: bool, field: &str) -> Checked {
    if holds { Ok(()) } else { Err(Invalid::Shape(format!("{field}: 値が範囲外です"))) }
}
pub fn within(value: f64, range: std::ops::RangeInclusive<f64>, field: &str) -> Checked {
    limit(range.contains(&value), field)
}
pub fn one_of(value: &str, allowed: &[&str], field: &str) -> Checked {
    limit(allowed.contains(&value), field)
}
pub fn at_most(text: &str, characters: usize, field: &str) -> Checked {
    limit(text.chars().count() <= characters, field)
}

/// A validated type: `check` runs after deserialization, including nested values.
pub trait Model: DeserializeOwned {
    fn check(&mut self) -> Checked;
}
pub fn parse<T: Model>(value: Value) -> Result<T, Invalid> {
    let mut parsed: T = serde_json::from_value(value).map_err(|e| Invalid::Shape(e.to_string()))?;
    parsed.check()?;
    Ok(parsed)
}
/// The JSON form of a value, as Python's `model_dump()`.
pub fn dump(value: &impl serde::Serialize) -> Value {
    serde_json::to_value(value).expect("plain data")
}

/// Numbers and switches may arrive as text, as Pydantic allows.
pub trait Lax: Sized {
    fn lax(value: Value) -> Option<Self>;
}
impl Lax for f64 {
    fn lax(value: Value) -> Option<Self> {
        match value {
            Value::Number(v) => v.as_f64(),
            Value::Bool(v) => Some(v as u8 as f64),
            Value::String(v) => v.trim().parse().ok(),
            _ => None,
        }.filter(|v: &f64| v.is_finite())
    }
}
impl Lax for i64 {
    fn lax(value: Value) -> Option<Self> {
        if let Some(v) = value.as_i64() {
            return Some(v);
        }
        if let Value::String(v) = &value {
            return v.trim().parse().ok();
        }
        f64::lax(value).filter(|v| v.fract() == 0. && v.abs() < 9e15).map(|v| v as i64)
    }
}
impl Lax for bool {
    fn lax(value: Value) -> Option<Self> {
        match value {
            Value::Bool(v) => Some(v),
            Value::Number(v) => match v.as_f64() { Some(0.) => Some(false), Some(1.) => Some(true), _ => None },
            Value::String(v) => match &*v.to_lowercase() {
                "true" | "1" | "on" | "yes" | "y" | "t" => Some(true),
                "false" | "0" | "off" | "no" | "n" | "f" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }
}
impl<T: Lax> Lax for Option<T> {
    fn lax(value: Value) -> Option<Self> {
        if value.is_null() { Some(None) } else { T::lax(value).map(Some) }
    }
}
impl<T: Lax> Lax for Vec<T> {
    fn lax(value: Value) -> Option<Self> {
        if let Value::Array(items) = value { items.into_iter().map(T::lax).collect() } else { None }
    }
}
/// `#[serde(deserialize_with = "lax")]` for numbers, switches, and options or lists of them.
pub fn lax<'de, D: Deserializer<'de>, T: Lax>(source: D) -> Result<T, D::Error> {
    T::lax(Value::deserialize(source)?).ok_or_else(|| serde::de::Error::custom("数値または真偽値が不正です"))
}
pub fn yes() -> bool {
    true
}
