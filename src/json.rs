//! JSON text exactly as Python's `json.dumps` writes it.  Fingerprints stored by earlier
//! versions of STEMLINE are hashes of that text, so spacing, escapes and numbers must match.
use serde_json::Value;
use std::fmt::Write;

#[derive(Clone, Copy)]
pub struct Style {
    pub sorted: bool,
    pub ascii: bool,
    pub compact: bool,
}

pub fn python(value: &Value, style: Style) -> String {
    let mut out = String::new();
    write(value, style, &mut out);
    out
}

/// `repr(float)`.
pub fn float(value: f64) -> String {
    if value == 0. {
        return if value.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let digits = format!("{value:e}");
    let (mantissa, exponent) = digits.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    if (-4..16).contains(&exponent) {
        let text = format!("{value}");
        if text.contains('.') { text } else { text + ".0" }
    } else {
        format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
    }
}

fn write(value: &Value, style: Style, out: &mut String) {
    let (comma, colon) = if style.compact { (",", ":") } else { (", ", ": ") };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
        Value::Number(v) => match v.as_f64().filter(|_| v.is_f64()) {
            Some(v) => out.push_str(&float(v)),
            None => write!(out, "{v}").unwrap(),
        },
        Value::String(v) => string(v, style.ascii, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                write(item, style, out);
            }
            out.push(']');
        }
        Value::Object(items) => {
            let mut items: Vec<_> = items.iter().collect();
            if style.sorted {
                items.sort_by(|a, b| a.0.chars().cmp(b.0.chars()));
            }
            out.push('{');
            for (i, (key, item)) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                string(key, style.ascii, out);
                out.push_str(colon);
                write(item, style, out);
            }
            out.push('}');
        }
    }
}

fn string(text: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || ascii && (c as u32) > 0x7e => c.encode_utf16(&mut [0; 2]).iter().for_each(|u| write!(out, "\\u{u:04x}").unwrap()),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matches_cpython() {
        let value = json!({"b": [1, 1.0, 0.1, 1e-5, 1.5e16, 123456789012345680.0, 1e22, 0.0001, -0.0], "a": "日本\u{1f3b5}\"\\\n\u{7f}", "é": null});
        assert_eq!(python(&value, Style { sorted: true, ascii: true, compact: false }),
            r#"{"a": "\u65e5\u672c\ud83c\udfb5\"\\\n\u007f", "b": [1, 1.0, 0.1, 1e-05, 1.5e+16, 1.2345678901234568e+17, 1e+22, 0.0001, -0.0], "\u00e9": null}"#);
        assert_eq!(python(&json!({"b": true, "a": "é"}), Style { sorted: false, ascii: false, compact: true }), r#"{"b":true,"a":"é"}"#);
    }
}
