//! The gateway's YAML (gateway.yaml, loras.yaml), read strictly: serde_norway (the maintained
//! serde_yaml) gives each error its place in the file, and these types close YAML's loopholes.
//!
//! - [`Map`]: a mapping kept in file order; a key twice is an error.
//! - [`string`], [`strings`]: a string field takes a string scalar only. `1.0`, `true` or `~` where a
//!   string is meant is an error (quote it), never the text silently. (`on`, `no` and `0600` are
//!   strings in YAML 1.2, which serde_norway reads, so they arrive as written.)
//! - [`Json`]: a free-form value (a route's `set` and `defaults`) as JSON, a key twice an error.
//!
//! Unknown keys, wrong types and duplicate fields are serde's errors, with the line and column.

use serde::de::{self, DeserializeOwned, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use std::fmt;

/// `text` (the file `path`) as a T; the error names the file, the key's path, the line and column.
pub fn parse<T: DeserializeOwned>(path: &str, text: &str) -> Result<T, String> {
    serde_norway::from_str(text).map_err(|e| {
        let e = e.to_string();
        match e.strip_prefix("duplicate key `").and_then(|k| k.strip_suffix('`')).filter(|_| !e.contains(" at line ")) {
            // serde_norway places no error of the top-level mapping: find the key's second line.
            Some(k) => match top_level_line(text, k, 2) {
                Some(n) => format!("{path}: {e} at line {n}"),
                None => format!("{path}: {e}"),
            },
            None => format!("{path}: {e}"),
        }
    })
}

/// The line (from 1) of the `nth` top-level key `k` (plain or quoted) in `text`.
fn top_level_line(text: &str, k: &str, nth: usize) -> Option<usize> {
    let keys = [format!("{k}:"), format!("\"{k}\":"), format!("'{k}':")];
    text.lines()
        .enumerate()
        .filter(|(_, l)| keys.iter().any(|x| l.starts_with(x.as_str())))
        .nth(nth - 1)
        .map(|(i, _)| i + 1)
}

/// A mapping in file order, its keys strings, a key twice an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Map<T>(pub Vec<(String, T)>);

impl<T> Default for Map<T> {
    fn default() -> Self {
        Map(Vec::new())
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Map<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
            type Value = Map<T>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a mapping")
            }
            fn visit_unit<E: de::Error>(self) -> Result<Map<T>, E> {
                Ok(Map(Vec::new()))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Map<T>, A::Error> {
                let mut out: Vec<(String, T)> = Vec::new();
                while let Some(Str(k)) = m.next_key::<Str>()? {
                    if out.iter().any(|(x, _)| *x == k) {
                        return Err(de::Error::custom(format!("duplicate key `{k}`")));
                    }
                    let v = m.next_value()?;
                    out.push((k, v));
                }
                Ok(Map(out))
            }
        }
        d.deserialize_any(V(std::marker::PhantomData))
    }
}

/// A string scalar, nothing else.
pub struct Str(pub String);

impl<'de> Deserialize<'de> for Str {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = Str;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string (quote a value such as 1.0, true or ~ meant as text)")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Str, E> {
                Ok(Str(s.to_string()))
            }
            fn visit_string<E: de::Error>(self, s: String) -> Result<Str, E> {
                Ok(Str(s))
            }
        }
        d.deserialize_any(V)
    }
}

/// `deserialize_with` for a String field.
pub fn string<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Str::deserialize(d).map(|s| s.0)
}

/// `deserialize_with` for a list of strings.
pub fn strings<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    Vec::<Str>::deserialize(d).map(|v| v.into_iter().map(|s| s.0).collect())
}

/// Any YAML value as JSON: scalars as YAML 1.2 types them, mappings in order, a key twice an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Json(pub serde_json::Value);

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde_json::Value;
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a value")
            }
            fn visit_bool<E: de::Error>(self, b: bool) -> Result<Json, E> {
                Ok(Json(Value::Bool(b)))
            }
            fn visit_i64<E: de::Error>(self, n: i64) -> Result<Json, E> {
                Ok(Json(n.into()))
            }
            fn visit_u64<E: de::Error>(self, n: u64) -> Result<Json, E> {
                Ok(Json(n.into()))
            }
            fn visit_f64<E: de::Error>(self, n: f64) -> Result<Json, E> {
                serde_json::Number::from_f64(n).map(|n| Json(Value::Number(n))).ok_or_else(|| E::custom("a number that is not finite"))
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Json, E> {
                Ok(Json(Value::String(s.to_string())))
            }
            fn visit_string<E: de::Error>(self, s: String) -> Result<Json, E> {
                Ok(Json(Value::String(s)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Json, E> {
                Ok(Json(Value::Null))
            }
            fn visit_none<E: de::Error>(self) -> Result<Json, E> {
                Ok(Json(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Json, A::Error> {
                let mut out = Vec::new();
                while let Some(Json(v)) = s.next_element()? {
                    out.push(v);
                }
                Ok(Json(Value::Array(out)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Json, A::Error> {
                let mut out = serde_json::Map::new();
                while let Some(Str(k)) = m.next_key::<Str>()? {
                    if out.contains_key(&k) {
                        return Err(de::Error::custom(format!("duplicate key `{k}`")));
                    }
                    let Json(v) = m.next_value()?;
                    out.insert(k, v);
                }
                Ok(Json(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Deserialize, Debug)]
    #[serde(deny_unknown_fields, rename_all = "kebab-case")]
    #[allow(dead_code)]
    struct T {
        #[serde(default, deserialize_with = "string")]
        name: String,
        #[serde(default, deserialize_with = "strings")]
        list: Vec<String>,
        #[serde(default)]
        flag: bool,
        #[serde(default)]
        routes: Map<Json>,
    }

    fn p(t: &str) -> Result<T, String> {
        parse("f.yaml", t)
    }

    #[test]
    fn yaml_pitfalls_are_errors_with_their_line() {
        // A string field takes strings; YAML 1.2 keeps on/no/0600 as text.
        for (t, want) in [("name: on", "on"), ("name: no", "no"), ("name: '0600'", "0600"), ("name: 0600", "0600"), ("name: \"1.0\"", "1.0")] {
            assert_eq!(p(t).unwrap().name, want, "{t}");
        }
        for t in ["name: 1.0", "name: 12", "name: true", "name: ~", "list: [a, 2]", "\n\nname: [x]"] {
            let e = p(t).unwrap_err();
            assert!(e.starts_with("f.yaml: ") && e.contains("line"), "{t}: {e}");
        }
        assert!(p("\n\nname: 1.0").unwrap_err().contains("line 3"));
        // A bool takes true/false only.
        assert!(p("flag: on").unwrap_err().contains("expected a boolean"));
        // Unknown keys, duplicate fields and duplicate map keys at any depth.
        assert!(p("nmae: x").unwrap_err().contains("unknown field `nmae`"));
        assert!(p("name: a\nname: b").unwrap_err().contains("duplicate field `name`"));
        let e = p("routes:\n  a: 1\n  b: 2\n  a: 3").unwrap_err();
        assert!(e.contains("duplicate key `a`") && e.contains("line 2"), "{e}");
        assert!(p("routes:\n  a: {x: 1, x: 2}").unwrap_err().contains("duplicate key `x`"));
        // A key twice in the top-level mapping (a model twice in loras.yaml) is placed too.
        let e = parse::<Map<Json>>("l.yaml", "a: 1\n# c\nb: 2\n\"a\": 3\n").unwrap_err();
        assert_eq!(e, "l.yaml: duplicate key `a` at line 4");
        assert!(p("routes:\n  1.5: x").unwrap_err().contains("a string"));
        // Order kept, values typed as YAML 1.2 types them.
        let t = p("routes:\n  z: {t: 1.0, n: 3, s: \"1536x1536\", b: false, l: [a, 1], o: {k: v}, nul: ~}\n  a: x").unwrap();
        assert_eq!(t.routes.0.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["z", "a"]);
        assert_eq!(t.routes.0[0].1 .0, json!({"t": 1.0, "n": 3, "s": "1536x1536", "b": false, "l": ["a", 1], "o": {"k": "v"}, "nul": null}));
    }
}
