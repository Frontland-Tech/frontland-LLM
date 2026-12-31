/// One metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Array),
}

/// A metadata array. The element widths are widened on load; vocabularies are the only large ones.
#[derive(Clone, Debug, PartialEq)]
pub enum Array {
    Uint(Vec<u64>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
}

impl Array {
    pub fn len(&self) -> usize {
        match self {
            Array::Uint(v) => v.len(),
            Array::Int(v) => v.len(),
            Array::Float(v) => v.len(),
            Array::Bool(v) => v.len(),
            Array::Str(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_strs(&self) -> Option<&[String]> {
        match self {
            Array::Str(v) => Some(v),
            _ => None,
        }
    }

    /// The elements as unsigned integers; `None` if any is negative or the array is not integral.
    /// Booleans count as 0 and 1, because writers disagree on how to store layer flags.
    pub fn to_u64s(&self) -> Option<Vec<u64>> {
        match self {
            Array::Uint(v) => Some(v.clone()),
            Array::Int(v) => v.iter().map(|&x| u64::try_from(x).ok()).collect(),
            Array::Bool(v) => Some(v.iter().map(|&b| b as u64).collect()),
            _ => None,
        }
    }
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::Uint(v) => Some(v),
            Value::Int(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::Float(v) => Some(v),
            Value::Uint(v) => Some(v as f64),
            Value::Int(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// A one-line form for listings: long strings and arrays are cut.
impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn quoted(s: &str) -> String {
            let head: String = s.chars().take(60).collect();
            let more = if head.len() < s.len() { "…" } else { "" };
            format!("{head:?}{more}")
        }
        fn list<T>(f: &mut std::fmt::Formatter<'_>, v: &[T], show: impl Fn(&T) -> String) -> std::fmt::Result {
            let head: Vec<String> = v.iter().take(8).map(show).collect();
            let more = if v.len() > 8 { ", …" } else { "" };
            write!(f, "[{}{more}] ({})", head.join(", "), v.len())
        }
        match self {
            Value::Uint(v) => write!(f, "{v}"),
            Value::Int(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Str(v) => f.write_str(&quoted(v)),
            Value::Array(Array::Uint(v)) => list(f, v, u64::to_string),
            Value::Array(Array::Int(v)) => list(f, v, i64::to_string),
            Value::Array(Array::Float(v)) => list(f, v, f64::to_string),
            Value::Array(Array::Bool(v)) => list(f, v, bool::to_string),
            Value::Array(Array::Str(v)) => list(f, v, |s| quoted(s)),
        }
    }
}
