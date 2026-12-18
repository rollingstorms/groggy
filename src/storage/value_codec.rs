//! Versioned logical property encoding, independent of the in-memory layout.
use crate::{AttrValue, GraphError};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Shared portable tags for inline exports and retained storage. Inline exports
/// explicitly reject group references, whose sources only retained formats carry.
/// Float bit patterns retain NaNs, infinities and signed zero exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(crate) enum StoredValue {
    Null,
    Int(i64),
    Float(u32),
    Float64(u64),
    Float64Vec(Vec<u64>),
    UtcInstant(crate::types::UtcInstant),
    Date(crate::types::CalendarDate),
    Duration(crate::types::FixedDuration),
    Bool(bool),
    Text(String),
    FloatVec(Vec<u32>),
    IntVec(Vec<i64>),
    BoolVec(Vec<bool>),
    TextVec(Vec<String>),
    Bytes(Vec<u8>),
    NodeArray(Vec<usize>),
    EdgeArray(Vec<usize>),
    Json(String),
    SubgraphRef(usize),
}

fn invalid(message: impl std::fmt::Display) -> GraphError {
    GraphError::InvalidInput(format!("Invalid stored property: {message}"))
}

// Validate syntax without converting JSON numbers into bounded Rust numbers.
// Json retains its original serialized representation, including large integers.
fn validate_json(text: &str) -> Result<(), GraphError> {
    let mut parser = serde_json::Deserializer::from_str(text);
    serde::de::IgnoredAny::deserialize(&mut parser).map_err(invalid)?;
    parser.end().map_err(invalid)
}

/// Intrinsic syntax required for lossless portable retention. Other logical types
/// need no parse/allocation here; JSON keeps its original text and number spelling.
pub(crate) fn validate_property(value: &AttrValue) -> Result<(), GraphError> {
    match value {
        AttrValue::Json(text) => validate_json(text)?,
        AttrValue::CompactText(crate::types::CompactString::Inline { data, len }) => {
            let bytes = data
                .get(..usize::from(*len))
                .ok_or_else(|| invalid("Compact text length exceeds inline capacity"))?;
            std::str::from_utf8(bytes).map_err(invalid)?;
        }
        // Explicit native compressed values can carry corrupt bytes/metadata.
        // Reject them in shared preflight, before manual writers allocate or
        // mutate columns. Ordinary uncompressed inputs keep their fast path.
        AttrValue::CompressedText(data) => {
            data.decompress_text().map_err(invalid)?;
        }
        AttrValue::CompressedFloatVec(data) => {
            data.decompress_float_vec().map_err(invalid)?;
        }
        _ => {}
    }
    Ok(())
}

/// Capture an owned portable payload without building an intermediate value tree.
/// Storage optimizations are normalized through the same rules as inline exports.
pub(crate) fn capture_retained(value: &AttrValue) -> Result<StoredValue, GraphError> {
    use AttrValue::*;
    Ok(match value {
        Null => StoredValue::Null,
        Int(v) => StoredValue::Int(*v),
        SmallInt(v) => StoredValue::Int(i64::from(*v)),
        Float(v) => StoredValue::Float(v.to_bits()),
        Float64(v) => StoredValue::Float64(v.to_bits()),
        Float64Vec(v) => StoredValue::Float64Vec(v.iter().map(|f| f.to_bits()).collect()),
        UtcInstant(v) => StoredValue::UtcInstant(*v),
        Date(v) => StoredValue::Date(*v),
        Duration(v) => StoredValue::Duration(*v),
        Bool(v) => StoredValue::Bool(*v),
        Text(v) => StoredValue::Text(v.clone()),
        CompactText(v) => StoredValue::Text(v.as_str().to_owned()),
        CompressedText(v) => StoredValue::Text(v.decompress_text().map_err(invalid)?),
        FloatVec(v) => StoredValue::FloatVec(v.iter().map(|f| f.to_bits()).collect()),
        CompressedFloatVec(v) => StoredValue::FloatVec(
            v.decompress_float_vec()
                .map_err(invalid)?
                .iter()
                .map(|f| f.to_bits())
                .collect(),
        ),
        IntVec(v) => StoredValue::IntVec(v.clone()),
        BoolVec(v) => StoredValue::BoolVec(v.clone()),
        TextVec(v) => StoredValue::TextVec(v.clone()),
        Bytes(v) => StoredValue::Bytes(v.clone()),
        NodeArray(v) => StoredValue::NodeArray(v.clone()),
        EdgeArray(v) => StoredValue::EdgeArray(v.clone()),
        Json(v) => {
            validate_json(v)?;
            StoredValue::Json(v.clone())
        }
        SubgraphRef(id) => StoredValue::SubgraphRef(*id),
    })
}

/// Restore a typed retained payload. Callers still validate entity/group referents
/// against the fully restored pool; syntax alone never grants source validity.
pub(crate) fn restore_retained(value: StoredValue) -> Result<AttrValue, GraphError> {
    Ok(match value {
        StoredValue::Null => AttrValue::Null,
        StoredValue::Int(v) => AttrValue::Int(v),
        StoredValue::Float(v) => AttrValue::Float(f32::from_bits(v)),
        StoredValue::Float64(v) => AttrValue::Float64(f64::from_bits(v)),
        StoredValue::Float64Vec(v) => {
            AttrValue::Float64Vec(v.into_iter().map(f64::from_bits).collect())
        }
        StoredValue::UtcInstant(v) => AttrValue::UtcInstant(v),
        StoredValue::Date(v) => AttrValue::Date(v),
        StoredValue::Duration(v) => AttrValue::Duration(v),
        StoredValue::Bool(v) => AttrValue::Bool(v),
        StoredValue::Text(v) => AttrValue::Text(v),
        StoredValue::FloatVec(v) => {
            AttrValue::FloatVec(v.into_iter().map(f32::from_bits).collect())
        }
        StoredValue::IntVec(v) => AttrValue::IntVec(v),
        StoredValue::BoolVec(v) => AttrValue::BoolVec(v),
        StoredValue::TextVec(v) => AttrValue::TextVec(v),
        StoredValue::Bytes(v) => AttrValue::Bytes(v),
        StoredValue::NodeArray(v) => AttrValue::NodeArray(v),
        StoredValue::EdgeArray(v) => AttrValue::EdgeArray(v),
        StoredValue::Json(v) => {
            validate_json(&v)?;
            AttrValue::Json(v)
        }
        StoredValue::SubgraphRef(id) => AttrValue::SubgraphRef(id),
    })
}

/// Encode an inline property. Group references require a retained source format.
pub(crate) fn encode(value: &AttrValue) -> Result<Value, GraphError> {
    if matches!(value, AttrValue::SubgraphRef(_)) {
        return Err(invalid(
            "SubgraphRef requires its pool contents; active graph export cannot preserve it",
        ));
    }
    serde_json::to_value(capture_retained(value)?).map_err(invalid)
}

/// Decode an inline property without granting retained-group reference support.
pub(crate) fn decode(value: Value) -> Result<AttrValue, GraphError> {
    let stored: StoredValue = serde_json::from_value(value).map_err(invalid)?;
    if matches!(stored, StoredValue::SubgraphRef(_)) {
        return Err(invalid(
            "SubgraphRef requires its pool contents; active graph export cannot preserve it",
        ));
    }
    restore_retained(stored)
}

/// Unversioned legacy exports used untagged JSON scalars. Accept containers too,
/// without guessing whether an array represents bytes, vectors or entity IDs.
pub(crate) fn decode_legacy(value: Value) -> Result<AttrValue, GraphError> {
    Ok(match value {
        Value::Null => AttrValue::Null,
        Value::Bool(v) => AttrValue::Bool(v),
        Value::String(v) => AttrValue::Text(v),
        Value::Number(v) => match v.as_i64() {
            Some(v) => AttrValue::Int(v),
            None if v.is_f64() => {
                AttrValue::Float(v.as_f64().ok_or_else(|| invalid("invalid number"))? as f32)
            }
            None => return Err(invalid("integer exceeds i64")),
        },
        v => AttrValue::Json(serde_json::to_string(&v).map_err(invalid)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn from_wire(value: &Value) -> Result<AttrValue, GraphError> {
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(value, &mut bytes).unwrap();
        let stored = ciborium::de::from_reader(bytes.as_slice()).map_err(invalid)?;
        restore_retained(stored)
    }

    #[test]
    fn typed_retained_values_keep_float_bits_and_the_inline_reference_boundary() {
        for bits in [0, 1 << 63, 0x7ff0_0000_0000_0000, 0xfff8_0000_0000_007b] {
            let value = from_wire(&json!({"type":"float64", "value":bits})).unwrap();
            let AttrValue::Float64(value) = value else {
                panic!("lost float width");
            };
            assert_eq!(value.to_bits(), bits);
        }
        let reference = json!({"type":"subgraph_ref", "value":123});
        assert_eq!(from_wire(&reference).unwrap(), AttrValue::SubgraphRef(123));
        assert!(decode(reference).is_err());
        assert!(encode(&AttrValue::SubgraphRef(123)).is_err());
    }

    #[test]
    fn typed_retained_values_reject_malformed_payloads_and_invalid_json() {
        for value in [
            json!({"type":"unknown", "value":1}),
            json!({"type":"int"}),
            json!({"type":"int", "value":1, "extra":false}),
            json!({"type":"float", "value":u64::from(u32::MAX)+1}),
            json!({"type":"float64", "value":-1}),
            json!({"type":"float64_vec", "value":["wrong"]}),
            json!({"type":"date", "value":{"version":1,"year":2024,"month":2,"day":30}}),
            json!({"type":"duration", "value":{"version":1,"days":0,"seconds":86400,"microseconds":0}}),
            json!({"type":"json", "value":"{\"broken\":"}),
            json!({"type":"subgraph_ref", "value":-1}),
            json!({"type":"subgraph_ref", "value":1, "extra":false}),
        ] {
            assert!(from_wire(&value).is_err(), "accepted {value}");
        }
    }
}
