//! Pure-Rust ASCII FBX 7.x geometry importer with binary FBX diagnostics.

use std::fs;
use std::path::Path;

use crate::error::AssetError;
use crate::mesh::{MeshData, Vertex3D};

const BINARY_FBX_MAGIC: &[u8] = b"Kaydara FBX Binary";

/// Loads mesh geometry from an ASCII FBX 7.x file on disk.
pub fn load_fbx(path: &Path) -> Result<MeshData, AssetError> {
    let bytes = fs::read(path).map_err(|e| AssetError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    load_fbx_from_bytes(&bytes, path)
}

/// Parses mesh geometry from ASCII FBX 7.x bytes, returning a clear diagnostic for binary FBX.
pub fn load_fbx_from_bytes(bytes: &[u8], label: &Path) -> Result<MeshData, AssetError> {
    if bytes.starts_with(BINARY_FBX_MAGIC) {
        return Err(AssetError::InvalidData(format!(
            "binary FBX is not supported for '{}'; please export as ASCII FBX 7.x or glTF 2.0/GLB",
            label.display()
        )));
    }

    let text = std::str::from_utf8(bytes).map_err(|e| {
        AssetError::InvalidData(format!(
            "FBX '{}' is not valid UTF-8 ASCII text ({e}); export as ASCII FBX 7.x or glTF 2.0/GLB",
            label.display()
        ))
    })?;

    let mut merged: Option<MeshData> = None;
    let mut search_from = 0usize;

    while let Some(rel) = text[search_from..].find("Geometry:") {
        let block_start = search_from + rel;
        let Some(open_rel) = text[block_start..].find('{') else {
            break;
        };
        let brace_pos = block_start + open_rel;
        let Some(close_pos) = find_matching_brace(text, brace_pos) else {
            return Err(AssetError::InvalidData(format!(
                "unterminated Geometry block in FBX '{}'",
                label.display()
            )));
        };
        let block = &text[brace_pos + 1..close_pos];
        search_from = close_pos + 1;

        if let Some(geom) = parse_geometry_block(block, label)? {
            match &mut merged {
                Some(acc) => acc.merge(&geom),
                None => merged = Some(geom),
            }
        }
    }

    let mut out = merged.ok_or_else(|| {
        AssetError::InvalidData(format!(
            "FBX '{}' contains no parseable Geometry vertex blocks",
            label.display()
        ))
    })?;

    if out.vertices.is_empty() || out.indices.is_empty() {
        return Err(AssetError::InvalidData(format!(
            "FBX '{}' produced an empty triangle mesh",
            label.display()
        )));
    }

    out.compute_normals_if_missing();
    out.compute_tangents();
    out.compute_aabb();
    Ok(out)
}

fn find_matching_brace(text: &str, open_pos: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    for (rel, ch) in text[open_pos..].char_indices() {
        if ch == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return Some(open_pos + rel);
            }
        }
    }
    None
}

fn extract_named_block<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let pos = text.find(key)?;
    let rest = &text[pos + key.len()..];
    let open_rel = rest.find('{')?;
    let brace_pos = pos + key.len() + open_rel;
    let close_pos = find_matching_brace(text, brace_pos)?;
    Some(&text[brace_pos + 1..close_pos])
}

fn extract_array_body<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let block = extract_named_block(text, key)?;
    let a_pos = block.find("a:")?;
    Some(&block[a_pos + 2..])
}

fn parse_f32_array(text: &str, key: &str) -> Vec<f32> {
    let Some(body) = extract_array_body(text, key) else {
        return Vec::new();
    };
    body.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f32>().ok())
        .collect()
}

fn parse_i32_array(text: &str, key: &str) -> Vec<i32> {
    let Some(body) = extract_array_body(text, key) else {
        return Vec::new();
    };
    body.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<i32>().ok())
        .collect()
}

fn parse_mapping_type(block: &str) -> Option<&str> {
    let pos = block.find("MappingInformationType:")?;
    let rest = &block[pos + "MappingInformationType:".len()..];
    let q0 = rest.find('"')?;
    let after_q0 = &rest[q0 + 1..];
    let q1 = after_q0.find('"')?;
    Some(&after_q0[..q1])
}

fn parse_geometry_block(block: &str, label: &Path) -> Result<Option<MeshData>, AssetError> {
    let raw_positions = parse_f32_array(block, "Vertices:");
    let poly_indices = parse_i32_array(block, "PolygonVertexIndex:");
    if raw_positions.is_empty() || poly_indices.is_empty() {
        return Ok(None);
    }
    if !raw_positions.len().is_multiple_of(3) {
        return Err(AssetError::InvalidData(format!(
            "FBX '{}' Vertices array length ({}) is not a multiple of 3",
            label.display(),
            raw_positions.len()
        )));
    }
    let pos_count = raw_positions.len() / 3;

    let normal_block = extract_named_block(block, "LayerElementNormal:");
    let raw_normals = normal_block
        .map(|b| parse_f32_array(b, "Normals:"))
        .unwrap_or_default();
    let normal_mapping = normal_block.and_then(parse_mapping_type);

    let uv_block = extract_named_block(block, "LayerElementUV:");
    let raw_uvs = uv_block
        .map(|b| parse_f32_array(b, "UV:"))
        .unwrap_or_default();
    let raw_uv_indices = uv_block
        .map(|b| parse_i32_array(b, "UVIndex:"))
        .unwrap_or_default();
    let uv_mapping = uv_block.and_then(parse_mapping_type);

    let mut vertices = Vec::with_capacity(poly_indices.len());
    let mut indices = Vec::with_capacity(poly_indices.len());
    let mut polygon: Vec<(usize, usize)> = Vec::with_capacity(4);

    for (pv_idx, &raw_idx) in poly_indices.iter().enumerate() {
        let (is_end, v_idx_i32) = if raw_idx < 0 {
            (true, !raw_idx)
        } else {
            (false, raw_idx)
        };
        let v_idx = v_idx_i32 as usize;
        if v_idx >= pos_count {
            return Err(AssetError::InvalidData(format!(
                "FBX '{}' PolygonVertexIndex {} out of range ({} vertices)",
                label.display(),
                v_idx,
                pos_count
            )));
        }

        let position = [
            raw_positions[v_idx * 3],
            raw_positions[v_idx * 3 + 1],
            raw_positions[v_idx * 3 + 2],
        ];

        let normal = match normal_mapping {
            Some("ByPolygonVertex") if (pv_idx + 1) * 3 <= raw_normals.len() => [
                raw_normals[pv_idx * 3],
                raw_normals[pv_idx * 3 + 1],
                raw_normals[pv_idx * 3 + 2],
            ],
            Some("ByVertice") | Some("ByControlPoint") if (v_idx + 1) * 3 <= raw_normals.len() => [
                raw_normals[v_idx * 3],
                raw_normals[v_idx * 3 + 1],
                raw_normals[v_idx * 3 + 2],
            ],
            _ => [0.0, 0.0, 0.0],
        };

        let uv_lookup = if !raw_uv_indices.is_empty() {
            raw_uv_indices.get(pv_idx).copied().and_then(|i| (i >= 0).then_some(i as usize))
        } else if matches!(uv_mapping, Some("ByVertice") | Some("ByControlPoint")) {
            Some(v_idx)
        } else {
            Some(pv_idx)
        };

        let uv = uv_lookup
            .filter(|&i| (i + 1) * 2 <= raw_uvs.len())
            .map(|i| [raw_uvs[i * 2], raw_uvs[i * 2 + 1]])
            .unwrap_or([0.0, 0.0]);

        polygon.push((v_idx, vertices.len()));
        vertices.push(Vertex3D {
            position,
            normal,
            uv,
            ..Default::default()
        });

        if is_end {
            if polygon.len() >= 3 {
                let (_, v0) = polygon[0];
                for i in 1..(polygon.len() - 1) {
                    let (_, v1) = polygon[i];
                    let (_, v2) = polygon[i + 1];
                    indices.push(v0 as u32);
                    indices.push(v1 as u32);
                    indices.push(v2 as u32);
                }
            }
            polygon.clear();
        }
    }

    if indices.is_empty() {
        return Ok(None);
    }

    Ok(Some(MeshData::new(vertices, indices)))
}
