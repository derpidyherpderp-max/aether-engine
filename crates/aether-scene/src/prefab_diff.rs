//! Prefab diffing, override revert/apply workflows, and prefab variant creation.

use crate::components::{
    Active, CameraComponent, Light2D, LightComponent, MeshRenderer, Name, Sprite2D, Tag, Transform,
};
use crate::scene::Scene;
use crate::serialization::{apply_override_to_record, PrefabData, SerializedEntity};
use aether_core::{FieldValue, Reflect};
use hecs::Entity;
use std::collections::HashMap;

const FLOAT_EPSILON: f32 = 1e-4;

/// Difference between a single reflected field on a live entity and its base prefab root.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldDiff {
    pub key: String,
    pub component: String,
    pub field: String,
    pub base_value: FieldValue,
    pub current_value: FieldValue,
}

fn root_record(base: &PrefabData) -> Option<&SerializedEntity> {
    let idx = base
        .entities
        .iter()
        .position(|e| e.parent.is_none())
        .unwrap_or(0);
    base.entities.get(idx)
}

fn root_record_mut(base: &mut PrefabData) -> Option<&mut SerializedEntity> {
    let idx = base
        .entities
        .iter()
        .position(|e| e.parent.is_none())
        .unwrap_or(0);
    base.entities.get_mut(idx)
}

fn approx_eq_deg(a: f32, b: f32) -> bool {
    let delta = ((a - b) + 180.0).rem_euclid(360.0) - 180.0;
    delta.abs() <= FLOAT_EPSILON
}

fn field_values_approx_eq(key: &str, a: &FieldValue, b: &FieldValue) -> bool {
    match (a, b) {
        (FieldValue::Bool(x), FieldValue::Bool(y)) => x == y,
        (FieldValue::Int(x), FieldValue::Int(y)) => x == y,
        (FieldValue::Float(x), FieldValue::Float(y)) => (x - y).abs() <= FLOAT_EPSILON,
        (FieldValue::Vec2(x), FieldValue::Vec2(y)) => {
            (x.x - y.x).abs() <= FLOAT_EPSILON && (x.y - y.y).abs() <= FLOAT_EPSILON
        }
        (FieldValue::Vec3(x), FieldValue::Vec3(y)) => {
            if key == "transform.rotation_euler" {
                approx_eq_deg(x.x, y.x) && approx_eq_deg(x.y, y.y) && approx_eq_deg(x.z, y.z)
            } else {
                (x.x - y.x).abs() <= FLOAT_EPSILON
                    && (x.y - y.y).abs() <= FLOAT_EPSILON
                    && (x.z - y.z).abs() <= FLOAT_EPSILON
            }
        }
        (FieldValue::Color(x), FieldValue::Color(y)) => (0..4).all(|i| (x[i] - y[i]).abs() <= FLOAT_EPSILON),
        (FieldValue::String(x), FieldValue::String(y)) => x == y,
        _ => false,
    }
}

fn diff_reflected<T: Reflect>(
    prefix: &str,
    component_name: &str,
    base_comp: &T,
    live_comp: &T,
    out: &mut Vec<FieldDiff>,
) {
    for meta in live_comp.fields() {
        let (Some(base_value), Some(current_value)) =
            (base_comp.get_field(meta.name), live_comp.get_field(meta.name))
        else {
            continue;
        };
        let key = format!("{prefix}.{}", meta.name);
        if !field_values_approx_eq(&key, &base_value, &current_value) {
            out.push(FieldDiff {
                key,
                component: component_name.to_string(),
                field: meta.name.to_string(),
                base_value,
                current_value,
            });
        }
    }
}

/// Computes field-level differences between a live `entity` and `base`'s root entity.
///
/// Compares `Name`, `Tag`, `Active`, `Transform`, `MaterialData`, `LightComponent`,
/// `CameraComponent`, `Sprite2D`, and `Light2D` using a `1e-4` float tolerance.
pub fn compute_prefab_diff(scene: &Scene, entity: Entity, base: &PrefabData) -> Vec<FieldDiff> {
    if !scene.is_alive(entity) {
        return Vec::new();
    }
    let Some(base_root) = root_record(base) else {
        return Vec::new();
    };

    let mut diffs = Vec::new();

    if let Ok(live_name) = scene.world.get::<&Name>(entity) {
        if live_name.0 != base_root.name {
            diffs.push(FieldDiff {
                key: "name".to_string(),
                component: "Name".to_string(),
                field: "name".to_string(),
                base_value: FieldValue::String(base_root.name.clone()),
                current_value: FieldValue::String(live_name.0.clone()),
            });
        }
    }

    let base_tag = base_root
        .tag
        .as_ref()
        .map(|t| t.0.clone())
        .unwrap_or_default();
    let live_tag = scene
        .world
        .get::<&Tag>(entity)
        .ok()
        .map(|t| t.0.clone())
        .unwrap_or_default();
    if live_tag != base_tag {
        diffs.push(FieldDiff {
            key: "tag".to_string(),
            component: "Tag".to_string(),
            field: "tag".to_string(),
            base_value: FieldValue::String(base_tag),
            current_value: FieldValue::String(live_tag),
        });
    }

    let base_active = base_root.active.map(|a| a.0).unwrap_or(true);
    let live_active = scene
        .world
        .get::<&Active>(entity)
        .ok()
        .map(|a| a.0)
        .unwrap_or(true);
    if live_active != base_active {
        diffs.push(FieldDiff {
            key: "active".to_string(),
            component: "Active".to_string(),
            field: "active".to_string(),
            base_value: FieldValue::Bool(base_active),
            current_value: FieldValue::Bool(live_active),
        });
    }

    if let (Some(base_t), Ok(live_t)) = (
        base_root.transform.as_ref(),
        scene.world.get::<&Transform>(entity),
    ) {
        diff_reflected("transform", "Transform", base_t, &*live_t, &mut diffs);
    }

    if let (Some(base_mr), Ok(live_mr)) = (
        base_root.mesh_renderer.as_ref(),
        scene.world.get::<&MeshRenderer>(entity),
    ) {
        diff_reflected(
            "material",
            "MaterialData",
            &base_mr.material,
            &live_mr.material,
            &mut diffs,
        );
    }

    if let (Some(base_l), Ok(live_l)) = (
        base_root.light.as_ref(),
        scene.world.get::<&LightComponent>(entity),
    ) {
        diff_reflected("light", "LightComponent", base_l, &*live_l, &mut diffs);
    }

    if let (Some(base_c), Ok(live_c)) = (
        base_root.camera.as_ref(),
        scene.world.get::<&CameraComponent>(entity),
    ) {
        diff_reflected("camera", "CameraComponent", base_c, &*live_c, &mut diffs);
    }

    if let (Some(base_s), Ok(live_s)) = (
        base_root.sprite_2d.as_ref(),
        scene.world.get::<&Sprite2D>(entity),
    ) {
        diff_reflected("sprite", "Sprite2D", base_s, &*live_s, &mut diffs);
    }

    if let (Some(base_l2), Ok(live_l2)) = (
        base_root.light_2d.as_ref(),
        scene.world.get::<&Light2D>(entity),
    ) {
        diff_reflected("light2d", "Light2D", base_l2, &*live_l2, &mut diffs);
    }

    diffs
}

fn canonical_key(key: &str) -> String {
    if let Some((prefix, field)) = key.split_once('.') {
        let lower = prefix.to_ascii_lowercase();
        let norm_prefix = match lower.as_str() {
            "transform" => "transform",
            "material" | "materialdata" | "meshrenderer" => "material",
            "light" | "lightcomponent" => "light",
            "camera" | "cameracomponent" => "camera",
            "sprite" | "sprite2d" => "sprite",
            "light2d" | "light_2d" => "light2d",
            other => other,
        };
        format!("{norm_prefix}.{field}")
    } else {
        key.to_string()
    }
}

fn apply_value_to_live_entity(scene: &mut Scene, entity: Entity, key: &str, value: FieldValue) -> bool {
    if let Some((prefix, field)) = key.split_once('.') {
        return match prefix {
            "transform" => {
                let changed = scene
                    .world
                    .get::<&mut Transform>(entity)
                    .ok()
                    .is_some_and(|mut c| c.set_field(field, value));
                if changed {
                    scene.propagate_transforms();
                }
                changed
            }
            "material" => scene
                .world
                .get::<&mut MeshRenderer>(entity)
                .ok()
                .is_some_and(|mut c| c.material.set_field(field, value)),
            "light" => scene
                .world
                .get::<&mut LightComponent>(entity)
                .ok()
                .is_some_and(|mut c| c.set_field(field, value)),
            "camera" => scene
                .world
                .get::<&mut CameraComponent>(entity)
                .ok()
                .is_some_and(|mut c| c.set_field(field, value)),
            "sprite" => scene
                .world
                .get::<&mut Sprite2D>(entity)
                .ok()
                .is_some_and(|mut c| c.set_field(field, value)),
            "light2d" => scene
                .world
                .get::<&mut Light2D>(entity)
                .ok()
                .is_some_and(|mut c| c.set_field(field, value)),
            _ => false,
        };
    }

    match key {
        "name" => match value {
            FieldValue::String(s) => {
                let _ = scene.world.insert_one(entity, Name(s));
                true
            }
            _ => false,
        },
        "tag" => match value {
            FieldValue::String(s) => {
                if s.is_empty() {
                    let _ = scene.world.remove_one::<Tag>(entity);
                } else {
                    let _ = scene.world.insert_one(entity, Tag(s));
                }
                true
            }
            _ => false,
        },
        "active" => match value {
            FieldValue::Bool(b) => {
                let _ = scene.world.insert_one(entity, Active(b));
                true
            }
            _ => false,
        },
        _ => false,
    }
}

/// Reverts a single overridden field on `entity` back to its value in `base`.
///
/// Returns `true` if a matching diff was found and reverted.
pub fn revert_prefab_field(
    scene: &mut Scene,
    entity: Entity,
    base: &PrefabData,
    key: &str,
) -> bool {
    let target = canonical_key(key);
    let diff = compute_prefab_diff(scene, entity, base)
        .into_iter()
        .find(|d| d.key == target);
    let Some(diff) = diff else {
        return false;
    };

    let reverted = apply_value_to_live_entity(scene, entity, &diff.key, diff.base_value);
    if reverted {
        if let Ok(mut inst) = scene
            .world
            .get::<&mut crate::components::PrefabInstance>(entity)
        {
            inst.overrides.remove(key);
            inst.overrides.remove(&diff.key);
        }
    }
    reverted
}

/// Reverts every overridden field on `entity` back to `base`, returning the number reverted.
pub fn revert_all_prefab_overrides(
    scene: &mut Scene,
    entity: Entity,
    base: &PrefabData,
) -> usize {
    let diffs = compute_prefab_diff(scene, entity, base);
    let mut count = 0;
    let mut touched_transform = false;
    for diff in diffs {
        if diff.key.starts_with("transform.") {
            touched_transform = true;
        }
        if apply_value_to_live_entity(scene, entity, &diff.key, diff.base_value) {
            count += 1;
        }
    }
    if touched_transform {
        scene.propagate_transforms();
    }
    if count > 0 {
        if let Ok(mut inst) = scene
            .world
            .get::<&mut crate::components::PrefabInstance>(entity)
        {
            inst.overrides.clear();
        }
    }
    count
}

fn write_value_to_prefab_root(root: &mut SerializedEntity, key: &str, value: FieldValue) -> bool {
    let norm = canonical_key(key);
    if let Some((prefix, field)) = norm.split_once('.') {
        return match prefix {
            "transform" => root
                .transform
                .as_mut()
                .is_some_and(|c| c.set_field(field, value)),
            "material" => root
                .mesh_renderer
                .as_mut()
                .is_some_and(|c| c.material.set_field(field, value)),
            "light" => root
                .light
                .as_mut()
                .is_some_and(|c| c.set_field(field, value)),
            "camera" => root
                .camera
                .as_mut()
                .is_some_and(|c| c.set_field(field, value)),
            "sprite" => root
                .sprite_2d
                .as_mut()
                .is_some_and(|c| c.set_field(field, value)),
            "light2d" => root
                .light_2d
                .as_mut()
                .is_some_and(|c| c.set_field(field, value)),
            _ => false,
        };
    }

    match norm.as_str() {
        "name" => match value {
            FieldValue::String(s) => {
                root.name = s;
                true
            }
            _ => false,
        },
        "tag" => match value {
            FieldValue::String(s) => {
                root.tag = if s.is_empty() { None } else { Some(Tag(s)) };
                true
            }
            _ => false,
        },
        "active" => match value {
            FieldValue::Bool(b) => {
                root.active = Some(Active(b));
                true
            }
            _ => false,
        },
        _ => false,
    }
}

/// Applies a single overridden field from `entity` into `base`'s root serialized entity.
///
/// Returns `true` if the field differed from `base` and was applied.
pub fn apply_override_to_prefab(
    scene: &Scene,
    entity: Entity,
    base: &mut PrefabData,
    key: &str,
) -> bool {
    let target = canonical_key(key);
    let diff = compute_prefab_diff(scene, entity, base)
        .into_iter()
        .find(|d| d.key == target);
    let Some(diff) = diff else {
        return false;
    };

    let is_variant = base.base_prefab.is_some();
    let applied = root_record_mut(base)
        .is_some_and(|root| write_value_to_prefab_root(root, &diff.key, diff.current_value.clone()));
    if applied && is_variant {
        base.variant_overrides
            .insert(diff.key, diff.current_value);
    }
    applied
}

/// Applies every overridden field from `entity` into `base`'s root serialized entity.
///
/// Returns the number of fields applied.
pub fn apply_all_overrides_to_prefab(
    scene: &Scene,
    entity: Entity,
    base: &mut PrefabData,
) -> usize {
    let diffs = compute_prefab_diff(scene, entity, base);
    let is_variant = base.base_prefab.is_some();
    let Some(root) = root_record_mut(base) else {
        return 0;
    };

    let mut applied_entries = Vec::new();
    for diff in diffs {
        if write_value_to_prefab_root(root, &diff.key, diff.current_value.clone()) {
            applied_entries.push((diff.key, diff.current_value));
        }
    }
    let count = applied_entries.len();
    if is_variant {
        for (k, v) in applied_entries {
            base.variant_overrides.insert(k, v);
        }
    }
    count
}

/// Creates a prefab variant derived from `base` with `overrides` pre-applied to the root entity.
///
/// The resulting [`PrefabData`] stores both `base_prefab` and `variant_overrides` while also
/// containing the resolved root component values so it can be instantiated directly without
/// reloading the base asset.
pub fn create_prefab_variant(
    name: impl Into<String>,
    base_path: impl Into<String>,
    base: &PrefabData,
    overrides: HashMap<String, FieldValue>,
) -> PrefabData {
    let mut entities = base.entities.clone();
    if !entities.is_empty() {
        let root_idx = entities
            .iter()
            .position(|e| e.parent.is_none())
            .unwrap_or(0);
        for (key, value) in &overrides {
            apply_override_to_record(&mut entities[root_idx], key, value.clone());
        }
    }

    PrefabData {
        name: name.into(),
        source_path: None,
        base_prefab: Some(base_path.into()),
        variant_overrides: overrides,
        entities,
    }
}
