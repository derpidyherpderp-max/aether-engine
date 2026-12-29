//! Aether Engine AI crate: Recast-style NavMesh, crowd steering, Behavior Trees, and FSMs.

pub mod behavior_tree;
pub mod crowd;
pub mod error;
pub mod fsm;
pub mod navmesh;

pub use behavior_tree::{
    tick_behavior_tree, BbValue, BehaviorTreeAsset, Blackboard, BlackboardCmp, BtCommand,
    BtInstance, BtNode, BtNodeId, BtNodeKind, BtStatus,
};
pub use crowd::{CrowdAgent, CrowdAgentId, CrowdAgentState, CrowdManager};
pub use error::AiError;
pub use fsm::{tick_fsm, FsmAsset, FsmInstance, FsmState, FsmStateId, FsmTransition};
pub use navmesh::{bake_navmesh, NavBuildConfig, NavMesh, NavPoly};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use glam::Vec3;

    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("aether_ai_test_{}_{}", std::process::id(), name));
        p
    }

    fn push_quad_y_up(tris: &mut Vec<(Vec3, Vec3, Vec3)>, x0: f32, x1: f32, z0: f32, z1: f32, y: f32) {
        let v0 = Vec3::new(x0, y, z1);
        let v1 = Vec3::new(x1, y, z1);
        let v2 = Vec3::new(x1, y, z0);
        let v3 = Vec3::new(x0, y, z0);
        tris.push((v0, v1, v2));
        tris.push((v0, v2, v3));
    }

    fn push_box(tris: &mut Vec<(Vec3, Vec3, Vec3)>, min: Vec3, max: Vec3) {
        // +Y top
        tris.push((
            Vec3::new(min.x, max.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(max.x, max.y, min.z),
        ));
        tris.push((
            Vec3::new(min.x, max.y, max.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
        ));
        // -Y bottom
        tris.push((
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, min.y, max.z),
        ));
        tris.push((
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(min.x, min.y, max.z),
        ));
        // +Z front
        tris.push((
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
        ));
        tris.push((
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ));
        // -Z back
        tris.push((
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(min.x, max.y, min.z),
        ));
        tris.push((
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(max.x, max.y, min.z),
        ));
        // +X right
        tris.push((
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
        ));
        tris.push((
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(max.x, max.y, max.z),
        ));
        // -X left
        tris.push((
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ));
        tris.push((
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(min.x, max.y, max.z),
            Vec3::new(min.x, max.y, min.z),
        ));
    }

    #[test]
    fn navmesh_bakes_flat_floor_and_erodes_edges() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -6.0, 6.0, -6.0, 6.0, 0.0);

        let cfg = NavBuildConfig::default();
        let nav = bake_navmesh(&tris, &cfg);
        assert_eq!(nav.polygons.len(), 1, "flat floor should greedy-merge into 1 quad");
        assert!(nav.find_poly(Vec3::new(0.0, 0.0, 0.0)).is_some());
        assert!(
            nav.find_poly(Vec3::new(5.8, 0.0, 0.0)).is_none(),
            "outer ring within agent_radius should be eroded"
        );
        assert!(
            nav.find_poly(Vec3::new(0.0, 4.0, 0.0)).is_none(),
            "point high above floor should not match"
        );
    }

    #[test]
    fn navmesh_rejects_steep_slope_and_low_ceiling_and_accepts_gentle_ramp() {
        // Steep ramp (~63 deg > 42 deg).
        let steep = vec![
            (
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 16.0, -4.0),
            ),
            (
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 16.0, -4.0),
                Vec3::new(-4.0, 16.0, -4.0),
            ),
        ];
        let nav_steep = bake_navmesh(&steep, &NavBuildConfig::default());
        assert!(nav_steep.polygons.is_empty(), "steep slope must not be walkable");

        // Low downward-facing ceiling at Y=1.2 blocks floor underneath (agent_height=1.8).
        let mut low_ceil = Vec::new();
        push_quad_y_up(&mut low_ceil, -6.0, 6.0, -6.0, 6.0, 0.0);
        low_ceil.push((
            Vec3::new(-2.0, 1.2, -2.0),
            Vec3::new(2.0, 1.2, -2.0),
            Vec3::new(2.0, 1.2, 2.0),
        ));
        low_ceil.push((
            Vec3::new(-2.0, 1.2, -2.0),
            Vec3::new(2.0, 1.2, 2.0),
            Vec3::new(-2.0, 1.2, 2.0),
        ));
        let nav_ceil = bake_navmesh(&low_ceil, &NavBuildConfig::default());
        assert!(
            nav_ceil.find_poly(Vec3::new(0.0, 0.0, 0.0)).is_none(),
            "floor under low ceiling must be blocked"
        );
        assert!(nav_ceil.find_poly(Vec3::new(-4.0, 0.0, 0.0)).is_some());

        // Gentle ramp (~22 deg <= 42 deg).
        let ramp = vec![
            (
                Vec3::new(-4.0, 0.0, 5.0),
                Vec3::new(4.0, 0.0, 5.0),
                Vec3::new(4.0, 4.0, -5.0),
            ),
            (
                Vec3::new(-4.0, 0.0, 5.0),
                Vec3::new(4.0, 4.0, -5.0),
                Vec3::new(-4.0, 4.0, -5.0),
            ),
        ];
        let nav_ramp = bake_navmesh(&ramp, &NavBuildConfig::default());
        assert!(!nav_ramp.polygons.is_empty(), "gentle ramp should be walkable");
        let path = nav_ramp.find_path(Vec3::new(0.0, 0.8, 3.0), Vec3::new(0.0, 3.2, -3.0));
        assert!(path.is_some(), "should path cleanly up the gentle ramp");
        let pts = path.unwrap();
        assert!(pts.last().unwrap().y > pts.first().unwrap().y + 1.5);
    }

    #[test]
    fn navmesh_path_avoids_obstacle_wall_and_string_pulls() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -8.0, 8.0, -8.0, 8.0, 0.0);
        // Central wall spanning z=-3..3, x=-1..1, height 3.0.
        push_box(&mut tris, Vec3::new(-1.0, 0.0, -3.0), Vec3::new(1.0, 3.0, 3.0));

        let nav = bake_navmesh(&tris, &NavBuildConfig::default());
        let start = Vec3::new(-5.0, 0.0, 0.0);
        let goal = Vec3::new(5.0, 0.0, 0.0);
        let path = nav.find_path(start, goal).expect("path around wall must exist");

        assert!(path.len() >= 3 && path.len() <= 8, "funnel should keep path tight, got {:?}", path);
        assert!(path.first().unwrap().distance(start) < 0.1);
        assert!(path.last().unwrap().distance(goal) < 0.1);

        // Sample segments along path and verify none cut through the wall footprint.
        for pair in path.windows(2) {
            for step in 0..=10 {
                let t = step as f32 / 10.0;
                let p = pair[0].lerp(pair[1], t);
                let inside_wall = p.x > -0.95 && p.x < 0.95 && p.z > -2.95 && p.z < 2.95;
                assert!(!inside_wall, "path point {p:?} intersected obstacle wall");
            }
        }
    }

    #[test]
    fn navmesh_t_junction_portals_are_symmetric_and_ron_roundtrips() {
        let mut tris = Vec::new();
        // L-shaped floor plus a small alcove to force unequal merged rectangles & T-junctions.
        push_quad_y_up(&mut tris, -8.0, 8.0, -8.0, 0.0, 0.0);
        push_quad_y_up(&mut tris, -8.0, -2.0, 0.0, 8.0, 0.0);
        push_quad_y_up(&mut tris, 2.0, 8.0, 0.0, 8.0, 0.0);

        let nav = bake_navmesh(&tris, &NavBuildConfig::default());
        assert!(nav.polygons.len() >= 2);

        for poly in &nav.polygons {
            assert_eq!(poly.vertices.len(), poly.neighbors.len());
            for &maybe_nb in &poly.neighbors {
                if let Some(nb_id) = maybe_nb {
                    let nb = nav
                        .polygons
                        .iter()
                        .find(|p| p.id == nb_id)
                        .expect("neighbor id must exist");
                    assert!(
                        nb.neighbors.contains(&Some(poly.id)),
                        "portal from {} to {} must be bidirectional",
                        poly.id,
                        nb_id
                    );
                }
            }
        }

        let path = nav
            .find_path(Vec3::new(-5.0, 0.0, 5.0), Vec3::new(5.0, 0.0, 5.0))
            .expect("path across U-shape must exist");
        assert!(path.len() >= 3);

        let file = temp_path("nav.navmesh.ron");
        nav.save_ron(&file).expect("save_ron must succeed");
        let loaded = NavMesh::load_ron(&file).expect("load_ron must succeed");
        let _ = std::fs::remove_file(&file);
        assert_eq!(nav, loaded);
    }

    #[test]
    fn navmesh_debug_mesh_has_cyan_color_and_upward_ccw_winding() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -5.0, 5.0, -5.0, 5.0, 0.0);
        push_box(&mut tris, Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 2.5, 1.0));

        let nav = bake_navmesh(&tris, &NavBuildConfig::default());
        let mesh = nav.build_navmesh_debug_mesh(0.15);
        assert!(!mesh.vertices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);

        for v in &mesh.vertices {
            assert_eq!(v.color, [0.08, 0.88, 1.0, 0.65]);
            assert!(v.position[1] >= 0.14);
        }

        for tri in mesh.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from(mesh.vertices[tri[0] as usize].position);
            let p1 = Vec3::from(mesh.vertices[tri[1] as usize].position);
            let p2 = Vec3::from(mesh.vertices[tri[2] as usize].position);
            let n = (p1 - p0).cross(p2 - p0);
            assert!(n.y > 0.0, "debug triangle must have +Y CCW winding, got normal {n:?}");
        }
    }

    #[test]
    fn navmesh_empty_and_disconnected_islands() {
        let empty = bake_navmesh(&[], &NavBuildConfig::default());
        assert!(empty.polygons.is_empty());
        assert!(empty.find_poly(Vec3::ZERO).is_none());
        assert!(empty.closest_point(Vec3::ZERO).is_none());
        assert!(empty.find_path(Vec3::ZERO, Vec3::X).is_none());

        let mut islands = Vec::new();
        push_quad_y_up(&mut islands, -10.0, -4.0, -3.0, 3.0, 0.0);
        push_quad_y_up(&mut islands, 4.0, 10.0, -3.0, 3.0, 0.0);
        let nav = bake_navmesh(&islands, &NavBuildConfig::default());
        assert!(nav
            .find_path(Vec3::new(-7.0, 0.0, 0.0), Vec3::new(7.0, 0.0, 0.0))
            .is_none());
    }

    #[test]
    fn crowd_single_agent_steers_and_arrives() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -10.0, 10.0, -10.0, 10.0, 0.0);
        push_box(&mut tris, Vec3::new(-1.0, 0.0, -2.5), Vec3::new(1.0, 3.0, 2.5));
        let nav = bake_navmesh(&tris, &NavBuildConfig::default());

        let mut crowd = CrowdManager::new();
        let a = crowd.add_agent(Vec3::new(-5.0, 0.0, 0.0), 0.5, 4.0, 16.0);
        assert!(crowd.set_agent_target(a, Vec3::new(5.0, 0.0, 0.0), &nav));
        assert_eq!(crowd.agent(a).unwrap().state, CrowdAgentState::Moving);

        for _ in 0..300 {
            crowd.step(1.0 / 60.0, &nav);
            if crowd.agent(a).unwrap().state == CrowdAgentState::Arrived {
                break;
            }
        }
        let agent = crowd.agent(a).unwrap();
        assert_eq!(agent.state, CrowdAgentState::Arrived);
        assert!(agent.position.distance(Vec3::new(5.0, 0.0, 0.0)) < 0.5);
    }

    #[test]
    fn crowd_head_on_agents_avoid_overlap_and_reach_goals() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -10.0, 10.0, -6.0, 6.0, 0.0);
        let nav = bake_navmesh(&tris, &NavBuildConfig::default());

        let mut crowd = CrowdManager::new();
        let a = crowd.add_agent(Vec3::new(-5.0, 0.0, 0.0), 0.5, 3.5, 14.0);
        let b = crowd.add_agent(Vec3::new(5.0, 0.0, 0.0), 0.5, 3.5, 14.0);
        assert!(crowd.set_agent_target(a, Vec3::new(5.0, 0.0, 0.0), &nav));
        assert!(crowd.set_agent_target(b, Vec3::new(-5.0, 0.0, 0.0), &nav));

        let mut min_dist = f32::INFINITY;
        for _ in 0..420 {
            crowd.step(1.0 / 60.0, &nav);
            let pa = crowd.agent(a).unwrap().position;
            let pb = crowd.agent(b).unwrap().position;
            min_dist = min_dist.min(pa.distance(pb));
            if crowd.agent(a).unwrap().state == CrowdAgentState::Arrived
                && crowd.agent(b).unwrap().state == CrowdAgentState::Arrived
            {
                break;
            }
        }

        assert!(
            min_dist >= 0.99,
            "head-on agents must not overlap (min_dist={min_dist})"
        );
        assert_eq!(crowd.agent(a).unwrap().state, CrowdAgentState::Arrived);
        assert_eq!(crowd.agent(b).unwrap().state, CrowdAgentState::Arrived);
    }

    #[test]
    fn crowd_clear_target_and_dense_separation() {
        let mut tris = Vec::new();
        push_quad_y_up(&mut tris, -8.0, 8.0, -8.0, 8.0, 1.0);
        let nav = bake_navmesh(&tris, &NavBuildConfig::default());

        let mut crowd = CrowdManager::new();
        let ids: Vec<_> = (0..4)
            .map(|_| crowd.add_agent(Vec3::new(0.0, 0.0, 0.0), 0.5, 3.0, 10.0))
            .collect();
        assert!(crowd.set_agent_target(ids[0], Vec3::new(3.0, 1.0, 0.0), &nav));
        crowd.clear_agent_target(ids[0]);
        assert_eq!(crowd.agent(ids[0]).unwrap().state, CrowdAgentState::Idle);
        assert!(crowd.agent(ids[0]).unwrap().target.is_none());

        for _ in 0..20 {
            crowd.step(1.0 / 60.0, &nav);
        }
        let agents = crowd.agents();
        for i in 0..agents.len() {
            assert!((agents[i].position.y - 1.0).abs() < 0.05);
            for j in (i + 1)..agents.len() {
                let d = Vec3::new(
                    agents[i].position.x - agents[j].position.x,
                    0.0,
                    agents[i].position.z - agents[j].position.z,
                )
                .length();
                assert!(d >= agents[i].radius + agents[j].radius - 1e-3);
            }
        }
    }

    #[test]
    fn blackboard_comparisons_and_cross_numeric() {
        let mut bb = Blackboard::new();
        bb.set("flag", BbValue::Bool(true));
        bb.set("count", BbValue::Int(5));
        bb.set("ratio", BbValue::Float(5.0));
        bb.set("tag", BbValue::Str("guard".to_string()));
        bb.set("pos", BbValue::Vec3(Vec3::new(1.0, 2.0, 3.0)));
        bb.set("pts", BbValue::Waypoints(vec![Vec3::ZERO, Vec3::X]));

        assert_eq!(bb.entries().len(), 6);
        assert!(bb.compare("flag", BlackboardCmp::Eq, &BbValue::Bool(true)));
        assert!(bb.compare("count", BlackboardCmp::Ge, &BbValue::Float(5.0)));
        assert!(bb.compare("ratio", BlackboardCmp::Eq, &BbValue::Int(5)));
        assert!(bb.compare("count", BlackboardCmp::Lt, &BbValue::Int(8)));
        assert!(bb.compare("tag", BlackboardCmp::Ne, &BbValue::Str("rogue".to_string())));
        assert!(bb.compare("pos", BlackboardCmp::Eq, &BbValue::Vec3(Vec3::new(1.0, 2.0, 3.0))));
        assert!(!bb.compare("missing", BlackboardCmp::Eq, &BbValue::Bool(false)));
        assert_eq!(bb.remove("flag"), Some(BbValue::Bool(true)));
        assert!(bb.get("flag").is_none());
    }

    #[test]
    fn bt_validate_detects_errors_and_preset_roundtrips() {
        let preset = BehaviorTreeAsset::preset_patrol_guard();
        assert!(preset.validate().is_ok());

        let file = temp_path("guard.bt.ron");
        preset.save_ron(&file).expect("save_ron must succeed");
        let loaded = BehaviorTreeAsset::load_ron(&file).expect("load_ron must succeed");
        let _ = std::fs::remove_file(&file);
        assert_eq!(preset, loaded);

        // Missing root.
        let mut bad = preset.clone();
        bad.root = BtNodeId(999);
        assert!(bad.validate().is_err());

        // Dangling child.
        let mut dangling = preset.clone();
        dangling.nodes[0].children.push(BtNodeId(777));
        assert!(dangling.validate().is_err());

        // Duplicate ID.
        let mut dup = preset.clone();
        dup.nodes.push(dup.nodes[0].clone());
        assert!(dup.validate().is_err());

        // Cycle.
        let cycle = BehaviorTreeAsset {
            name: "Cycle".to_string(),
            root: BtNodeId(1),
            nodes: vec![
                BtNode {
                    id: BtNodeId(1),
                    name: "A".to_string(),
                    kind: BtNodeKind::Selector,
                    children: vec![BtNodeId(2)],
                    editor_pos: [0.0, 0.0],
                },
                BtNode {
                    id: BtNodeId(2),
                    name: "B".to_string(),
                    kind: BtNodeKind::Sequence,
                    children: vec![BtNodeId(1)],
                    editor_pos: [0.0, 100.0],
                },
            ],
        };
        assert!(cycle.validate().is_err());
    }

    #[test]
    fn bt_composites_decorators_and_reactive_abort() {
        // Inverter + Succeeder + Repeater + Cooldown + Parallel + Wait + Log.
        let tree = BehaviorTreeAsset {
            name: "Decorators".to_string(),
            root: BtNodeId(1),
            nodes: vec![
                BtNode {
                    id: BtNodeId(1),
                    name: "Parallel".to_string(),
                    kind: BtNodeKind::Parallel { success_threshold: 2 },
                    children: vec![BtNodeId(2), BtNodeId(4), BtNodeId(6)],
                    editor_pos: [0.0, 0.0],
                },
                BtNode {
                    id: BtNodeId(2),
                    name: "Inv".to_string(),
                    kind: BtNodeKind::Inverter,
                    children: vec![BtNodeId(3)],
                    editor_pos: [0.0, 100.0],
                },
                BtNode {
                    id: BtNodeId(3),
                    name: "FailCheck".to_string(),
                    kind: BtNodeKind::CheckBlackboard {
                        key: "nope".to_string(),
                        cmp: BlackboardCmp::Eq,
                        value: BbValue::Bool(true),
                    },
                    children: vec![],
                    editor_pos: [0.0, 200.0],
                },
                BtNode {
                    id: BtNodeId(4),
                    name: "Succeeder".to_string(),
                    kind: BtNodeKind::Succeeder,
                    children: vec![BtNodeId(5)],
                    editor_pos: [100.0, 100.0],
                },
                BtNode {
                    id: BtNodeId(5),
                    name: "Log".to_string(),
                    kind: BtNodeKind::LogMessage {
                        message: "hi".to_string(),
                    },
                    children: vec![],
                    editor_pos: [100.0, 200.0],
                },
                BtNode {
                    id: BtNodeId(6),
                    name: "Wait".to_string(),
                    kind: BtNodeKind::Wait { duration: 1.0 },
                    children: vec![],
                    editor_pos: [200.0, 100.0],
                },
            ],
        };
        let mut bb = Blackboard::new();
        let mut inst = BtInstance::new();
        let (status, cmds) = tick_behavior_tree(&tree, &mut inst, &mut bb, 0.1, Vec3::ZERO);
        assert_eq!(status, BtStatus::Success);
        assert_eq!(cmds, vec![BtCommand::Log("hi".to_string())]);

        // Repeater (count = 2) + Cooldown (1.0s).
        let rep_tree = BehaviorTreeAsset {
            name: "RepCool".to_string(),
            root: BtNodeId(1),
            nodes: vec![
                BtNode {
                    id: BtNodeId(1),
                    name: "Cooldown".to_string(),
                    kind: BtNodeKind::Cooldown { secs: 1.0 },
                    children: vec![BtNodeId(2)],
                    editor_pos: [0.0, 0.0],
                },
                BtNode {
                    id: BtNodeId(2),
                    name: "Repeat2".to_string(),
                    kind: BtNodeKind::Repeater { count: 2 },
                    children: vec![BtNodeId(3)],
                    editor_pos: [0.0, 100.0],
                },
                BtNode {
                    id: BtNodeId(3),
                    name: "Sig".to_string(),
                    kind: BtNodeKind::EmitSignal {
                        signal_name: "ping".to_string(),
                    },
                    children: vec![],
                    editor_pos: [0.0, 200.0],
                },
            ],
        };
        let mut rep_inst = BtInstance::new();
        assert_eq!(
            tick_behavior_tree(&rep_tree, &mut rep_inst, &mut bb, 0.1, Vec3::ZERO).0,
            BtStatus::Running
        );
        assert_eq!(
            tick_behavior_tree(&rep_tree, &mut rep_inst, &mut bb, 0.1, Vec3::ZERO).0,
            BtStatus::Success
        );
        assert_eq!(
            tick_behavior_tree(&rep_tree, &mut rep_inst, &mut bb, 0.5, Vec3::ZERO).0,
            BtStatus::Failure,
            "cooldown should block immediate re-entry"
        );
        assert_eq!(
            tick_behavior_tree(&rep_tree, &mut rep_inst, &mut bb, 0.6, Vec3::ZERO).0,
            BtStatus::Running,
            "cooldown should expire after 1.1s total"
        );
    }

    #[test]
    fn bt_patrol_guard_switches_branches_reactively() {
        let bt = BehaviorTreeAsset::preset_patrol_guard();
        let mut inst = BtInstance::new();
        let mut bb = Blackboard::new();
        bb.set("alerted", BbValue::Bool(false));
        bb.set("heard_noise", BbValue::Bool(false));
        bb.set(
            "patrol_points",
            BbValue::Waypoints(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 0.0)]),
        );
        bb.set("target_pos", BbValue::Vec3(Vec3::new(10.0, 0.0, 0.0)));

        // Patrol branch moves from waypoint 0 (already reached) to waypoint 1.
        let (status, cmds) = tick_behavior_tree(&bt, &mut inst, &mut bb, 0.1, Vec3::ZERO);
        assert_eq!(status, BtStatus::Running);
        assert!(cmds.contains(&BtCommand::SetAnim("Walk".to_string())));
        assert!(cmds.contains(&BtCommand::MoveTo(Vec3::new(5.0, 0.0, 0.0))));

        // Alert overrides patrol immediately.
        bb.set("alerted", BbValue::Bool(true));
        let (status, cmds) = tick_behavior_tree(&bt, &mut inst, &mut bb, 0.1, Vec3::ZERO);
        assert_eq!(status, BtStatus::Running);
        assert!(cmds.contains(&BtCommand::SetAnim("Run".to_string())));
        assert!(cmds.contains(&BtCommand::EmitSignal("guard_alert".to_string())));
        assert!(cmds.contains(&BtCommand::MoveTo(Vec3::new(10.0, 0.0, 0.0))));

        // Second tick while alerted re-checks condition without spamming EmitSignal.
        let (status, cmds) = tick_behavior_tree(&bt, &mut inst, &mut bb, 0.1, Vec3::ZERO);
        assert_eq!(status, BtStatus::Running);
        assert!(!cmds.contains(&BtCommand::EmitSignal("guard_alert".to_string())));
        assert!(cmds.contains(&BtCommand::MoveTo(Vec3::new(10.0, 0.0, 0.0))));

        // Reset clears all statuses and active nodes.
        inst.reset();
        assert!(inst.node_statuses.is_empty());
        assert!(inst.active_nodes.is_empty());

        // Investigate branch listens for 1.5s then clears heard_noise.
        bb.set("alerted", BbValue::Bool(false));
        bb.set("heard_noise", BbValue::Bool(true));
        assert_eq!(
            tick_behavior_tree(&bt, &mut inst, &mut bb, 1.0, Vec3::ZERO).0,
            BtStatus::Running
        );
        let (_s, cmds) = tick_behavior_tree(&bt, &mut inst, &mut bb, 0.6, Vec3::ZERO);
        assert!(cmds.contains(&BtCommand::SetAnim("LookAround".to_string())));
        assert_eq!(bb.get("heard_noise"), Some(&BbValue::Bool(false)));
    }

    #[test]
    fn fsm_npc_guardian_priority_transitions_and_ron_roundtrip() {
        let fsm = FsmAsset::preset_npc_guardian();
        assert_eq!(fsm.states.len(), 4);
        assert_eq!(fsm.initial_state, FsmStateId(1));

        let file = temp_path("guardian.fsm.ron");
        fsm.save_ron(&file).expect("save_ron must succeed");
        let loaded = FsmAsset::load_ron(&file).expect("load_ron must succeed");
        let _ = std::fs::remove_file(&file);
        assert_eq!(fsm, loaded);

        let mut inst = FsmInstance::new(&fsm);
        let mut bb = Blackboard::new();
        assert_eq!(tick_fsm(&fsm, &mut inst, &bb, 0.5), None);
        assert!((inst.time_in_state - 0.5).abs() < 1e-5);

        // Idle -> Patrol.
        bb.set("patrol_active", BbValue::Bool(true));
        assert_eq!(
            tick_fsm(&fsm, &mut inst, &bb, 0.25),
            Some((FsmStateId(1), FsmStateId(2)))
        );
        assert_eq!(inst.time_in_state, 0.0);

        // Both heard_noise (priority 5) and alerted (priority 10) set -> must jump to Alert!
        bb.set("heard_noise", BbValue::Bool(true));
        bb.set("alerted", BbValue::Bool(true));
        assert_eq!(
            tick_fsm(&fsm, &mut inst, &bb, 0.1),
            Some((FsmStateId(2), FsmStateId(4)))
        );

        // Alert -> Investigate when alerted clears.
        bb.set("alerted", BbValue::Bool(false));
        assert_eq!(
            tick_fsm(&fsm, &mut inst, &bb, 0.1),
            Some((FsmStateId(4), FsmStateId(3)))
        );

        // Investigate -> Patrol when noise clears.
        bb.set("heard_noise", BbValue::Bool(false));
        assert_eq!(
            tick_fsm(&fsm, &mut inst, &bb, 0.1),
            Some((FsmStateId(3), FsmStateId(2)))
        );
    }
}
