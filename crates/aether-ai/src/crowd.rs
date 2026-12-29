use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::navmesh::NavMesh;

/// Unique handle identifying an agent inside a [`CrowdManager`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CrowdAgentId(pub u32);

/// Navigation state of a crowd agent.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrowdAgentState {
    Idle,
    Moving,
    Arrived,
}

/// Simulated crowd agent with steering, RVO-style avoidance, and navmesh clamping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdAgent {
    pub id: CrowdAgentId,
    pub position: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub max_speed: f32,
    pub acceleration: f32,
    pub state: CrowdAgentState,
    pub path: Vec<Vec3>,
    pub waypoint_index: usize,
    pub target: Option<Vec3>,
}

/// Manages local steering, path following, and pairwise RVO-style avoidance for multiple agents.
#[derive(Clone, Debug, Default)]
pub struct CrowdManager {
    agents: Vec<CrowdAgent>,
    next_id: u32,
}

impl CrowdManager {
    /// Creates an empty crowd manager.
    pub fn new() -> Self {
        Self {
            agents: Vec::new(),
            next_id: 1,
        }
    }

    /// Spawns a new idle agent and returns its unique [`CrowdAgentId`].
    pub fn add_agent(
        &mut self,
        pos: Vec3,
        radius: f32,
        max_speed: f32,
        acceleration: f32,
    ) -> CrowdAgentId {
        let id = CrowdAgentId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.agents.push(CrowdAgent {
            id,
            position: pos,
            velocity: Vec3::ZERO,
            radius: radius.max(0.05),
            max_speed: max_speed.max(0.0),
            acceleration: acceleration.max(0.0),
            state: CrowdAgentState::Idle,
            path: Vec::new(),
            waypoint_index: 0,
            target: None,
        });
        id
    }

    /// Returns a shared reference to the agent with `id`, if present.
    pub fn agent(&self, id: CrowdAgentId) -> Option<&CrowdAgent> {
        self.agents.iter().find(|a| a.id == id)
    }

    /// Returns a mutable reference to the agent with `id`, if present.
    pub fn agent_mut(&mut self, id: CrowdAgentId) -> Option<&mut CrowdAgent> {
        self.agents.iter_mut().find(|a| a.id == id)
    }

    /// Returns all managed crowd agents.
    pub fn agents(&self) -> &[CrowdAgent] {
        &self.agents
    }

    /// Plans a path on `navmesh` from the agent's current position to `target`.
    ///
    /// Returns `true` if a valid path was found and assigned.
    pub fn set_agent_target(
        &mut self,
        id: CrowdAgentId,
        target: Vec3,
        navmesh: &NavMesh,
    ) -> bool {
        let Some(agent) = self.agents.iter_mut().find(|a| a.id == id) else {
            return false;
        };
        let Some(path) = navmesh.find_path(agent.position, target) else {
            return false;
        };
        if path.is_empty() {
            return false;
        }
        let resolved_target = *path.last().unwrap_or(&target);
        let start_wp = if path.len() > 1 && horizontal_dist(agent.position, path[0]) <= 0.15 {
            1
        } else {
            0
        };
        agent.target = Some(resolved_target);
        agent.path = path;
        agent.waypoint_index = start_wp;
        agent.state = CrowdAgentState::Moving;
        true
    }

    /// Clears the agent's current path and target, returning it to [`CrowdAgentState::Idle`].
    pub fn clear_agent_target(&mut self, id: CrowdAgentId) {
        if let Some(agent) = self.agents.iter_mut().find(|a| a.id == id) {
            agent.target = None;
            agent.path.clear();
            agent.waypoint_index = 0;
            agent.velocity = Vec3::ZERO;
            agent.state = CrowdAgentState::Idle;
        }
    }

    /// Advances all crowd agents by `dt` seconds with waypoint steering, arrival damping,
    /// RVO-style pairwise avoidance/separation, and smooth navmesh height clamping.
    pub fn step(&mut self, dt: f32, navmesh: &NavMesh) {
        if !dt.is_finite() || dt <= 0.0 || self.agents.is_empty() {
            return;
        }

        const MAX_SUBSTEP: f32 = 0.05;
        let steps = (dt / MAX_SUBSTEP).ceil().max(1.0) as usize;
        let sub_dt = dt / steps as f32;

        for _ in 0..steps {
            self.substep(sub_dt, navmesh);
        }
    }

    fn substep(&mut self, dt: f32, navmesh: &NavMesh) {
        let count = self.agents.len();
        let snapshot: Vec<(CrowdAgentId, Vec3, Vec3, f32, CrowdAgentState)> = self
            .agents
            .iter()
            .map(|a| (a.id, a.position, a.velocity, a.radius, a.state))
            .collect();

        let mut desired_velocities = vec![Vec3::ZERO; count];

        // 1. Waypoint steering & arrival damping.
        for (i, agent) in self.agents.iter_mut().enumerate() {
            if agent.state != CrowdAgentState::Moving || agent.path.is_empty() {
                continue;
            }

            let advance_dist = (agent.radius * 0.65).max(0.25);
            while agent.waypoint_index + 1 < agent.path.len()
                && horizontal_dist(agent.position, agent.path[agent.waypoint_index]) <= advance_dist
            {
                agent.waypoint_index += 1;
            }

            let wp = agent.path[agent.waypoint_index.min(agent.path.len() - 1)];
            let to_wp = Vec3::new(wp.x - agent.position.x, 0.0, wp.z - agent.position.z);
            let dist = to_wp.length();
            let is_final = agent.waypoint_index + 1 >= agent.path.len();
            let arrival_dist = (agent.radius * 0.45).max(0.15);

            if is_final && dist <= arrival_dist {
                agent.state = CrowdAgentState::Arrived;
                agent.velocity = Vec3::ZERO;
                desired_velocities[i] = Vec3::ZERO;
                continue;
            }

            if dist > 1e-5 {
                let dir = to_wp / dist;
                let speed = if is_final {
                    let slowing_radius = (agent.radius * 2.5).max(1.0);
                    if dist < slowing_radius {
                        agent.max_speed * (dist / slowing_radius).clamp(0.12, 1.0)
                    } else {
                        agent.max_speed
                    }
                } else {
                    agent.max_speed
                };
                desired_velocities[i] = dir * speed;
            }
        }

        // 2. RVO-style pairwise predictive avoidance + soft separation.
        const TIME_HORIZON: f32 = 1.5;
        for (i, (id_i, pos_i, _vel_i, r_i, state_i)) in snapshot.iter().enumerate() {
            let mut steer = desired_velocities[i];
            let max_speed = self.agents[i].max_speed;
            let mut avoidance = Vec3::ZERO;

            for (j, (id_j, pos_j, vel_j, r_j, _)) in snapshot.iter().enumerate() {
                if i == j {
                    continue;
                }
                let rel_p = Vec3::new(pos_i.x - pos_j.x, 0.0, pos_i.z - pos_j.z);
                let dist = rel_p.length();
                let min_sep = r_i + r_j + 0.06;

                let normal = if dist > 1e-4 {
                    rel_p / dist
                } else if id_i < id_j {
                    Vec3::X
                } else {
                    Vec3::NEG_X
                };

                // Soft positional repulsion when close.
                let comfort_dist = min_sep + 0.45;
                if dist < comfort_dist {
                    let weight = 1.0 - (dist / comfort_dist).clamp(0.0, 1.0);
                    let push_scale = if *state_i == CrowdAgentState::Moving {
                        max_speed.max(1.0) * 1.6
                    } else {
                        max_speed.max(1.0) * 0.8
                    };
                    avoidance += normal * (weight * push_scale);
                }

                // Velocity-obstacle style closest-approach deflection for moving agents.
                if *state_i == CrowdAgentState::Moving {
                    let rel_v = Vec3::new(
                        desired_velocities[i].x - vel_j.x,
                        0.0,
                        desired_velocities[i].z - vel_j.z,
                    );
                    let rel_v_sq = rel_v.length_squared();
                    if rel_v_sq > 1e-4 {
                        // Time of closest approach minimizing |rel_p + rel_v * t|.
                        let tca = (-rel_p.dot(rel_v) / rel_v_sq).clamp(0.0, TIME_HORIZON);
                        if tca > 0.0 {
                            let closest = rel_p + rel_v * tca;
                            let closest_dist = closest.length();
                            let avoid_radius = min_sep + 0.25;
                            if closest_dist < avoid_radius {
                                let urgency = (1.0 - tca / TIME_HORIZON)
                                    * (1.0 - closest_dist / avoid_radius);
                                let forward = Vec3::new(
                                    desired_velocities[i].x,
                                    0.0,
                                    desired_velocities[i].z,
                                )
                                .normalize_or(normal);
                                // Right-hand rule in Y-up: forward × +Y = (-forward.z, 0, forward.x).
                                // Each agent stepping to its own right guarantees head-on pairs pass oppositely.
                                let tangent_right = Vec3::new(-forward.z, 0.0, forward.x);
                                let lateral = if closest_dist > 1e-3 {
                                    let c_dir = closest / closest_dist;
                                    // If nearly head-on, bias strongly toward each agent's own right.
                                    if c_dir.dot(forward).abs() > 0.85 || forward.dot(-normal) > 0.85
                                    {
                                        tangent_right
                                    } else {
                                        c_dir
                                    }
                                } else {
                                    tangent_right
                                };
                                avoidance += lateral * (urgency * max_speed.max(1.0) * 2.2);
                            }
                        }
                    }
                }
            }

            steer += avoidance;
            steer.y = 0.0;
            let len = steer.length();
            if len > max_speed && len > 1e-6 {
                steer *= max_speed / len;
            }
            desired_velocities[i] = steer;
        }

        // 3. Integrate velocities and positions.
        for (i, agent) in self.agents.iter_mut().enumerate() {
            let dv = desired_velocities[i] - Vec3::new(agent.velocity.x, 0.0, agent.velocity.z);
            let max_dv = agent.acceleration * dt;
            let dv_len = dv.length();
            let applied_dv = if dv_len > max_dv && dv_len > 1e-6 {
                dv * (max_dv / dv_len)
            } else {
                dv
            };
            agent.velocity.x += applied_dv.x;
            agent.velocity.y = 0.0;
            agent.velocity.z += applied_dv.z;

            let speed = Vec3::new(agent.velocity.x, 0.0, agent.velocity.z).length();
            if speed > agent.max_speed && speed > 1e-6 {
                let s = agent.max_speed / speed;
                agent.velocity.x *= s;
                agent.velocity.z *= s;
            }

            agent.position.x += agent.velocity.x * dt;
            agent.position.z += agent.velocity.z * dt;
        }

        // 4. Hard positional separation iterations so overlapping agents are strictly pushed apart.
        for _ in 0..3 {
            for i in 0..count {
                for j in (i + 1)..count {
                    let pi = self.agents[i].position;
                    let pj = self.agents[j].position;
                    let dx = pj.x - pi.x;
                    let dz = pj.z - pi.z;
                    let dist_sq = dx * dx + dz * dz;
                    let min_dist = self.agents[i].radius + self.agents[j].radius;
                    if dist_sq < min_dist * min_dist {
                        let dist = dist_sq.sqrt();
                        let (nx, nz) = if dist > 1e-5 {
                            (dx / dist, dz / dist)
                        } else if self.agents[i].id < self.agents[j].id {
                            (1.0, 0.0)
                        } else {
                            (-1.0, 0.0)
                        };
                        let push = (min_dist - dist) * 0.5 + 1e-4;
                        self.agents[i].position.x -= nx * push;
                        self.agents[i].position.z -= nz * push;
                        self.agents[j].position.x += nx * push;
                        self.agents[j].position.z += nz * push;
                    }
                }
            }
        }

        // 5. Smooth clamping onto the navmesh surface.
        if !navmesh.polygons.is_empty() {
            let y_blend = 1.0 - (-18.0 * dt).exp();
            for agent in &mut self.agents {
                if let Some((_poly_id, closest)) = navmesh.closest_point(agent.position) {
                    agent.position.x = closest.x;
                    agent.position.z = closest.z;
                    let dy = (closest.y - agent.position.y).abs();
                    if dy > 0.5 {
                        agent.position.y = closest.y;
                    } else {
                        agent.position.y += (closest.y - agent.position.y) * y_blend;
                    }
                }
            }
        }
    }
}

#[inline]
fn horizontal_dist(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    (dx * dx + dz * dz).sqrt()
}
