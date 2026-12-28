//! DAG-compiled parallel system scheduler built on `petgraph` and `rayon`.
//!
//! Shared systems receive `&hecs::World` and execute concurrently inside `rayon::scope` when
//! their declared [`SystemAccess`] sets do not conflict. `hecs::World` is `Sync` with atomic
//! per-archetype dynamic borrows, so disjoint component queries and even disjoint `&mut T`
//! queries execute safely in parallel with zero `unsafe` code in this module. Systems that
//! require structural world mutation (`&mut hecs::World`) are registered as exclusive and
//! run sequentially in their own isolated batch.

use crate::input::InputState;
use crate::profiler::FrameProfiler;
use crate::signals::SignalBus;
use crate::time::EngineTime;
use hecs::World;
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction;
use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// Execution stage within an engine frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Startup,
    FixedUpdate,
    Update,
    LateUpdate,
    Render,
}

impl Stage {
    pub const ALL: [Stage; 5] = [
        Self::Startup,
        Self::FixedUpdate,
        Self::Update,
        Self::LateUpdate,
        Self::Render,
    ];
}

/// Declared component/resource read/write footprint used to resolve system conflicts.
#[derive(Clone, Debug, Default)]
pub struct SystemAccess {
    pub reads: HashSet<TypeId>,
    pub writes: HashSet<TypeId>,
    /// When `true`, the system conflicts with every other system in the stage.
    pub exclusive: bool,
}

impl SystemAccess {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a read dependency on type `T`.
    pub fn read<T: 'static>(mut self) -> Self {
        self.reads.insert(TypeId::of::<T>());
        self
    }

    /// Declares a write dependency on type `T`.
    pub fn write<T: 'static>(mut self) -> Self {
        self.writes.insert(TypeId::of::<T>());
        self
    }

    /// Marks this system as exclusive (cannot run concurrently with any other system).
    pub fn exclusive(mut self) -> Self {
        self.exclusive = true;
        self
    }

    /// Returns `true` if `self` and `other` cannot safely run in parallel.
    pub fn conflicts_with(&self, other: &Self) -> bool {
        if self.exclusive || other.exclusive {
            return true;
        }
        !self.writes.is_disjoint(&other.reads)
            || !self.writes.is_disjoint(&other.writes)
            || !self.reads.is_disjoint(&other.writes)
    }
}

/// Read-only/thread-safe engine resources passed to scheduled systems.
pub struct SystemContext<'a> {
    pub time: &'a EngineTime,
    pub input: &'a InputState,
    pub signals: &'a SignalBus,
}

type SharedSystemFn = Box<dyn Fn(&World, &SystemContext<'_>) + Send + Sync>;
type ExclusiveSystemFn = Box<dyn Fn(&mut World, &SystemContext<'_>) + Send + Sync>;

enum SystemExec {
    Shared(SharedSystemFn),
    Exclusive(ExclusiveSystemFn),
}

struct SystemEntry {
    name: String,
    access: SystemAccess,
    exec: SystemExec,
}

struct StageSchedule {
    systems: Vec<SystemEntry>,
    batches: Vec<Vec<usize>>,
}

impl StageSchedule {
    fn new() -> Self {
        Self {
            systems: Vec::new(),
            batches: Vec::new(),
        }
    }

    /// Builds a conflict DAG in registration order and assigns ASAP parallel execution batches.
    fn compile(&mut self) {
        self.batches.clear();
        let n = self.systems.len();
        if n == 0 {
            return;
        }

        let mut graph = DiGraph::<usize, ()>::with_capacity(n, n);
        let nodes: Vec<NodeIndex> = (0..n).map(|i| graph.add_node(i)).collect();

        // Directed edges only go from lower index to higher index, preserving registration
        // order for conflicting systems and guaranteeing acyclicity.
        for i in 0..n {
            for j in (i + 1)..n {
                if self.systems[i].access.conflicts_with(&self.systems[j].access) {
                    graph.add_edge(nodes[i], nodes[j], ());
                }
            }
        }

        let order = match toposort(&graph, None) {
            Ok(order) => order,
            Err(_) => {
                // Defensive sequential fallback; index-ordered edges cannot cycle.
                self.batches = (0..n).map(|i| vec![i]).collect();
                return;
            }
        };

        let mut level = vec![0usize; n];
        let mut max_level = 0usize;
        for node in order {
            let mut my_level = 0usize;
            for pred in graph.neighbors_directed(node, Direction::Incoming) {
                my_level = my_level.max(level[pred.index()] + 1);
            }
            level[node.index()] = my_level;
            max_level = max_level.max(my_level);
        }

        let mut batches = vec![Vec::new(); max_level + 1];
        for (idx, &lvl) in level.iter().enumerate() {
            batches[lvl].push(idx);
        }
        batches.retain(|b| !b.is_empty());
        self.batches = batches;
    }
}

/// Multi-stage DAG system scheduler with conflict-free `rayon` batch execution.
#[derive(Default)]
pub struct Schedule {
    stages: HashMap<Stage, StageSchedule>,
}

impl Schedule {
    /// Creates an empty schedule.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a shared-world system (`&World`) that can run in parallel with non-conflicting systems.
    pub fn add_system<F>(
        &mut self,
        stage: Stage,
        name: impl Into<String>,
        access: SystemAccess,
        func: F,
    ) -> &mut Self
    where
        F: Fn(&World, &SystemContext<'_>) + Send + Sync + 'static,
    {
        let stage_sched = self.stages.entry(stage).or_insert_with(StageSchedule::new);
        stage_sched.systems.push(SystemEntry {
            name: name.into(),
            access,
            exec: SystemExec::Shared(Box::new(func)),
        });
        stage_sched.compile();
        self
    }

    /// Registers an exclusive-world system (`&mut World`) that executes sequentially in its own batch.
    pub fn add_exclusive_system<F>(
        &mut self,
        stage: Stage,
        name: impl Into<String>,
        func: F,
    ) -> &mut Self
    where
        F: Fn(&mut World, &SystemContext<'_>) + Send + Sync + 'static,
    {
        let stage_sched = self.stages.entry(stage).or_insert_with(StageSchedule::new);
        stage_sched.systems.push(SystemEntry {
            name: name.into(),
            access: SystemAccess::new().exclusive(),
            exec: SystemExec::Exclusive(Box::new(func)),
        });
        stage_sched.compile();
        self
    }

    /// Returns the compiled parallel execution batches (system names per batch) for `stage`.
    pub fn plan_batches(&self, stage: Stage) -> Vec<Vec<String>> {
        let Some(stage_sched) = self.stages.get(&stage) else {
            return Vec::new();
        };
        stage_sched
            .batches
            .iter()
            .map(|batch| {
                batch
                    .iter()
                    .map(|&idx| stage_sched.systems[idx].name.clone())
                    .collect()
            })
            .collect()
    }

    /// Returns the number of systems registered in `stage`.
    pub fn system_count(&self, stage: Stage) -> usize {
        self.stages.get(&stage).map_or(0, |s| s.systems.len())
    }

    /// Executes all batches in `stage` sequentially, running multi-system batches in parallel via `rayon`.
    pub fn run_stage(&self, stage: Stage, world: &mut World, ctx: &SystemContext<'_>) {
        let Some(stage_sched) = self.stages.get(&stage) else {
            return;
        };

        for batch in &stage_sched.batches {
            if batch.len() == 1 {
                let entry = &stage_sched.systems[batch[0]];
                match &entry.exec {
                    SystemExec::Shared(f) => f(&*world, ctx),
                    SystemExec::Exclusive(f) => f(world, ctx),
                }
            } else {
                // Compile guarantees every batch with len > 1 contains only non-conflicting
                // non-exclusive systems, so all entries are Shared.
                let world_ref: &World = &*world;
                rayon::scope(|scope| {
                    for &idx in batch {
                        let entry = &stage_sched.systems[idx];
                        if let SystemExec::Shared(f) = &entry.exec {
                            scope.spawn(move |_| f(world_ref, ctx));
                        }
                    }
                });
            }
        }
    }

    /// Executes all batches in `stage` and records wall-clock stage duration into `profiler`.
    pub fn run_stage_profiled(
        &self,
        stage: Stage,
        world: &mut World,
        ctx: &SystemContext<'_>,
        profiler: &mut FrameProfiler,
    ) {
        let start = Instant::now();
        self.run_stage(stage, world, ctx);
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        profiler.record_scope(format!("stage::{stage:?}"), ms);
    }
}
