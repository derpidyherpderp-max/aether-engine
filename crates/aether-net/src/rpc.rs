//! Remote procedure call routing, permission enforcement, and bounded diagnostics logging.

use crate::error::NetError;
use crate::protocol::PeerId;
use crate::replication::ReplicatedValue;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Maximum number of recent RPC entries kept in the diagnostics ring.
const MAX_RPC_LOG_ENTRIES: usize = 64;

/// Routing destination for an RPC invocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RpcTarget {
    Server,
    AllClients,
    Client(PeerId),
    Others,
}

/// Transport reliability requirement for an RPC invocation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RpcReliability {
    #[default]
    ReliableOrdered,
    Unreliable,
}

/// Authorization policy enforced by [`RpcRouter`] before dispatching a registered RPC.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RpcPermission {
    AnyClient,
    OwnerOnly,
    ServerOnly,
}

/// Serializable RPC invocation payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcCall {
    pub rpc_id: u32,
    pub method: String,
    pub sender: PeerId,
    pub target: RpcTarget,
    pub reliability: RpcReliability,
    pub args: Vec<ReplicatedValue>,
}

/// Recorded RPC validation outcome stored in [`RpcRouter::recent_log`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcLogEntry {
    pub tick: u32,
    pub call: RpcCall,
    pub accepted: bool,
    pub reason: String,
}

/// Validates RPC authorization policies, buffers outbound invocations, and logs recent traffic.
#[derive(Clone, Debug, Default)]
pub struct RpcRouter {
    registry: HashMap<String, RpcPermission>,
    outbound: VecDeque<RpcCall>,
    log: Vec<RpcLogEntry>,
}

impl RpcRouter {
    /// Creates an empty RPC router.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an RPC method name with the specified caller permission policy.
    pub fn register(&mut self, method: impl Into<String>, permission: RpcPermission) {
        self.registry.insert(method.into(), permission);
    }

    /// Validates caller permission for `call`, appends an entry to the recent log, and returns
    /// the resolved [`RpcTarget`] when accepted.
    pub fn validate_and_route(
        &mut self,
        call: RpcCall,
        is_from_server: bool,
        entity_owner: Option<PeerId>,
        tick: u32,
    ) -> Result<RpcTarget, NetError> {
        let Some(&permission) = self.registry.get(&call.method) else {
            let method = call.method.clone();
            self.push_log(RpcLogEntry {
                tick,
                call,
                accepted: false,
                reason: "unknown rpc".to_string(),
            });
            return Err(NetError::UnknownRpc(method));
        };

        let allowed = match permission {
            RpcPermission::AnyClient => true,
            RpcPermission::OwnerOnly => is_from_server || entity_owner == Some(call.sender),
            RpcPermission::ServerOnly => is_from_server,
        };

        if allowed {
            let target = call.target;
            self.push_log(RpcLogEntry {
                tick,
                call,
                accepted: true,
                reason: "accepted".to_string(),
            });
            Ok(target)
        } else {
            let reason = match permission {
                RpcPermission::OwnerOnly => "caller does not own target entity".to_string(),
                RpcPermission::ServerOnly => "server-only RPC rejected from client".to_string(),
                RpcPermission::AnyClient => unreachable!(),
            };
            let method = call.method.clone();
            self.push_log(RpcLogEntry {
                tick,
                call,
                accepted: false,
                reason: reason.clone(),
            });
            Err(NetError::UnauthorizedRpc { method, reason })
        }
    }

    /// Queues an outbound RPC call to be sent on the next network pump.
    pub fn queue_outbound(&mut self, call: RpcCall) {
        self.outbound.push_back(call);
    }

    /// Drains all queued outbound RPC calls in FIFO order.
    pub fn drain_outbound(&mut self) -> Vec<RpcCall> {
        self.outbound.drain(..).collect()
    }

    /// Returns the bounded ring of recent accepted and rejected RPC calls.
    pub fn recent_log(&self) -> &[RpcLogEntry] {
        &self.log
    }

    fn push_log(&mut self, entry: RpcLogEntry) {
        if self.log.len() >= MAX_RPC_LOG_ENTRIES {
            self.log.remove(0);
        }
        self.log.push(entry);
    }
}
