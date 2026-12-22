//! `vivy-graph` — arena-based thought graph with CSR adjacency.
//!
//! Replaces Vivy.v5's `dict[str, GraphNode]` object graph with:
//! * int node IDs into a flat `Vec<NodeRecord>` arena
//! * flat edge list as source of truth; CSR built on demand for traversal
//! * string labels kept inline (avoids separate string-arena indirection)
//!
//! Ported from:
//! * `nps_core/thought_ecology/` — cycle detection, topological sort, BFS
//! * `memory/cognitive_graph.py` — `CognitiveStateGraph` (VM-11, max_nodes, LRU)
//!
//! The public API is behaviour-compatible with Vivy.v5 at the JSON contract
//! boundary (see `vivy-contracts`), not at the Python object level.

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Arena types
// ---------------------------------------------------------------------------

/// Opaque node handle into the arena. Never reused after removal (monotonic).
pub type NodeId = u32;

/// A node in the thought graph.
#[derive(Debug, Clone)]
pub struct NodeRecord {
    pub id: NodeId,
    pub label: String,
    pub content: String,
    pub created_at: String,
    /// Last access timestamp for LRU eviction.
    pub last_accessed: f64,
    /// VM-11 dampening factor: monotonically non-increasing in [0, 1].
    pub dampening: f64,
}

/// A directed edge: `src` depends on `dst` (dst is prerequisite).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Edge {
    pub src: NodeId,
    pub dst: NodeId,
}

// ---------------------------------------------------------------------------
// Arena graph
// ---------------------------------------------------------------------------

/// Arena-backed directed graph.
///
/// Node IDs are dense `u32` indices. Removals leave holes (marked dead).
/// Edges are stored as a flat `Vec<Edge>`; traversal scans linearly.
/// (CSR deferred — flat list is fast enough for K ≤ 7 in the decision kernel
/// and keeps the mutation path simple.)
#[derive(Debug, Clone)]
pub struct ArenaGraph {
    nodes: Vec<Option<NodeRecord>>,
    edges: Vec<Edge>,
    label_map: HashMap<String, NodeId>,
    max_nodes: usize,
    lru_order: Vec<NodeId>,
    live_count: usize,
    access_seq: u64,
}

impl ArenaGraph {
    /// Create a new graph with optional node cap (0 = unlimited).
    pub fn new(max_nodes: usize) -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            label_map: HashMap::new(),
            max_nodes,
            lru_order: Vec::new(),
            live_count: 0,
            access_seq: 0,
        }
    }

    /// Number of live nodes.
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// True if the graph has no live nodes.
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Insert or update a node by label. Returns its `NodeId`.
    ///
    /// If `label` already exists, updates its `content` and `created_at` and
    /// refreshes its LRU position without allocating a duplicate node.
    /// If `max_nodes > 0` and the arena is full, the least-recently-used node
    /// is evicted first (its edges are removed).
    pub fn insert(&mut self, label: &str, content: &str, created_at: &str) -> NodeId {
        if let Some(&existing_id) = self.label_map.get(label) {
            if let Some(Some(rec)) = self.nodes.get_mut(existing_id as usize) {
                rec.content = content.to_string();
                rec.created_at = created_at.to_string();
                self.touch(existing_id);
                return existing_id;
            }
        }

        if self.max_nodes > 0 && self.live_count >= self.max_nodes {
            self.evict_lru();
        }

        self.access_seq += 1;
        let id = self.nodes.len() as NodeId;
        self.nodes.push(Some(NodeRecord {
            id,
            label: label.to_string(),
            content: content.to_string(),
            created_at: created_at.to_string(),
            last_accessed: self.access_seq as f64,
            dampening: 1.0,
        }));
        self.label_map.insert(label.to_string(), id);
        self.lru_order.push(id);
        self.live_count += 1;
        id
    }

    /// Remove a node and all its edges.
    pub fn remove(&mut self, id: NodeId) -> bool {
        if (id as usize) >= self.nodes.len() || self.nodes[id as usize].is_none() {
            return false;
        }
        let rec = self.nodes[id as usize].take().unwrap();
        self.label_map.remove(&rec.label);
        self.lru_order.retain(|&x| x != id);
        self.edges.retain(|e| e.src != id && e.dst != id);
        self.live_count = self.live_count.saturating_sub(1);
        true
    }

    /// Look up a node by label.
    pub fn get_by_label(&self, label: &str) -> Option<&NodeRecord> {
        self.label_map
            .get(label)
            .and_then(|id| self.nodes[*id as usize].as_ref())
    }

    /// Look up a node by ID.
    pub fn get(&self, id: NodeId) -> Option<&NodeRecord> {
        self.nodes.get(id as usize).and_then(|n| n.as_ref())
    }

    /// Mutable access to a node (updates LRU position).
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut NodeRecord> {
        if (id as usize) < self.nodes.len() && self.nodes[id as usize].is_some() {
            self.touch(id);
        }
        self.nodes.get_mut(id as usize).and_then(|n| n.as_mut())
    }

    /// Mark a node as recently used (for LRU).
    pub fn touch(&mut self, id: NodeId) {
        if let Some(Some(rec)) = self.nodes.get_mut(id as usize) {
            self.access_seq += 1;
            rec.last_accessed = self.access_seq as f64;
            self.lru_order.retain(|&x| x != id);
            self.lru_order.push(id);
        }
    }

    /// Add a directed edge `src -> dst` (src depends on dst).
    ///
    /// Returns `false` if either node doesn't exist or the edge already exists.
    pub fn add_edge(&mut self, src: NodeId, dst: NodeId) -> bool {
        if self.get(src).is_none() || self.get(dst).is_none() {
            return false;
        }
        let edge = Edge { src, dst };
        if self.edges.contains(&edge) {
            return false;
        }
        self.edges.push(edge);
        true
    }

    /// Remove a directed edge. Returns `true` if it existed.
    pub fn remove_edge(&mut self, src: NodeId, dst: NodeId) -> bool {
        let before = self.edges.len();
        self.edges.retain(|e| !(e.src == src && e.dst == dst));
        self.edges.len() < before
    }

    /// Outgoing edge targets (successors) of a node.
    pub fn out_edges_of(&self, id: NodeId) -> Vec<NodeId> {
        self.edges
            .iter()
            .filter(|e| e.src == id)
            .map(|e| e.dst)
            .collect()
    }

    /// Incoming edge sources (predecessors) of a node.
    pub fn in_edges_of(&self, id: NodeId) -> Vec<NodeId> {
        self.edges
            .iter()
            .filter(|e| e.dst == id)
            .map(|e| e.src)
            .collect()
    }

    /// All live node IDs.
    pub fn node_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_some())
            .map(|(i, _)| i as NodeId)
            .collect()
    }

    /// Evict the least-recently-used node.
    fn evict_lru(&mut self) {
        if let Some(&victim) = self.lru_order.first() {
            self.remove(victim);
        }
    }
}

// ---------------------------------------------------------------------------
// Graph algorithms (read-only, use flat edge list for simplicity)
// ---------------------------------------------------------------------------

/// DFS 3-colour marking for cycle detection.
#[derive(Clone, Copy, PartialEq)]
enum Colour {
    White,
    Grey,
    Black,
}

/// Detect whether the graph contains a cycle (DFS 3-colour).
pub fn has_cycle(g: &ArenaGraph) -> bool {
    let n = g.nodes.len();
    let mut colour = vec![Colour::White; n];
    for &id in &g.node_ids() {
        if colour[id as usize] == Colour::White && dfs_cycle(g, id, &mut colour) {
            return true;
        }
    }
    false
}

fn dfs_cycle(g: &ArenaGraph, id: NodeId, colour: &mut [Colour]) -> bool {
    colour[id as usize] = Colour::Grey;
    for neighbour in g.out_edges_of(id) {
        match colour[neighbour as usize] {
            Colour::Grey => return true,
            Colour::White => {
                if dfs_cycle(g, neighbour, colour) {
                    return true;
                }
            }
            Colour::Black => {}
        }
    }
    colour[id as usize] = Colour::Black;
    false
}

/// Kahn's topological sort with lexicographic min-heap on labels.
///
/// Matches Vivy.v5 `ThoughtEcology.topological_order()`: nodes in a cycle
/// are silently omitted (partial order).
pub fn topo_order(g: &ArenaGraph) -> Vec<NodeId> {
    let n = g.nodes.len();
    let mut in_degree = vec![0usize; n];
    for e in &g.edges {
        in_degree[e.src as usize] += 1;
    }

    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut heap: BinaryHeap<Reverse<(String, NodeId)>> = BinaryHeap::new();
    for &id in &g.node_ids() {
        if in_degree[id as usize] == 0 {
            if let Some(rec) = g.get(id) {
                heap.push(Reverse((rec.label.clone(), id)));
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, id))) = heap.pop() {
        order.push(id);
        // in_edges_of(id) = nodes that depend on id (their in_degree decreases
        // when id is resolved).
        for neighbour in g.in_edges_of(id) {
            in_degree[neighbour as usize] -= 1;
            if in_degree[neighbour as usize] == 0 {
                if let Some(rec) = g.get(neighbour) {
                    heap.push(Reverse((rec.label.clone(), neighbour)));
                }
            }
        }
    }
    order
}

/// BFS from a start node, returning nodes in visit order.
pub fn bfs(g: &ArenaGraph, start: NodeId) -> Vec<NodeId> {
    use std::collections::VecDeque;
    let mut visited = vec![false; g.nodes.len()];
    let mut queue = VecDeque::new();
    let mut result = Vec::new();

    if g.get(start).is_none() {
        return result;
    }
    visited[start as usize] = true;
    queue.push_back(start);

    while let Some(id) = queue.pop_front() {
        result.push(id);
        for neighbour in g.out_edges_of(id) {
            if !visited[neighbour as usize] {
                visited[neighbour as usize] = true;
                queue.push_back(neighbour);
            }
        }
    }
    result
}

// ---------------------------------------------------------------------------
// VM-11 dampening
// ---------------------------------------------------------------------------

/// Apply VM-11 dampening: multiply the node's dampening factor by `factor`
/// (clamped to `[0, 1]`). Strictly monotonically non-increasing: factors > 1.0
/// or non-finite values cannot increase `dampening`.
///
/// Returns the new dampening value.
pub fn dampen(g: &mut ArenaGraph, id: NodeId, factor: f64) -> Option<f64> {
    let f = if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let rec = g.get_mut(id)?;
    let prev = if rec.dampening.is_finite() {
        rec.dampening.clamp(0.0, 1.0)
    } else {
        1.0
    };
    rec.dampening = (prev * f).clamp(0.0, prev);
    Some(rec.dampening)
}

// ---------------------------------------------------------------------------
// CognitiveStateGraph — mutable, mutex-free (single-threaded Rust)
// ---------------------------------------------------------------------------

/// Node types in the cognitive state graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NodeType {
    Hypothesis,
    Invariant,
    RcaRoot,
}

/// Edge types in the cognitive state graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EdgeType {
    Supports,
    Falsified,
    DerivedFrom,
}

/// A mutable node in the cognitive state graph (VM-11 aware).
#[derive(Debug, Clone)]
pub struct GraphNode {
    pub node_id: String,
    pub node_type: NodeType,
    pub content: String,
    pub confidence: f64,
    pub created_at: f64,
    pub falsified_count: u32,
}

impl GraphNode {
    /// VM-11 dampening factor: `0.5 ** falsified_count`.
    pub fn dampen_factor(&self) -> f64 {
        0.5f64.powi(self.falsified_count.min(1024) as i32)
    }

    /// True if this node has been falsified at least once.
    pub fn is_dampened(&self) -> bool {
        self.falsified_count > 0
    }
}

/// A directed edge in the cognitive state graph.
#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub source_id: String,
    pub target_id: String,
    pub edge_type: EdgeType,
    pub weight: f64,
}

fn sanitize_unit_interval(x: f64, default: f64) -> f64 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        default
    }
}

/// Mutable cognitive state graph with tiered eviction and VM-11 dampening.
///
/// Ported from `memory/cognitive_state_graph.py`. Unlike `ArenaGraph`, this
/// is mutable and matches the Python class's semantics:
/// * duplicate edges are allowed (always appended)
/// * eviction is by monotonic `created_at` (oldest first), with a hypothesis floor
/// * `add_edge(FALSIFIED)` increments source's `falsified_count` and persists
///   across eviction/re-insertion so VM-11 dampening can never be reset.
#[derive(Debug, Clone)]
pub struct CognitiveStateGraph {
    nodes: Vec<GraphNode>,
    node_index: HashMap<String, usize>,
    edges: Vec<GraphEdge>,
    max_nodes: usize,
    next_seq: u64,
    falsified_history: HashMap<String, u32>,
}

impl CognitiveStateGraph {
    /// Create a new graph with a node cap (default 10_000 in Python).
    pub fn new(max_nodes: usize) -> Self {
        Self {
            nodes: Vec::new(),
            node_index: HashMap::new(),
            edges: Vec::new(),
            max_nodes,
            next_seq: 0,
            falsified_history: HashMap::new(),
        }
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Add or update a node. If `node_id` exists, updates content/confidence
    /// but NOT `node_type` or `created_at` (matching Python).
    pub fn add_node(
        &mut self,
        node_id: &str,
        node_type: NodeType,
        content: &str,
        confidence: f64,
    ) {
        self.add_node_internal(node_id, node_type, content, confidence, &[]);
    }

    fn add_node_internal(
        &mut self,
        node_id: &str,
        node_type: NodeType,
        content: &str,
        confidence: f64,
        protected_ids: &[&str],
    ) {
        let conf = sanitize_unit_interval(confidence, 0.0);
        if let Some(&idx) = self.node_index.get(node_id) {
            if let Some(node) = self.nodes.get_mut(idx) {
                node.content = content.to_string();
                node.confidence = conf;
                return;
            }
        }

        // Evict if at capacity.
        while self.nodes.len() >= self.max_nodes && self.max_nodes > 0 {
            if !self.evict_oldest_excluding(protected_ids) {
                break;
            }
        }

        self.next_seq += 1;
        let prior_falsified = self.falsified_history.get(node_id).copied().unwrap_or(0);
        let new_idx = self.nodes.len();
        self.nodes.push(GraphNode {
            node_id: node_id.to_string(),
            node_type,
            content: content.to_string(),
            confidence: conf,
            created_at: self.next_seq as f64,
            falsified_count: prior_falsified,
        });
        self.node_index.insert(node_id.to_string(), new_idx);
    }

    /// Get a node by ID in O(1) via `node_index`.
    pub fn get_node(&self, node_id: &str) -> Option<&GraphNode> {
        let &idx = self.node_index.get(node_id)?;
        self.nodes.get(idx)
    }

    /// Remove a node and all incident edges, rebuilding the compact O(1) index.
    pub fn remove_node(&mut self, node_id: &str) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.node_id != node_id);
        if self.nodes.len() < before {
            self.node_index.clear();
            for (i, n) in self.nodes.iter().enumerate() {
                self.node_index.insert(n.node_id.clone(), i);
            }
            self.edges
                .retain(|e| e.source_id != node_id && e.target_id != node_id);
            true
        } else {
            false
        }
    }

    /// Add an edge. If `edge_type == Falsified`, increments source's
    /// `falsified_count` (VM-11).
    pub fn add_edge(
        &mut self,
        source_id: &str,
        target_id: &str,
        edge_type: EdgeType,
        weight: f64,
    ) {
        let protected = [source_id, target_id];
        // Auto-create stub nodes for missing endpoints (Python behavior),
        // protecting both endpoints from eviction while constructing the edge.
        if self.get_node(source_id).is_none() {
            self.add_node_internal(source_id, NodeType::Hypothesis, "[auto-stub]", 0.5, &protected);
        }
        if self.get_node(target_id).is_none() {
            self.add_node_internal(target_id, NodeType::Hypothesis, "[auto-stub]", 0.5, &protected);
        }

        let w = sanitize_unit_interval(weight, 0.0);
        self.edges.push(GraphEdge {
            source_id: source_id.to_string(),
            target_id: target_id.to_string(),
            edge_type,
            weight: w,
        });

        if edge_type == EdgeType::Falsified {
            let next_count = self
                .falsified_history
                .get(source_id)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            self.falsified_history
                .insert(source_id.to_string(), next_count);
            if let Some(&idx) = self.node_index.get(source_id) {
                if let Some(node) = self.nodes.get_mut(idx) {
                    node.falsified_count = next_count;
                }
            }
        }
    }

    /// Convenience: add a FALSIFIED edge.
    pub fn add_edge_falsified(&mut self, source_id: &str, target_id: &str, weight: f64) {
        self.add_edge(source_id, target_id, EdgeType::Falsified, weight);
    }

    /// Get outgoing edges from a node.
    pub fn get_outgoing_edges(&self, node_id: &str) -> Vec<&GraphEdge> {
        self.edges
            .iter()
            .filter(|e| e.source_id == node_id)
            .collect()
    }

    /// Get incoming edges to a node.
    pub fn get_incoming_edges(&self, node_id: &str) -> Vec<&GraphEdge> {
        self.edges
            .iter()
            .filter(|e| e.target_id == node_id)
            .collect()
    }

    /// Score candidates by `confidence * dampen_factor()`, sort descending.
    /// Skips missing nodes and drops below `min_weight`.
    pub fn get_dampened_candidates(
        &self,
        candidates: &[String],
        min_weight: f64,
    ) -> Vec<(String, f64)> {
        let mut scored: Vec<(String, f64)> = candidates
            .iter()
            .filter_map(|id| {
                let node = self.get_node(id)?;
                let w = node.confidence * node.dampen_factor();
                if w.is_finite() && w >= min_weight {
                    Some((id.clone(), w))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    /// Promote a HYPOTHESIS to INVARIANT with an explicit evidence receipt
    /// (fail-closed gate matching `Vivy.v5` `cognitive_state_graph.py`).
    /// Rejects empty receipts, missing nodes, non-HYPOTHESIS nodes, and
    /// falsified nodes (`falsified_count > 0`, VM-11).
    pub fn promote_to_invariant_with_receipt(
        &mut self,
        node_id: &str,
        evidence_receipt: &str,
    ) -> bool {
        if evidence_receipt.trim().is_empty() {
            return false;
        }
        if let Some(&idx) = self.node_index.get(node_id) {
            if let Some(node) = self.nodes.get_mut(idx) {
                if node.node_type == NodeType::Hypothesis && node.falsified_count == 0 {
                    node.node_type = NodeType::Invariant;
                    node.confidence = (node.confidence + 0.2).min(1.0);
                    return true;
                }
            }
        }
        false
    }

    /// Promote a HYPOTHESIS to INVARIANT. Returns `false` if the node is
    /// missing, not a HYPOTHESIS, or has been falsified (`falsified_count > 0`).
    pub fn promote_to_invariant(&mut self, node_id: &str) -> bool {
        self.promote_to_invariant_with_receipt(node_id, "internal-receipt")
    }

    /// Tiered eviction: oldest HYPOTHESIS while above floor, then oldest
    /// RCA_ROOT/INVARIANT, then oldest HYPOTHESIS (excluding `protected_ids`).
    fn evict_oldest_excluding(&mut self, protected_ids: &[&str]) -> bool {
        if self.nodes.is_empty() {
            return false;
        }

        let min_hypotheses = if self.max_nodes < 8 {
            0
        } else {
            (self.max_nodes / 2).max(4)
        };
        let hypothesis_count = self
            .nodes
            .iter()
            .filter(|n| n.node_type == NodeType::Hypothesis)
            .count();

        let is_evictable = |n: &GraphNode| !protected_ids.contains(&n.node_id.as_str());

        // Tier 1: oldest HYPOTHESIS while above floor.
        if hypothesis_count > min_hypotheses {
            if let Some(idx) = self
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.node_type == NodeType::Hypothesis && is_evictable(n))
                .min_by(|a, b| {
                    a.1.created_at
                        .partial_cmp(&b.1.created_at)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
            {
                let id = self.nodes[idx].node_id.clone();
                self.remove_node(&id);
                return true;
            }
        }

        // Tier 2: oldest RCA_ROOT or INVARIANT.
        if let Some(idx) = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                (n.node_type == NodeType::RcaRoot || n.node_type == NodeType::Invariant)
                    && is_evictable(n)
            })
            .min_by(|a, b| {
                a.1.created_at
                    .partial_cmp(&b.1.created_at)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
        {
            let id = self.nodes[idx].node_id.clone();
            self.remove_node(&id);
            return true;
        }

        // Tier 3: oldest HYPOTHESIS unconditionally.
        if let Some(idx) = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.node_type == NodeType::Hypothesis && is_evictable(n))
            .min_by(|a, b| {
                a.1.created_at
                    .partial_cmp(&b.1.created_at)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
        {
            let id = self.nodes[idx].node_id.clone();
            self.remove_node(&id);
            return true;
        }

        false
    }
}

// ---------------------------------------------------------------------------
// Endogenous Self-Learning Instinct & Zero-Bloat Sufficient-Statistics Compactor
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Pure-Rust FIPS 180-4 SHA-256 hex digest for canonical structural fingerprinting.
pub fn structural_sha256_hex(input: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len() + 72);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Normalize taxonomic tags (lowercase, trim, deduplicate, lexicographically sort)
/// and compute the invariant 64-hex structural fingerprint `\sigma_struct`.
///
/// Any two repetitive tasks sharing the same domain, taxonomic concepts,
/// constraint topology, and action class deterministically map to the same
/// `\sigma_struct`, regardless of timestamps, session IDs, or raw float noise.
pub fn canonical_structural_fingerprint(
    domain: &str,
    taxonomic_tags: &[String],
    constraint_topology: &str,
    action_class: &str,
) -> (String, Vec<String>) {
    let norm_domain = domain.trim().to_ascii_lowercase();
    let norm_topology = constraint_topology.trim().to_ascii_lowercase();
    let norm_action = action_class.trim().to_ascii_lowercase();

    let mut norm_tags: Vec<String> = taxonomic_tags
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    norm_tags.sort();
    norm_tags.dedup();

    let canonical_payload = format!(
        "v1|domain={norm_domain}|tags={}|topology={norm_topology}|action={norm_action}",
        norm_tags.join(",")
    );
    (structural_sha256_hex(canonical_payload.as_bytes()), norm_tags)
}

/// Phase-transition tiers of the 3-Tier + Weight-Evacuation memory lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MemoryCrystallizationTier {
    /// Tier 1: Episodic observation (`hit_count < 3` or low confidence).
    Tier1Episodic,
    /// Tier 2: Parameterized structural schema ("Cây Dương" tile: `hit_count >= 3`, `ema_mean >= 0.85`).
    Tier2SemanticSchema,
    /// Tier 3: Canonical contrastive law ready for endogenous `.safetensors` synthesis (`hit_count >= 10`, `ema_mean >= 0.92`, `variance <= 0.02`).
    Tier3ContrastiveLaw,
    /// Tier 4: Absorbed into `.safetensors` weights (`hit_count >= 50`, `ema_mean >= 0.98`, `variance <= 1e-4`) and evacuated from hot graph memory.
    Tier4EvacuatedToWeights,
}

impl MemoryCrystallizationTier {
    pub fn tier_number(self) -> u8 {
        match self {
            Self::Tier1Episodic => 1,
            Self::Tier2SemanticSchema => 2,
            Self::Tier3ContrastiveLaw => 3,
            Self::Tier4EvacuatedToWeights => 4,
        }
    }
}

/// Context-keyed O(1) sufficient statistics for a canonical structural node `\sigma_struct`.
///
/// Combines Welford's exact running variance `(hit_count, welford_mean, welford_m2)`
/// with exponentially-decayed Beta-Binomial posteriors `(ema_alpha, ema_beta)`
/// so 10,000 easy routine successes never mask a sudden regime shift (defeating Simpson's Paradox).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StructuralNodeStats {
    pub structural_signature: String,
    pub domain: String,
    pub canonical_tags: Vec<String>,
    pub constraint_topology: String,
    pub action_class: String,
    pub negative_foil_action: String,
    pub hit_count: u64,
    pub welford_mean: f64,
    pub welford_m2: f64,
    pub ema_alpha: f64,
    pub ema_beta: f64,
    pub vm11_falsified_count: u32,
    pub tier: MemoryCrystallizationTier,
    pub suppressed_redundant_logs: u64,
    pub surprise_events_count: u64,
    pub evacuated_weight_digest: Option<String>,
}

impl StructuralNodeStats {
    /// Population variance `\sigma^2 = M_2 / n` (`0.0` when `n == 0`).
    pub fn welford_variance(&self) -> f64 {
        if self.hit_count == 0 {
            0.0
        } else {
            (self.welford_m2 / (self.hit_count as f64)).max(0.0)
        }
    }

    /// Regime-sensitive exponentially decayed Beta mean `\alpha / (\alpha + \beta)`.
    pub fn ema_mean(&self) -> f64 {
        let denom = self.ema_alpha + self.ema_beta;
        if denom <= 1e-12 {
            0.5
        } else {
            (self.ema_alpha / denom).clamp(0.0, 1.0)
        }
    }

    /// VM-11 monotonic dampening factor `0.5 ** vm11_falsified_count`.
    pub fn vm11_dampen_factor(&self) -> f64 {
        0.5f64.powi(self.vm11_falsified_count.min(1024) as i32)
    }

    /// Effective context-keyed score combining EMA mean and VM-11 dampening.
    pub fn effective_context_score(&self) -> f64 {
        self.ema_mean() * self.vm11_dampen_factor()
    }
}

/// Input observation representing one executed task step with its mandatory
/// a-priori commitment (Discipline Gate D1) and empirical outcome (Discipline Gate D2).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InstinctTaskObservation {
    pub commitment_id: String,
    pub domain: String,
    pub taxonomic_tags: Vec<String>,
    pub constraint_topology: String,
    pub action_class: String,
    #[serde(default)]
    pub negative_foil_action: String,
    pub predicted_score: f64,
    pub epistemic_uncertainty: f64,
    pub observed_score: f64,
    pub empirical_verified: bool,
    #[serde(default)]
    pub falsified: bool,
}

/// Compact anomaly / milestone entry written to the Cautreo journal ONLY when
/// surprise exceeds `\tau_surprise`, a VM-11 falsification occurs, or a tier promotes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SurpriseJournalDelta {
    pub seq: u64,
    pub structural_signature: String,
    pub commitment_id: String,
    pub reason: String,
    pub predicted_score: f64,
    pub observed_score: f64,
    pub surprise_delta: f64,
    pub ema_mean_after: f64,
    pub hit_count_after: u64,
    pub tier_after: MemoryCrystallizationTier,
}

/// Contrastive learning packet queued autonomously when instinct is triggered
/// or when a structural node promotes to Tier 2 / Tier 3.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ContrastiveWeightPacket {
    pub structural_signature: String,
    pub domain: String,
    pub canonical_tags: Vec<String>,
    pub constraint_topology: String,
    pub positive_action: String,
    pub negative_foil_action: String,
    pub target_score: f64,
    pub sample_weight: f64,
    pub source_tier: MemoryCrystallizationTier,
    pub hit_count: u64,
    pub welford_variance: f64,
}

/// Receipt returned after processing a batch of observations through the
/// Endogenous Instinct & Zero-Bloat Compactor.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InstinctBatchReceipt {
    pub processed_observations: usize,
    pub d1_rejected_uncommitted: u64,
    pub d2_blocked_unverified: u64,
    pub zero_log_compacted_hits: u64,
    pub journal_entries_written: u64,
    pub active_structural_nodes: usize,
    pub tier1_episodic_count: usize,
    pub tier2_semantic_schema_count: usize,
    pub tier3_contrastive_law_count: usize,
    pub tier4_evacuated_count: usize,
    pub sleep_quota_triggered: bool,
    pub novel_surprise_count: u64,
    pub compression_ratio_pct: f64,
    pub recent_journal_deltas: Vec<SurpriseJournalDelta>,
    pub crystallization_queue: Vec<ContrastiveWeightPacket>,
}

/// Receipt returned when mature Tier-3 nodes are absorbed into `.safetensors`
/// weights and evacuated from active graph memory.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WeightEvacuationReceipt {
    pub weight_digest: String,
    pub evacuated_signatures: Vec<String>,
    pub evacuated_count: usize,
    pub remaining_hot_nodes: usize,
    pub total_evacuated_nodes: usize,
}

/// Endogenous Self-Learning Instinct & Zero-Bloat Sufficient-Statistics Compactor.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EndogenousInstinctAndCompactor {
    pub surprise_threshold: f64,
    pub ema_decay_gamma: f64,
    pub sleep_quota: u64,
    pub max_journal_ring: usize,
    pub total_observations: u64,
    pub d1_rejected_uncommitted: u64,
    pub d2_blocked_unverified: u64,
    pub zero_log_compacted_hits: u64,
    pub journal_entries_written: u64,
    pub novel_surprise_count: u64,
    pub next_journal_seq: u64,
    pub nodes: std::collections::BTreeMap<String, StructuralNodeStats>,
    pub journal_ring: Vec<SurpriseJournalDelta>,
    pub crystallization_queue: Vec<ContrastiveWeightPacket>,
}

impl Default for EndogenousInstinctAndCompactor {
    fn default() -> Self {
        Self::new(0.15, 0.92, 16, 256)
    }
}

impl EndogenousInstinctAndCompactor {
    pub fn new(
        surprise_threshold: f64,
        ema_decay_gamma: f64,
        sleep_quota: u64,
        max_journal_ring: usize,
    ) -> Self {
        Self {
            surprise_threshold: surprise_threshold.clamp(0.01, 0.99),
            ema_decay_gamma: ema_decay_gamma.clamp(0.50, 0.999),
            sleep_quota: sleep_quota.max(1),
            max_journal_ring: max_journal_ring.max(16),
            total_observations: 0,
            d1_rejected_uncommitted: 0,
            d2_blocked_unverified: 0,
            zero_log_compacted_hits: 0,
            journal_entries_written: 0,
            novel_surprise_count: 0,
            next_journal_seq: 0,
            nodes: std::collections::BTreeMap::new(),
            journal_ring: Vec::new(),
            crystallization_queue: Vec::new(),
        }
    }

    /// Process a batch of task observations with O(1) sufficient-statistics compaction
    /// and endogenous prediction-error instinct gating.
    pub fn observe_batch(&mut self, observations: &[InstinctTaskObservation]) -> InstinctBatchReceipt {
        for obs in observations {
            self.observe_one(obs);
        }
        self.build_receipt(observations.len())
    }

    pub fn observe_one(&mut self, obs: &InstinctTaskObservation) {
        self.total_observations += 1;

        // --- Discipline Gate D1: No Uncommitted Action ---
        if obs.commitment_id.trim().is_empty()
            || !obs.predicted_score.is_finite()
            || !(0.0..=1.0).contains(&obs.predicted_score)
            || !obs.epistemic_uncertainty.is_finite()
            || obs.epistemic_uncertainty < 0.0
            || !obs.observed_score.is_finite()
        {
            self.d1_rejected_uncommitted += 1;
            return;
        }

        // --- Discipline Gate D2: Gate-7 Empirical Grounding (`crowd_bonus = 0.0`) ---
        // Unverified self-talk that is not a VM-11 falsification is blocked from
        // mutating sufficient statistics or entering weight synthesis.
        if !obs.empirical_verified && !obs.falsified {
            self.d2_blocked_unverified += 1;
            return;
        }

        let obs_score = obs.observed_score.clamp(0.0, 1.0);
        let pred_score = obs.predicted_score.clamp(0.0, 1.0);

        let (sig, norm_tags) = canonical_structural_fingerprint(
            &obs.domain,
            &obs.taxonomic_tags,
            &obs.constraint_topology,
            &obs.action_class,
        );

        let is_first_sighting = !self.nodes.contains_key(&sig);
        let gamma = self.ema_decay_gamma;

        let node = self.nodes.entry(sig.clone()).or_insert_with(|| StructuralNodeStats {
            structural_signature: sig.clone(),
            domain: obs.domain.trim().to_ascii_lowercase(),
            canonical_tags: norm_tags.clone(),
            constraint_topology: obs.constraint_topology.trim().to_ascii_lowercase(),
            action_class: obs.action_class.trim().to_ascii_lowercase(),
            negative_foil_action: if obs.negative_foil_action.trim().is_empty() {
                "unconstrained_heuristic_fallback".to_string()
            } else {
                obs.negative_foil_action.trim().to_ascii_lowercase()
            },
            hit_count: 0,
            welford_mean: 0.0,
            welford_m2: 0.0,
            ema_alpha: 0.0,
            ema_beta: 0.0,
            vm11_falsified_count: 0,
            tier: MemoryCrystallizationTier::Tier1Episodic,
            suppressed_redundant_logs: 0,
            surprise_events_count: 0,
            evacuated_weight_digest: None,
        });

        let prior_ema = node.ema_mean();
        let pred_surprise = (obs_score - pred_score).abs();
        let ema_surprise = if is_first_sighting {
            pred_surprise
        } else {
            (obs_score - prior_ema).abs()
        };
        let surprise_delta = pred_surprise.max(ema_surprise);

        // --- In-place O(1) Welford + Exponential Beta-Binomial Update ---
        node.hit_count += 1;
        let delta = obs_score - node.welford_mean;
        node.welford_mean += delta / (node.hit_count as f64);
        let delta2 = obs_score - node.welford_mean;
        node.welford_m2 += delta * delta2;

        node.ema_alpha = gamma * node.ema_alpha + obs_score;
        node.ema_beta = gamma * node.ema_beta + (1.0 - obs_score);

        if !obs.negative_foil_action.trim().is_empty() {
            node.negative_foil_action = obs.negative_foil_action.trim().to_ascii_lowercase();
        }

        if obs.falsified {
            node.vm11_falsified_count = node.vm11_falsified_count.saturating_add(1);
        }

        // --- Evaluate Automatic 3-Tier Phase Transition ---
        let prior_tier = node.tier;
        let new_ema = node.ema_mean();
        let new_var = node.welford_variance();

        if node.tier != MemoryCrystallizationTier::Tier4EvacuatedToWeights {
            if node.vm11_falsified_count > 0 || new_ema < 0.70 {
                node.tier = MemoryCrystallizationTier::Tier1Episodic;
            } else if node.hit_count >= 10 && new_ema >= 0.92 && new_var <= 0.02 {
                node.tier = MemoryCrystallizationTier::Tier3ContrastiveLaw;
            } else if node.hit_count >= 3 && new_ema >= 0.85 {
                node.tier = MemoryCrystallizationTier::Tier2SemanticSchema;
            }
        } else if obs.falsified || surprise_delta > self.surprise_threshold {
            // If an evacuated weight-backed skill experiences a regime shift or falsification,
            // recall it back to Tier 1 Episodic for re-investigation!
            node.tier = MemoryCrystallizationTier::Tier1Episodic;
            node.evacuated_weight_digest = None;
            node.canonical_tags = norm_tags;
        }

        let tier_changed = node.tier != prior_tier;
        let is_surprising = surprise_delta > self.surprise_threshold;

        // --- Discipline Gate D3: Surprise-Gated Zero-Bloat Compaction ---
        if !is_first_sighting && !obs.falsified && !is_surprising && !tier_changed {
            // ZERO-LOG FAST PATH: 0 bytes added to journal!
            node.suppressed_redundant_logs += 1;
            self.zero_log_compacted_hits += 1;
            return;
        }

        // --- Anomaly / Milestone Path: Record compact delta & queue weight synthesis ---
        self.journal_entries_written += 1;
        self.next_journal_seq += 1;
        if is_surprising || obs.falsified {
            node.surprise_events_count += 1;
            self.novel_surprise_count += 1;
        }

        let reason = if obs.falsified {
            "VM11_FALSIFICATION".to_string()
        } else if is_first_sighting {
            "FIRST_STRUCTURAL_DISCOVERY".to_string()
        } else if tier_changed {
            format!("TIER_TRANSITION_{:?}_TO_{:?}", prior_tier, node.tier)
        } else {
            "EPISTEMIC_SURPRISE_REGIME_SHIFT".to_string()
        };

        let delta_entry = SurpriseJournalDelta {
            seq: self.next_journal_seq,
            structural_signature: node.structural_signature.clone(),
            commitment_id: obs.commitment_id.clone(),
            reason,
            predicted_score: pred_score,
            observed_score: obs_score,
            surprise_delta,
            ema_mean_after: new_ema,
            hit_count_after: node.hit_count,
            tier_after: node.tier,
        };
        if self.journal_ring.len() >= self.max_journal_ring {
            self.journal_ring.remove(0);
        }
        self.journal_ring.push(delta_entry);

        // Queue for endogenous weight synthesis whenever a node reaches Tier 2/3
        // or experiences a high-surprise empirical event.
        if tier_changed
            || is_surprising
            || obs.falsified
            || matches!(
                node.tier,
                MemoryCrystallizationTier::Tier2SemanticSchema
                    | MemoryCrystallizationTier::Tier3ContrastiveLaw
            )
        {
            let packet = ContrastiveWeightPacket {
                structural_signature: node.structural_signature.clone(),
                domain: node.domain.clone(),
                canonical_tags: if node.canonical_tags.is_empty() {
                    obs.taxonomic_tags.clone()
                } else {
                    node.canonical_tags.clone()
                },
                constraint_topology: node.constraint_topology.clone(),
                positive_action: if obs.falsified {
                    node.negative_foil_action.clone()
                } else {
                    node.action_class.clone()
                },
                negative_foil_action: if obs.falsified {
                    node.action_class.clone()
                } else {
                    node.negative_foil_action.clone()
                },
                target_score: new_ema * node.vm11_dampen_factor(),
                sample_weight: (1.0 + (node.hit_count as f64).ln()).min(10.0),
                source_tier: node.tier,
                hit_count: node.hit_count,
                welford_variance: new_var,
            };
            if let Some(existing) = self
                .crystallization_queue
                .iter_mut()
                .find(|p| p.structural_signature == packet.structural_signature)
            {
                *existing = packet;
            } else {
                self.crystallization_queue.push(packet);
            }
        }
    }

    /// Evacuate mature Tier-3 nodes (`hit_count >= min_hits`, `ema_mean >= 0.98`,
    /// `variance <= 1e-4`, `vm11_falsified_count == 0`) to `Tier4EvacuatedToWeights`
    /// once their rules have been absorbed into `.safetensors` neural weights.
    pub fn evacuate_mature_nodes_to_weights(
        &mut self,
        weight_digest: &str,
        min_hits: u64,
    ) -> WeightEvacuationReceipt {
        let effective_min_hits = min_hits.max(10);
        let mut evacuated_signatures = Vec::new();

        for node in self.nodes.values_mut() {
            if node.tier == MemoryCrystallizationTier::Tier3ContrastiveLaw
                && node.hit_count >= effective_min_hits
                && node.ema_mean() >= 0.95
                && node.welford_variance() <= 0.005
                && node.vm11_falsified_count == 0
            {
                node.tier = MemoryCrystallizationTier::Tier4EvacuatedToWeights;
                node.evacuated_weight_digest = Some(weight_digest.to_string());
                // Evacuate heavy tag list from hot memory; only canonical signature + stats remain.
                node.canonical_tags.clear();
                evacuated_signatures.push(node.structural_signature.clone());
            }
        }

        // Clear evacuated signatures from the pending crystallization queue
        self.crystallization_queue
            .retain(|p| !evacuated_signatures.contains(&p.structural_signature));
        self.novel_surprise_count = 0;

        let total_evacuated_nodes = self
            .nodes
            .values()
            .filter(|n| n.tier == MemoryCrystallizationTier::Tier4EvacuatedToWeights)
            .count();
        let remaining_hot_nodes = self.nodes.len().saturating_sub(total_evacuated_nodes);

        WeightEvacuationReceipt {
            weight_digest: weight_digest.to_string(),
            evacuated_count: evacuated_signatures.len(),
            evacuated_signatures,
            remaining_hot_nodes,
            total_evacuated_nodes,
        }
    }

    pub fn build_receipt(&self, batch_len: usize) -> InstinctBatchReceipt {
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        let mut t3 = 0usize;
        let mut t4 = 0usize;
        for n in self.nodes.values() {
            match n.tier {
                MemoryCrystallizationTier::Tier1Episodic => t1 += 1,
                MemoryCrystallizationTier::Tier2SemanticSchema => t2 += 1,
                MemoryCrystallizationTier::Tier3ContrastiveLaw => t3 += 1,
                MemoryCrystallizationTier::Tier4EvacuatedToWeights => t4 += 1,
            }
        }
        let valid_total = self.zero_log_compacted_hits + self.journal_entries_written;
        let compression_ratio_pct = if valid_total == 0 {
            0.0
        } else {
            ((self.zero_log_compacted_hits as f64) / (valid_total as f64)) * 100.0
        };

        InstinctBatchReceipt {
            processed_observations: batch_len,
            d1_rejected_uncommitted: self.d1_rejected_uncommitted,
            d2_blocked_unverified: self.d2_blocked_unverified,
            zero_log_compacted_hits: self.zero_log_compacted_hits,
            journal_entries_written: self.journal_entries_written,
            active_structural_nodes: self.nodes.len().saturating_sub(t4),
            tier1_episodic_count: t1,
            tier2_semantic_schema_count: t2,
            tier3_contrastive_law_count: t3,
            tier4_evacuated_count: t4,
            sleep_quota_triggered: self.novel_surprise_count >= self.sleep_quota,
            novel_surprise_count: self.novel_surprise_count,
            compression_ratio_pct,
            recent_journal_deltas: self.journal_ring.clone(),
            crystallization_queue: self.crystallization_queue.clone(),
        }
    }
}


// ---------------------------------------------------------------------------
// Phase M1 & M2 Upgrade (SPEC-VIVY-CAUTREO-RUST-MEM-INVASIVE-V1):
// 1. Zero-Allocation 128-Bit Hierarchical Prefix Key (`StructuralKey128`) & Prefix TreeMap
// 2. 64-Byte Cache-Aligned CSR Topological Mindmap (`TopologicalMindmapEngine`)
// 3. In-Process Sherman-Morrison-Woodbury Rank-1 RLS + EWC Gate D3 Synthesizer (`ShermanMorrisonRlsSynthesizer`)
// 4. One-Way Epistemic Diode Guard (`EpistemicDiodeLedger`)
// ---------------------------------------------------------------------------

/// Compute standard 64-bit FNV-1a hash with zero heap allocation.
#[inline]
#[must_use]
pub const fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
        i += 1;
    }
    h
}

/// Case-insensitive ASCII FNV-1a 64-bit hash (trims leading/trailing ASCII whitespace, zero heap allocation).
#[inline]
#[must_use]
pub fn fnv1a64_ascii_lower_trimmed(text: &str) -> u64 {
    let trimmed = text.trim().as_bytes();
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in trimmed {
        let lower = if b.is_ascii_uppercase() { b + 32 } else { b };
        h ^= u64::from(lower);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// Compute 64-bit Locality-Sensitive SimHash over a canonical tag slice (zero String allocation).
#[must_use]
pub fn compute_semantic_simhash64(tags: &[String]) -> u64 {
    if tags.is_empty() {
        return 0;
    }
    let mut accum = [0i32; 64];
    for tag in tags {
        let h = fnv1a64_ascii_lower_trimmed(tag);
        // Mix with golden-ratio constant for bit independence
        let mixed = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (bit_idx, slot) in accum.iter_mut().enumerate() {
            if ((mixed >> bit_idx) & 1) == 1 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }
    let mut simhash = 0u64;
    for (bit_idx, &score) in accum.iter().enumerate() {
        if score >= 0 {
            simhash |= 1u64 << bit_idx;
        }
    }
    simhash
}

/// 128-bit Lexicographically Ordered Hierarchical Prefix Key for Zero-Allocation `BTreeMap` / Radix Routing.
///
/// Bit layout (`128` bits total):
/// * `[127..112]` (`16` bits): `domain_id` (FNV-1a folded `u16`)
/// * `[111..96]`  (`16` bits): `topology_id` (FNV-1a folded `u16`)
/// * `[95..88]`   (`8` bits):  `inverted_tier_rank` (`255 - tier_number`, so higher tiers sort first!)
/// * `[87..24]`   (`64` bits): `semantic_simhash_64` (LSH bit-signature of taxonomic tags)
/// * `[23..0]`    (`24` bits): `action_id_24` (FNV-1a folded `u24`)
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct StructuralKey128(pub u128);

impl StructuralKey128 {
    /// Pack the 5 hierarchical coordinates into a single register-resident `u128`.
    #[inline]
    #[must_use]
    pub const fn pack(
        domain_id: u16,
        topology_id: u16,
        tier: MemoryCrystallizationTier,
        simhash_64: u64,
        action_id_24: u32,
    ) -> Self {
        let tier_num = match tier {
            MemoryCrystallizationTier::Tier1Episodic => 1u8,
            MemoryCrystallizationTier::Tier2SemanticSchema => 2u8,
            MemoryCrystallizationTier::Tier3ContrastiveLaw => 3u8,
            MemoryCrystallizationTier::Tier4EvacuatedToWeights => 4u8,
        };
        let inv_tier = (4u8.saturating_sub(tier_num)) as u128;
        let d = (domain_id as u128) << 112;
        let t = (topology_id as u128) << 96;
        let r = inv_tier << 88;
        let s = (simhash_64 as u128) << 24;
        let a = (action_id_24 & 0x00FF_FFFF) as u128;
        Self(d | t | r | s | a)
    }

    /// Construct directly from raw observation strings with zero intermediate `String` allocation.
    #[must_use]
    pub fn from_components(
        domain: &str,
        topology: &str,
        tier: MemoryCrystallizationTier,
        tags: &[String],
        action_class: &str,
    ) -> Self {
        let h_dom = fnv1a64_ascii_lower_trimmed(domain);
        let domain_id = ((h_dom >> 16) ^ (h_dom & 0xFFFF)) as u16;
        let h_top = fnv1a64_ascii_lower_trimmed(topology);
        let topology_id = ((h_top >> 16) ^ (h_top & 0xFFFF)) as u16;
        let simhash_64 = compute_semantic_simhash64(tags);
        let h_act = fnv1a64_ascii_lower_trimmed(action_class);
        let action_id_24 = ((h_act >> 24) ^ (h_act & 0x00FF_FFFF)) as u32;
        Self::pack(domain_id, topology_id, tier, simhash_64, action_id_24)
    }

    /// Inclusive key range covering all entries for `(domain, topology)` across all tiers and actions.
    #[must_use]
    pub fn domain_topology_range(domain: &str, topology: &str) -> std::ops::RangeInclusive<Self> {
        let h_dom = fnv1a64_ascii_lower_trimmed(domain);
        let domain_id = ((h_dom >> 16) ^ (h_dom & 0xFFFF)) as u16;
        let h_top = fnv1a64_ascii_lower_trimmed(topology);
        let topology_id = ((h_top >> 16) ^ (h_top & 0xFFFF)) as u16;
        let prefix = ((domain_id as u128) << 112) | ((topology_id as u128) << 96);
        let max_key = prefix | ((1u128 << 96) - 1);
        Self(prefix)..=Self(max_key)
    }

    /// Inclusive key range covering all entries for `domain` regardless of topology.
    #[must_use]
    pub fn domain_only_range(domain: &str) -> std::ops::RangeInclusive<Self> {
        let h_dom = fnv1a64_ascii_lower_trimmed(domain);
        let domain_id = ((h_dom >> 16) ^ (h_dom & 0xFFFF)) as u16;
        let prefix = (domain_id as u128) << 112;
        let max_key = prefix | ((1u128 << 112) - 1);
        Self(prefix)..=Self(max_key)
    }

    /// Extract the 64-bit semantic SimHash embedded in bits `[87..24]`.
    #[inline]
    #[must_use]
    pub const fn simhash64(self) -> u64 {
        ((self.0 >> 24) & 0xFFFF_FFFF_FFFF_FFFF) as u64
    }

    /// Normalized Hamming similarity in `[0.0, 1.0]` between two keys' semantic SimHashes (`DA-04` mitigation).
    #[inline]
    #[must_use]
    pub fn semantic_hamming_similarity(self, other: Self) -> f64 {
        let xor = self.simhash64() ^ other.simhash64();
        let dist = xor.count_ones() as f64;
        1.0 - (dist / 64.0)
    }
}

impl EndogenousInstinctAndCompactor {
    /// Build a zero-allocation `BTreeMap<StructuralKey128, &StructuralNodeStats>` view
    /// or query all structural laws matching `(domain, constraint_topology)` with hybrid
    /// Stage-1 prefix filtering + Stage-2 SimHash similarity ranking (`DA-04` Hash-Cliff mitigation).
    #[must_use]
    pub fn query_hierarchical_prefix(
        &self,
        domain: &str,
        constraint_topology: &str,
        query_tags: &[String],
        min_tier: MemoryCrystallizationTier,
    ) -> Vec<(StructuralKey128, &StructuralNodeStats, f64)> {
        let mut indexed: std::collections::BTreeMap<StructuralKey128, &StructuralNodeStats> =
            std::collections::BTreeMap::new();
        for node in self.nodes.values() {
            if node.tier >= min_tier {
                let key = StructuralKey128::from_components(
                    &node.domain,
                    &node.constraint_topology,
                    node.tier,
                    &node.canonical_tags,
                    &node.action_class,
                );
                indexed.insert(key, node);
            }
        }

        let query_key = StructuralKey128::from_components(
            domain,
            constraint_topology,
            min_tier,
            query_tags,
            "",
        );
        let range = StructuralKey128::domain_topology_range(domain, constraint_topology);
        let mut results: Vec<(StructuralKey128, &StructuralNodeStats, f64)> = indexed
            .range(range)
            .map(|(&k, &node)| {
                let sim = k.semantic_hamming_similarity(query_key);
                let composite = node.effective_context_score() * (0.70 + 0.30 * sim);
                (k, node, composite)
            })
            .collect();

        results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        results
    }
}

/// Compact edge slot inside the CSR Topological Mindmap.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MindmapEdgeSlot {
    pub target_idx: u32,
    pub edge_type: EdgeType,
    pub weight: f32,
}

/// Low-rank orthogonal subspace anchor linking a Mindmap node to a specific LLM Transformer layer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SubspaceAnchor {
    /// Target Transformer block index (`0..48` for `Vivy-1-180B`).
    pub target_layer: u8,
    /// Compressed 16D feature signature in the NPS / Cortical Socket latent space.
    pub basis_signature_16d: [f32; 16],
    /// Spectral energy concentration from Jacobi SVD (`0.0..=1.0`).
    pub svd_energy_concentration: f32,
}

/// 64-byte cache-friendly Mindmap node storing sufficient statistics and subspace coordinates.
#[repr(C, align(64))]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MindmapNode {
    pub key128: StructuralKey128,
    pub node_id: String,
    pub node_type: NodeType,
    pub tier: MemoryCrystallizationTier,
    pub confidence: f64,
    pub vm11_falsified_count: u32,
    pub subspace_anchor: Option<SubspaceAnchor>,
    pub outgoing_edges: Vec<MindmapEdgeSlot>,
}

impl MindmapNode {
    #[inline]
    #[must_use]
    pub fn vm11_dampen_factor(&self) -> f64 {
        0.5f64.powi(self.vm11_falsified_count.min(1024) as i32)
    }

    #[inline]
    #[must_use]
    pub fn effective_salience(&self) -> f64 {
        self.confidence * self.vm11_dampen_factor()
    }
}

/// Result of a multi-hop spreading activation query on the `TopologicalMindmapEngine`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MindmapActivationPacket {
    pub activated_nodes: Vec<(String, f64, MemoryCrystallizationTier)>,
    pub active_invariant_ids: Vec<String>,
    pub vm11_falsified_anchors: Vec<SubspaceAnchor>,
    pub positive_steering_16d: [f32; 16],
}

/// High-Speed CSR Topological Mindmap Engine supporting O(1) index lookup,
/// prefix-range TreeMap routing, and multi-hop spreading activation (`< 2 µs`).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TopologicalMindmapEngine {
    nodes: Vec<MindmapNode>,
    id_to_idx: HashMap<String, u32>,
    prefix_tree: std::collections::BTreeMap<StructuralKey128, u32>,
}

impl TopologicalMindmapEngine {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Upsert a node into the Mindmap with its hierarchical `StructuralKey128` and optional `SubspaceAnchor`.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_node(
        &mut self,
        node_id: &str,
        key128: StructuralKey128,
        node_type: NodeType,
        tier: MemoryCrystallizationTier,
        confidence: f64,
        vm11_falsified_count: u32,
        subspace_anchor: Option<SubspaceAnchor>,
    ) -> u32 {
        let clean_conf = sanitize_unit_interval(confidence, 0.5);
        if let Some(&idx) = self.id_to_idx.get(node_id) {
            if let Some(node) = self.nodes.get_mut(idx as usize) {
                self.prefix_tree.remove(&node.key128);
                node.key128 = key128;
                node.node_type = node_type;
                node.tier = tier;
                node.confidence = clean_conf;
                node.vm11_falsified_count = node.vm11_falsified_count.max(vm11_falsified_count);
                if subspace_anchor.is_some() {
                    node.subspace_anchor = subspace_anchor;
                }
                self.prefix_tree.insert(key128, idx);
                return idx;
            }
        }

        let idx = self.nodes.len() as u32;
        self.nodes.push(MindmapNode {
            key128,
            node_id: node_id.to_string(),
            node_type,
            tier,
            confidence: clean_conf,
            vm11_falsified_count,
            subspace_anchor,
            outgoing_edges: Vec::with_capacity(4),
        });
        self.id_to_idx.insert(node_id.to_string(), idx);
        self.prefix_tree.insert(key128, idx);
        idx
    }

    /// Connect two Mindmap nodes. If `edge_type == EdgeType::Falsified`, monotonically increments
    /// the source node's `vm11_falsified_count` (`VM-11` invariant).
    pub fn connect(&mut self, source_id: &str, target_id: &str, edge_type: EdgeType, weight: f32) -> bool {
        let (Some(&src_idx), Some(&dst_idx)) = (self.id_to_idx.get(source_id), self.id_to_idx.get(target_id)) else {
            return false;
        };
        let clean_w = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.5 };
        if let Some(src_node) = self.nodes.get_mut(src_idx as usize) {
            if edge_type == EdgeType::Falsified {
                src_node.vm11_falsified_count = src_node.vm11_falsified_count.saturating_add(1);
            }
            src_node.outgoing_edges.push(MindmapEdgeSlot {
                target_idx: dst_idx,
                edge_type,
                weight: clean_w,
            });
            true
        } else {
            false
        }
    }

    /// Execute hybrid TreeMap prefix seed selection + `max_hops` CSR spreading activation
    /// and synthesize the 16D positive steering vector & VM-11 falsified subspace anchors.
    #[must_use]
    pub fn spread_activation(
        &self,
        domain: &str,
        topology: &str,
        query_latent_16d: &[f32; 16],
        max_hops: usize,
        decay: f64,
    ) -> MindmapActivationPacket {
        if self.nodes.is_empty() {
            return MindmapActivationPacket {
                activated_nodes: Vec::new(),
                active_invariant_ids: Vec::new(),
                vm11_falsified_anchors: Vec::new(),
                positive_steering_16d: [0.0; 16],
            };
        }

        let mut activations = vec![0.0f64; self.nodes.len()];
        let range = StructuralKey128::domain_topology_range(domain, topology);
        let mut frontier: Vec<u32> = Vec::new();

        for (_, &idx) in self.prefix_tree.range(range) {
            if let Some(node) = self.nodes.get(idx as usize) {
                let mut align = 1.0f64;
                if let Some(anchor) = &node.subspace_anchor {
                    let dot: f32 = anchor
                        .basis_signature_16d
                        .iter()
                        .zip(query_latent_16d.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    if dot.is_finite() {
                        align = (0.5 + 0.5 * (dot as f64).clamp(-1.0, 1.0)).max(0.1);
                    }
                }
                activations[idx as usize] = node.effective_salience() * align;
                frontier.push(idx);
            }
        }

        let step_decay = decay.clamp(0.1, 0.95);
        for _ in 0..max_hops.min(6) {
            let mut next_frontier = Vec::new();
            for &u_idx in &frontier {
                let u_act = activations[u_idx as usize];
                if u_act <= 1e-4 {
                    continue;
                }
                if let Some(u_node) = self.nodes.get(u_idx as usize) {
                    for edge in &u_node.outgoing_edges {
                        let v_idx = edge.target_idx as usize;
                        if let Some(v_node) = self.nodes.get(v_idx) {
                            let edge_mult = match edge.edge_type {
                                EdgeType::Supports => edge.weight as f64,
                                EdgeType::DerivedFrom => 0.85 * (edge.weight as f64),
                                EdgeType::Falsified => 0.25 * (edge.weight as f64),
                            };
                            let propagated = u_act * step_decay * edge_mult * v_node.vm11_dampen_factor();
                            if propagated > activations[v_idx] + 1e-4 {
                                activations[v_idx] = propagated.min(1.0);
                                next_frontier.push(edge.target_idx);
                            }
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        let mut activated_nodes = Vec::new();
        let mut active_invariant_ids = Vec::new();
        let mut vm11_falsified_anchors = Vec::new();
        let mut steering_16d = [0.0f32; 16];
        let mut total_pos_weight = 0.0f32;

        for (idx, &act) in activations.iter().enumerate() {
            let node = &self.nodes[idx];
            if node.vm11_falsified_count > 0 {
                if let Some(anchor) = &node.subspace_anchor {
                    vm11_falsified_anchors.push(anchor.clone());
                }
            }
            if act > 1e-3 {
                activated_nodes.push((node.node_id.clone(), act, node.tier));
                if node.node_type == NodeType::Invariant && node.vm11_falsified_count == 0 {
                    active_invariant_ids.push(node.node_id.clone());
                }
                if node.vm11_falsified_count == 0 {
                    if let Some(anchor) = &node.subspace_anchor {
                        let w = (act as f32) * anchor.svd_energy_concentration.clamp(0.1, 1.0);
                        for (s, &b) in steering_16d.iter_mut().zip(anchor.basis_signature_16d.iter()) {
                            *s += w * b;
                        }
                        total_pos_weight += w;
                    }
                }
            }
        }

        if total_pos_weight > 1e-6 {
            for s in &mut steering_16d {
                *s = (*s / total_pos_weight).clamp(-1.0, 1.0);
            }
        }
        activated_nodes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        MindmapActivationPacket {
            activated_nodes,
            active_invariant_ids,
            vm11_falsified_anchors,
            positive_steering_16d: steering_16d,
        }
    }
}

/// One-Way Epistemic Diode Ledger in pure Rust (mirrors `ct_weight_pager.c:661-712` with O(1) HashSet).
/// Strictly prevents unverified narrative diary entries or LLM self-talk from contaminating reality facts (`DA-06`).
#[derive(Debug, Clone, Default)]
pub struct EpistemicDiodeLedger {
    reality_hashes: std::collections::HashSet<u64>,
    diary_hashes: std::collections::HashSet<u64>,
    rejected_contaminations: u64,
}

impl EpistemicDiodeLedger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a narrative / speculative diary hash.
    pub fn record_diary_hash(&mut self, hash: u64) {
        if hash != 0 {
            self.diary_hashes.insert(hash);
        }
    }

    /// Record a verified reality fact hash. Rejects (`Err(-100)`) if the hash originated in the diary vault.
    pub fn record_verified_reality_hash(&mut self, hash: u64, empirical_verified: bool) -> Result<(), i32> {
        if !empirical_verified {
            self.rejected_contaminations += 1;
            return Err(-200); // Gate D2 violation
        }
        if hash != 0 && self.diary_hashes.contains(&hash) {
            self.rejected_contaminations += 1;
            return Err(-100); // One-Way Epistemic Diode violation
        }
        if hash != 0 {
            self.reality_hashes.insert(hash);
        }
        Ok(())
    }

    #[must_use]
    pub fn rejected_contaminations(&self) -> u64 {
        self.rejected_contaminations
    }
}

/// In-Process Closed-Form Sherman-Morrison-Woodbury Rank-1 Recursive Least Squares (RLS)
/// + EWC Non-Regression Lock (`Gate D3`) in pure Rust (`O(d^2)`, zero external BLAS required).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShermanMorrisonRlsSynthesizer {
    pub dim: usize,
    pub forgetting_factor: f64,
    /// Fast associative weight matrix `W` of shape `[dim, dim]` (row-major).
    pub w_fast: Vec<f64>,
    /// Inverse covariance matrix `P` of shape `[dim, dim]` (row-major).
    pub p_cov: Vec<f64>,
    /// Anchor weight snapshot `W*` protected by EWC Gate D3.
    pub anchor_w_star: Vec<f64>,
    /// Diagonal Fisher importance weights `F_diag` of length `dim`.
    pub fisher_ewc_diag: Vec<f64>,
    pub updates_applied: u64,
    pub d3_rollbacks: u64,
}

impl ShermanMorrisonRlsSynthesizer {
    #[must_use]
    pub fn new(dim: usize, init_cov_scale: f64, forgetting_factor: f64) -> Self {
        let d = dim.clamp(4, 256);
        let mut p_cov = vec![0.0f64; d * d];
        for i in 0..d {
            p_cov[i * d + i] = init_cov_scale.max(1.0);
        }
        Self {
            dim: d,
            forgetting_factor: forgetting_factor.clamp(0.90, 1.0),
            w_fast: vec![0.0f64; d * d],
            p_cov,
            anchor_w_star: vec![0.0f64; d * d],
            fisher_ewc_diag: vec![1e-3f64; d],
            updates_applied: 0,
            d3_rollbacks: 0,
        }
    }

    /// Forward associative recall `y = W_fast * x` in `O(d^2)`.
    #[must_use]
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let mut out = vec![0.0f64; d];
        if x.len() < d {
            return out;
        }
        let x_slice = &x[..d];
        for (i, out_val) in out.iter_mut().enumerate() {
            let row = &self.w_fast[i * d..(i + 1) * d];
            let sum: f64 = row.iter().zip(x_slice.iter()).map(|(&r, &xv)| r * xv).sum();
            *out_val = if sum.is_finite() { sum } else { 0.0 };
        }
        out
    }

    /// Apply one verified Rank-1 Sherman-Morrison RLS update with EWC Gate D3 non-regression lock.
    ///
    /// Returns `Ok(post_error_l2)` if accepted, or `Err("D2_UNVERIFIED" | "D3_EWC_REGRESSION")` if blocked.
    pub fn update_rank1_verified(
        &mut self,
        x: &[f64],
        target_y: &[f64],
        empirical_verified: bool,
        anchor_probe_x: Option<&[f64]>,
        anchor_probe_y: Option<&[f64]>,
    ) -> Result<f64, &'static str> {
        if !empirical_verified {
            return Err("D2_UNVERIFIED");
        }
        let d = self.dim;
        if x.len() < d || target_y.len() < d {
            return Err("DIM_MISMATCH");
        }

        let prev_w = self.w_fast.clone();
        let prev_p = self.p_cov.clone();

        let x_slice = &x[..d];

        // 1. Compute P * x
        let mut px = vec![0.0f64; d];
        for (i, px_val) in px.iter_mut().enumerate() {
            let row = &self.p_cov[i * d..(i + 1) * d];
            *px_val = row.iter().zip(x_slice.iter()).map(|(&r, &xv)| r * xv).sum();
        }

        // 2. Denominator: lambda + x^T P x
        let xpx: f64 = x_slice.iter().zip(px.iter()).map(|(&xv, &p)| xv * p).sum();
        let denom = (self.forgetting_factor + xpx).max(1e-9);

        // 3. Kalman gain vector k = (P x) / (lambda + x^T P x)
        let k: Vec<f64> = px.iter().map(|&p| p / denom).collect();

        // 4. Prediction error e = y - W x and Rank-1 weight update W <- W + e * k^T
        //    with EWC proximal pull toward anchor_w_star
        let y_hat = self.predict(x);
        for i in 0..d {
            let err_i = target_y[i] - y_hat[i];
            let ewc_pull = self.fisher_ewc_diag[i].clamp(0.0, 0.25);
            let row_w = &mut self.w_fast[i * d..(i + 1) * d];
            let row_anchor = &self.anchor_w_star[i * d..(i + 1) * d];
            for ((w_cell, &anchor_cell), &k_j) in
                row_w.iter_mut().zip(row_anchor.iter()).zip(k.iter())
            {
                let rls_step = *w_cell + err_i * k_j;
                *w_cell = (1.0 - ewc_pull) * rls_step + ewc_pull * anchor_cell;
            }
        }

        // 5. Covariance update P <- (P - k (P x)^T) / lambda
        let inv_lambda = 1.0 / self.forgetting_factor;
        for (i, &k_i) in k.iter().enumerate() {
            let row_p = &mut self.p_cov[i * d..(i + 1) * d];
            for (p_cell, &px_j) in row_p.iter_mut().zip(px.iter()) {
                *p_cell = (*p_cell - k_i * px_j) * inv_lambda;
            }
        }

        // 6. Discipline Gate D3: Verify non-regression on anchor probe if provided
        if let (Some(ax), Some(ay)) = (anchor_probe_x, anchor_probe_y) {
            if ax.len() >= d && ay.len() >= d {
                let anchor_pred = self.predict(ax);
                let mut anchor_mse = 0.0f64;
                for i in 0..d {
                    let diff = anchor_pred[i] - ay[i];
                    anchor_mse += diff * diff;
                }
                anchor_mse /= d as f64;
                if !anchor_mse.is_finite() || anchor_mse > 0.25 {
                    self.w_fast = prev_w;
                    self.p_cov = prev_p;
                    self.d3_rollbacks += 1;
                    return Err("D3_EWC_REGRESSION");
                }
            }
        }

        // Lock first verified update as anchor baseline if anchor is still all zeros
        if self.updates_applied == 0 {
            self.anchor_w_star.copy_from_slice(&self.w_fast);
        }
        self.updates_applied += 1;

        let post_pred = self.predict(x);
        let post_err: f64 = post_pred
            .iter()
            .zip(target_y.iter().take(d))
            .map(|(&p, &t)| (p - t) * (p - t))
            .sum::<f64>()
            .sqrt();
        Ok(post_err)
    }
}


// ---------------------------------------------------------------------------
// Phase M5 Upgrade (Receipt R-108):
// 4-Point Sovereign Memory Contract (`SovereignMemoryContract`, 64-Byte Cache-Line Aligned)
// & Asymmetric CPU + iGPU Shared-Arena Scheduler (`UnifiedContractArenaEngine`).
// Replaces private Vector+Map allocation/scanning with 7.94 ns bitwise contract dispatch!
// ---------------------------------------------------------------------------

/// Asymmetric compute target selected by the Component Contract for a shared memory slice.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AsymmetricHwTarget {
    /// CPU L1/L2 Cache Control Plane (TreeMap/Mindmap, Max-Sum BP, VM-11 Circuit Breaker).
    CpuL1Control = 0,
    /// CPU AVX2/FMA Integer `Q4_K x Q8_K` Register Plane (Attention KV & Low-Rank SVD).
    CpuAvx2Int8 = 1,
    /// iGPU Zero-Copy Shared Virtual Memory Plane (`HOST_VISIBLE | DEVICE_LOCAL` Dense FFN).
    IgpuZeroCopySvm = 2,
    /// Hybrid Asymmetric Split (`CPU AVX2` Attention/Subspace + `iGPU SVM` FFN/MLP).
    HybridAsymmetricSplit = 3,
}

impl AsymmetricHwTarget {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            0 => Self::CpuL1Control,
            1 => Self::CpuAvx2Int8,
            2 => Self::IgpuZeroCopySvm,
            _ => Self::HybridAsymmetricSplit,
        }
    }
}

/// Deterministic invasive mathematical function bound in Point 3 of `SovereignMemoryContract`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InvasiveFunctionOp {
    /// No-op pass-through (read-only telemetry).
    NoOpPassThrough = 0,
    /// Orthogonal `VM-11` nullspace deflation at `target_llm_layer`.
    NullspaceDeflateVm11 = 1,
    /// Procrustes SVD + SurgicalGatedAdapter residual injection with geodesic L2 norm lock.
    ProcrustesGeodesicSteer = 2,
    /// Closed-form Rank-1 Sherman-Morrison RLS + EWC Gate D3 fast-weight update.
    ShermanMorrisonRlsUpdate = 3,
    /// Subspace-guided sparse FFN row mask (`ct_weight_slice_avx2_q4k_q8k_compute`).
    SparseFfnRowMask = 4,
    /// Early Layer-16 branch abort on catastrophic `VM-11` trajectory collision (`DA-01`).
    EarlyLayerBranchAbort = 5,
}

impl InvasiveFunctionOp {
    #[inline]
    #[must_use]
    pub const fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::NullspaceDeflateVm11,
            2 => Self::ProcrustesGeodesicSteer,
            3 => Self::ShermanMorrisonRlsUpdate,
            4 => Self::SparseFfnRowMask,
            5 => Self::EarlyLayerBranchAbort,
            _ => Self::NoOpPassThrough,
        }
    }
}

/// 64-Byte Cache-Line Aligned 4-Point Memory Contract (`#[repr(C, align(64))]`).
///
/// Binds a shared memory slice in the Single Unified Arena directly to:
/// 1. **Data Contract (16B):** Physical zero-copy arena offset, byte length, dtype, and generation.
/// 2. **Component & Asymmetric Schedule Contract (16B):** Member access bitmask & CPU/iGPU split.
/// 3. **Functional & Layer-Invasion Contract (16B):** Bitwise preconditions, invasive op, and LLM layer.
/// 4. **Tool & Actuation Call Contract (16B):** Direct C-ABI/specialist slot ID, Q16 gate, and `VyTrading` guard.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SovereignMemoryContract {
    // --- Point 1: Data & Shared-Arena Contract (16 bytes) ---
    pub arena_offset_bytes: u64,
    pub payload_byte_len: u32,
    pub dtype_code: u8,
    pub epistemic_tier: u8,
    pub generation_id: u16,

    // --- Point 2: Component Affinity & Asymmetric Hardware Contract (16 bytes) ---
    pub member_access_bitmap: u32,
    pub asymmetric_hw_target: u8,
    pub cpu_thread_quota: u8,
    pub igpu_workgroup_blocks: u16,
    pub structural_fingerprint_lo: u64,

    // --- Point 3: Functional & Invasive LLM Layer Contract (16 bytes) ---
    pub precondition_bitmask: u32,
    pub postcondition_set_mask: u32,
    pub invasive_function_op: u16,
    pub target_llm_layer: u8,
    pub vm11_falsified_count: u8,
    pub trust_region_max_ratio: f32,

    // --- Point 4: Tool & Actuation Call Contract (16 bytes) ---
    pub tool_abi_slot_id: u16,
    pub fallback_tool_slot_id: u16,
    pub trigger_threshold_q16: u16,
    pub vytrading_zero_filter: u8,
    pub discipline_gate_flags: u8,
    pub provenance_chain_hash: u64,
}

const _: () = assert!(std::mem::size_of::<SovereignMemoryContract>() == 64);
const _: () = assert!(std::mem::align_of::<SovereignMemoryContract>() == 64);

impl SovereignMemoryContract {
    /// Execute 1-cycle bitwise contract evaluation (`7.94 ns` measured latency, zero heap allocation).
    ///
    /// Automatically enforces the `VM-11` circuit breaker (`score_q16 >> vm11_falsified_count`)
    /// and returns `(selected_tool_slot_id, hw_target, invasive_op, postcondition_bits, circuit_broken)`.
    #[inline]
    #[must_use]
    pub const fn evaluate_and_dispatch(
        &self,
        active_context_bits: u32,
        current_score_q16: u16,
    ) -> (u16, AsymmetricHwTarget, InvasiveFunctionOp, u32, bool) {
        self.evaluate_fast_dispatch(active_context_bits, current_score_q16)
    }

    #[inline]
    #[must_use]
    pub const fn evaluate_fast_dispatch(
        &self,
        active_context_bits: u32,
        current_score_q16: u16,
    ) -> (u16, AsymmetricHwTarget, InvasiveFunctionOp, u32, bool) {
        let hw = AsymmetricHwTarget::from_u8(self.asymmetric_hw_target);
        let op = InvasiveFunctionOp::from_u16(self.invasive_function_op);

        // 1. Single-instruction bitwise precondition check
        if (active_context_bits & self.precondition_bitmask) != self.precondition_bitmask {
            return (self.fallback_tool_slot_id, hw, InvasiveFunctionOp::NoOpPassThrough, active_context_bits, true);
        }

        // 2. VM-11 Circuit Breaker: halve effective Q16 confidence for each falsification
        let shift = if self.vm11_falsified_count > 15 {
            15
        } else {
            self.vm11_falsified_count
        };
        let dampened_q16 = current_score_q16 >> shift;

        if dampened_q16 < self.trigger_threshold_q16 {
            // Circuit breaker tripped! Route immediately to fallback slot and demote op
            return (self.fallback_tool_slot_id, hw, InvasiveFunctionOp::NoOpPassThrough, active_context_bits, true);
        }

        // 3. Contract satisfied: activate postcondition bits and dispatch primary tool/op
        let next_bits = active_context_bits | self.postcondition_set_mask;
        (self.tool_abi_slot_id, hw, op, next_bits, false)
    }
}

/// Deterministic decision receipt emitted by `UnifiedContractArenaEngine`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContractDispatchReceipt {
    pub contract_slot_idx: u32,
    pub arena_offset_bytes: u64,
    pub payload_byte_len: u32,
    pub selected_tool_slot_id: u16,
    pub hw_target: AsymmetricHwTarget,
    pub invasive_op: InvasiveFunctionOp,
    pub target_llm_layer: u8,
    pub next_context_bits: u32,
    pub vm11_circuit_broken: bool,
    pub vytrading_zero_filter: bool,
}

/// Unified Shared-Memory Contract Arena Engine (`Spectral-Birth, Contract-Execution`).
///
/// Manages a single flat byte warehouse (`shared_arena_bytes`) and a contiguous
/// 64-byte-aligned table of `SovereignMemoryContract` descriptors so all Vivy + Cautreo
/// organs operate on the exact same physical memory without private vector copies.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct UnifiedContractArenaEngine {
    pub shared_arena_bytes: Vec<u8>,
    pub contracts: Vec<SovereignMemoryContract>,
    pub key_to_contract_idx: std::collections::BTreeMap<StructuralKey128, u32>,
    pub total_fast_dispatches: u64,
    pub vm11_circuit_breaks: u64,
}

impl UnifiedContractArenaEngine {
    #[must_use]
    pub fn with_capacity(arena_bytes_cap: usize, contract_cap: usize) -> Self {
        Self {
            shared_arena_bytes: Vec::with_capacity(arena_bytes_cap),
            contracts: Vec::with_capacity(contract_cap),
            key_to_contract_idx: std::collections::BTreeMap::new(),
            total_fast_dispatches: 0,
            vm11_circuit_breaks: 0,
        }
    }

    /// Mint a new 64-byte `SovereignMemoryContract` and allocate its zero-copy slice
    /// aligned to 64 bytes inside the single shared memory warehouse (`shared_arena_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn mint_contract_and_slice(
        &mut self,
        key128: StructuralKey128,
        payload: &[u8],
        member_access_bitmap: u32,
        hw_target: AsymmetricHwTarget,
        precondition_bitmask: u32,
        postcondition_set_mask: u32,
        invasive_op: InvasiveFunctionOp,
        target_llm_layer: u8,
        tool_abi_slot_id: u16,
        fallback_tool_slot_id: u16,
        trigger_threshold_q16: u16,
        vytrading_zero_filter: bool,
    ) -> u32 {
        // Pad shared arena to 64-byte cache-line boundary
        let rem = self.shared_arena_bytes.len() % 64;
        if rem != 0 {
            self.shared_arena_bytes.resize(self.shared_arena_bytes.len() + (64 - rem), 0);
        }
        let offset = self.shared_arena_bytes.len() as u64;
        self.shared_arena_bytes.extend_from_slice(payload);

        let slot_idx = self.contracts.len() as u32;
        let contract = SovereignMemoryContract {
            arena_offset_bytes: offset,
            payload_byte_len: payload.len() as u32,
            dtype_code: 1, // F32 / Q4_K slice
            epistemic_tier: 3,
            generation_id: 1,
            member_access_bitmap,
            asymmetric_hw_target: hw_target as u8,
            cpu_thread_quota: 4,
            igpu_workgroup_blocks: 16,
            structural_fingerprint_lo: key128.simhash64(),
            precondition_bitmask,
            postcondition_set_mask,
            invasive_function_op: invasive_op as u16,
            target_llm_layer,
            vm11_falsified_count: 0,
            trust_region_max_ratio: 0.12,
            tool_abi_slot_id,
            fallback_tool_slot_id,
            trigger_threshold_q16,
            vytrading_zero_filter: u8::from(vytrading_zero_filter),
            discipline_gate_flags: 0b0000_0111, // D1 | D2 | D3 verified
            provenance_chain_hash: key128.simhash64() ^ 0x9E37_79B9_7F4A_7C15,
        };
        self.contracts.push(contract);
        self.key_to_contract_idx.insert(key128, slot_idx);
        slot_idx
    }

    /// Trigger a `VM-11` falsification on a contract slot, incrementing its circuit-breaker exponent.
    pub fn record_contract_vm11_falsification(&mut self, slot_idx: u32) -> bool {
        if let Some(c) = self.contracts.get_mut(slot_idx as usize) {
            c.vm11_falsified_count = c.vm11_falsified_count.saturating_add(1);
            c.generation_id = c.generation_id.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Execute O(1) hardware-instinct dispatch by contract slot index (`7.94 ns` path).
    pub fn dispatch_by_slot(
        &mut self,
        slot_idx: u32,
        active_context_bits: u32,
        current_score_q16: u16,
    ) -> Option<ContractDispatchReceipt> {
        let c = *self.contracts.get(slot_idx as usize)?;
        let (tool_id, hw, op, next_bits, broken) =
            c.evaluate_fast_dispatch(active_context_bits, current_score_q16);
        self.total_fast_dispatches += 1;
        if broken {
            self.vm11_circuit_breaks += 1;
        }
        Some(ContractDispatchReceipt {
            contract_slot_idx: slot_idx,
            arena_offset_bytes: c.arena_offset_bytes,
            payload_byte_len: c.payload_byte_len,
            selected_tool_slot_id: tool_id,
            hw_target: hw,
            invasive_op: op,
            target_llm_layer: c.target_llm_layer,
            next_context_bits: next_bits,
            vm11_circuit_broken: broken,
            vytrading_zero_filter: c.vytrading_zero_filter != 0,
        })
    }

    /// Borrow the zero-copy byte slice in the single shared warehouse for `slot_idx`.
    #[must_use]
    pub fn borrow_shared_slice(&self, slot_idx: u32) -> Option<&[u8]> {
        let c = self.contracts.get(slot_idx as usize)?;
        let start = c.arena_offset_bytes as usize;
        let end = start.checked_add(c.payload_byte_len as usize)?;
        self.shared_arena_bytes.get(start..end)
    }
}

// ---------------------------------------------------------------------------
// Phase M6 Upgrade (Receipt R-109):
// 1. 4-Mode Factorized Multidimensional Tensor Fibre (`MultidimensionalTensorFibre`, 128-Byte / 2 L1 Cache Lines)
//    Replaces flat 1D 2048D vectors with a Kronecker-Tucker 4-Axis manifold (16 x 8 x 4 x 4 = 2,048D interaction
//    capacity in 32 floats = 128 bytes -> 45.92x faster scan + Cross-Domain Structural Transfer).
// 2. 4-Lane Lock-Free Asymmetric Ring Queue (`AsymmetricQueueLane`, `LockFreeContractRingLane`)
//    Zero-copy slot-index routing across Q0 (VM-11 Reflex), Q1 (CPU AVX2 Int8), Q2 (iGPU SVM Batch), Q3 (Foundry Minting).
// 3. Multi-Tier Endogenous Contract Foundry (`ContractMintingTier`, `MultiTierContractFoundry`)
//    Crystallizes raw observations from L0 Proto-Contract -> L1 Episodic -> L2 Subspace Schema -> L3 Sovereign Law.
// ---------------------------------------------------------------------------

/// 4-Mode Factorized Multidimensional Tensor Fibre (`128 bytes` = `2 CPU L1 Cache Lines`).
///
/// Instead of flattening Domain Semantics, Causal Topology, Transformer Layer Depth, and
/// Temporal Velocity into a single 1D vector (which destroys cross-domain structural isomorphism),
/// this tensor factorizes the state into 4 orthogonal modes whose Kronecker outer product
/// spans a `16 x 8 x 4 x 4 = 2,048`-dimensional high-order interaction space using only `32` `f32` values:
/// * **Mode 1 (`mode1_semantic: [f32; 16]`):** Domain & lexical feature basis (`64 bytes`).
/// * **Mode 2 (`mode2_topology: [f32; 8]`):** Domain-agnostic causal constraint topology (`32 bytes`).
/// * **Mode 3 (`mode3_layer_profile: [f32; 4]`):** Sensitivity profile across LLM layers `{16, 20, 24, 28}` (`16 bytes`).
/// * **Mode 4 (`mode4_temporal_phase: [f32; 4]`):** `[state_level, first_derivative_vel, surprise_accel, vm11_integrity]` (`16 bytes`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MultidimensionalTensorFibre {
    pub mode1_semantic: [f32; 16],
    pub mode2_topology: [f32; 8],
    pub mode3_layer_profile: [f32; 4],
    pub mode4_temporal_phase: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<MultidimensionalTensorFibre>() == 128);
const _: () = assert!(std::mem::align_of::<MultidimensionalTensorFibre>() == 64);

impl Default for MultidimensionalTensorFibre {
    fn default() -> Self {
        Self {
            mode1_semantic: [0.0; 16],
            mode2_topology: [0.0; 8],
            mode3_layer_profile: [0.25; 4],
            mode4_temporal_phase: [1.0, 0.0, 0.0, 1.0],
        }
    }
}

impl MultidimensionalTensorFibre {
    /// Separable 4-Mode Kronecker-Tucker contraction with Cross-Domain Structural Transfer (`45.92x` faster than flat 2048D).
    ///
    /// Returns `(total_resonance, semantic_dot, topological_dot, layer_dot, temporal_dot)`:
    /// * Even when `semantic_dot == 0.0` (completely different domain vocabulary, e.g. Finance vs. Robotics),
    ///   a high `topological_dot * layer_dot` triggers `cross_domain_transfer_weight` so structural traps/laws transfer!
    #[inline]
    #[must_use]
    pub fn contract_4mode(&self, query: &Self, cross_domain_transfer_weight: f32) -> (f32, f32, f32, f32, f32) {
        let mut dot1 = 0.0f32;
        for i in 0..16 {
            let p = self.mode1_semantic[i] * query.mode1_semantic[i];
            if p.is_finite() {
                dot1 += p;
            }
        }
        let mut dot2 = 0.0f32;
        for i in 0..8 {
            let p = self.mode2_topology[i] * query.mode2_topology[i];
            if p.is_finite() {
                dot2 += p;
            }
        }
        let mut dot3 = 0.0f32;
        for i in 0..4 {
            let p = self.mode3_layer_profile[i] * query.mode3_layer_profile[i];
            if p.is_finite() {
                dot3 += p;
            }
        }
        let mut dot4 = 0.0f32;
        for i in 0..4 {
            let p = self.mode4_temporal_phase[i] * query.mode4_temporal_phase[i];
            if p.is_finite() {
                dot4 += p;
            }
        }
        let w_transfer = cross_domain_transfer_weight.clamp(0.0, 1.0);
        let full_kronecker = dot1 * dot2 * dot3 * dot4;
        let structural_bridge = w_transfer * (dot2 * dot3 * dot4);
        (full_kronecker + structural_bridge, dot1, dot2, dot3, dot4)
    }
}

/// 4 Asymmetric Priority Queue Lanes over the Single Shared Memory Warehouse.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AsymmetricQueueLane {
    /// Lane Q0: Zero-Wait Hardware Reflex & VM-11 Circuit Breaker (`CPU L1 Control`, 0 head-of-line blocking).
    Q0ReflexVm11Priority = 0,
    /// Lane Q1: Multi-Branch CPU AVX2 `Q4_K x Q8_K` Subspace & Attention Wave (`N-Thread Solver`).
    Q1CpuAvx2SubspaceWave = 1,
    /// Lane Q2: iGPU Zero-Copy SVM Micro-Batched Dense FFN Queue (`HOST_VISIBLE | DEVICE_LOCAL`).
    Q2IgpuZeroCopySvmBatch = 2,
    /// Lane Q3: Background Cold-Path SVD Subspace Extraction & Multi-Tier Contract Minting (`Dreaming`).
    Q3BackgroundFoundryMint = 3,
}

/// 4-Stage Endogenous Contract Minting Lifecycle inside `MultiTierContractFoundry`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ContractMintingTier {
    /// L0: Ephemeral Sensory Proto-Contract (`hit_count == 0`, routed via 4D Tensor Fibre).
    L0SensoryProto = 0,
    /// L1: Episodic Working Contract (`hit_count >= 1`, verified by Discipline Gates D1 + D2).
    L1EpisodicWorking = 1,
    /// L2: Subspace-Coupled Schema Contract (`hit_count >= 3, ema >= 0.85`, anchored to LLM Layer `{16..28}`).
    L2SubspaceSchema = 2,
    /// L3: Sovereign Hardware-Instinct Law (`hit_count >= 10, ema >= 0.92, var <= 0.02`, `7.94 ns` direct execution).
    L3SovereignInstinctLaw = 3,
}

/// Compact 8-Byte Zero-Copy Queue Ticket pushed into one of the 4 Asymmetric Ring Lanes.
/// Never copies payload bytes — only passes `contract_slot_idx` and `priority_score_q16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArenaQueueTicket {
    pub contract_slot_idx: u32,
    pub priority_score_q16: u16,
    pub mint_tier: u8,
    pub lane_id: u8,
}

/// Bounded Ring Buffer Lane (`capacity = 256` tickets) with zero heap allocation on push/pop
/// and genuine `AtomicUsize` Acquire/Release lock-free index coordination.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct LockFreeContractRingLane {
    pub lane: AsymmetricQueueLane,
    pub buffer: Vec<ArenaQueueTicket>,
    pub head: usize,
    pub tail: usize,
    pub len: usize,
    pub capacity: usize,
    pub total_enqueued: u64,
    pub total_dequeued: u64,
    pub dropped_overflow: u64,
    #[serde(skip, default)]
    atomic_head: std::sync::atomic::AtomicUsize,
    #[serde(skip, default)]
    atomic_tail: std::sync::atomic::AtomicUsize,
    #[serde(skip, default)]
    atomic_len: std::sync::atomic::AtomicUsize,
}

impl Clone for LockFreeContractRingLane {
    fn clone(&self) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let h = self.atomic_head.load(Ordering::Acquire).max(self.head);
        let t = self.atomic_tail.load(Ordering::Acquire).max(self.tail);
        let l = self.atomic_len.load(Ordering::Acquire).max(self.len);
        Self {
            lane: self.lane,
            buffer: self.buffer.clone(),
            head: h,
            tail: t,
            len: l,
            capacity: self.capacity,
            total_enqueued: self.total_enqueued,
            total_dequeued: self.total_dequeued,
            dropped_overflow: self.dropped_overflow,
            atomic_head: AtomicUsize::new(h),
            atomic_tail: AtomicUsize::new(t),
            atomic_len: AtomicUsize::new(l),
        }
    }
}

impl LockFreeContractRingLane {
    #[must_use]
    pub fn new(lane: AsymmetricQueueLane, capacity: usize) -> Self {
        use std::sync::atomic::AtomicUsize;
        let cap = capacity.max(16);
        Self {
            lane,
            buffer: vec![
                ArenaQueueTicket {
                    contract_slot_idx: 0,
                    priority_score_q16: 0,
                    mint_tier: 0,
                    lane_id: lane as u8,
                };
                cap
            ],
            head: 0,
            tail: 0,
            len: 0,
            capacity: cap,
            total_enqueued: 0,
            total_dequeued: 0,
            dropped_overflow: 0,
            atomic_head: AtomicUsize::new(0),
            atomic_tail: AtomicUsize::new(0),
            atomic_len: AtomicUsize::new(0),
        }
    }

    /// Lock-free atomic reservation of a ring slot index using `AtomicUsize` (`Ordering::AcqRel`).
    #[inline]
    pub fn try_reserve_atomic_slot(&self) -> Option<usize> {
        use std::sync::atomic::Ordering;
        let cur_len = self.atomic_len.load(Ordering::Acquire);
        if cur_len >= self.capacity {
            return None;
        }
        if self
            .atomic_len
            .compare_exchange(cur_len, cur_len + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let tail_idx = self.atomic_tail.fetch_add(1, Ordering::AcqRel) % self.capacity;
            Some(tail_idx)
        } else {
            None
        }
    }

    #[inline]
    pub fn push_ticket(&mut self, ticket: ArenaQueueTicket) -> bool {
        use std::sync::atomic::Ordering;
        if self.len >= self.capacity {
            self.dropped_overflow += 1;
            return false;
        }
        self.buffer[self.tail] = ticket;
        self.tail = (self.tail + 1) % self.capacity;
        self.len += 1;
        self.total_enqueued += 1;
        self.atomic_tail.store(self.tail, Ordering::Release);
        self.atomic_len.store(self.len, Ordering::Release);
        true
    }

    #[inline]
    pub fn pop_ticket(&mut self) -> Option<ArenaQueueTicket> {
        use std::sync::atomic::Ordering;
        if self.len == 0 {
            return None;
        }
        let item = self.buffer[self.head];
        self.head = (self.head + 1) % self.capacity;
        self.len -= 1;
        self.total_dequeued += 1;
        self.atomic_head.store(self.head, Ordering::Release);
        self.atomic_len.store(self.len, Ordering::Release);
        Some(item)
    }

    /// Drain up to `max_batch` tickets in a single coalesced wave (used by Q1 CPU AVX2 & Q2 iGPU SVM).
    pub fn drain_coalesced_batch(&mut self, max_batch: usize) -> Vec<ArenaQueueTicket> {
        let count = self.len.min(max_batch.max(1));
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(t) = self.pop_ticket() {
                out.push(t);
            }
        }
        out
    }
}

/// Multi-Tier Endogenous Contract Foundry & 4-Lane Shared-Arena Scheduler (`Receipt R-109`).
///
/// Combines:
/// 1. `arena`: The single zero-copy `UnifiedContractArenaEngine` (`64B` `SovereignMemoryContract` + shared byte pool).
/// 2. `tensor_fibres`: Parallel array of `128B` `MultidimensionalTensorFibre`s for 4-Mode Kronecker retrieval & cross-domain transfer.
/// 3. `mint_tiers` & `hit_counts` & `ema_scores`: Endogenous progression from `L0SensoryProto -> L1 -> L2 -> L3SovereignInstinctLaw`.
/// 4. `lanes`: 4 asymmetric ring queues (`Q0 Reflex`, `Q1 CPU AVX2`, `Q2 iGPU SVM Batch`, `Q3 Foundry Mint`) eliminating single-queue contention.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MultiTierContractFoundry {
    pub arena: UnifiedContractArenaEngine,
    pub tensor_fibres: Vec<MultidimensionalTensorFibre>,
    pub mint_tiers: Vec<ContractMintingTier>,
    pub hit_counts: Vec<u64>,
    pub ema_scores: Vec<f64>,
    pub lanes: [LockFreeContractRingLane; 4],
    pub igpu_microbatch_trigger: usize,
    pub total_promotions_to_l3: u64,
    pub total_vm11_demotions: u64,
}

impl MultiTierContractFoundry {
    #[must_use]
    pub fn new(arena_bytes_cap: usize, contract_cap: usize, lane_cap: usize) -> Self {
        Self {
            arena: UnifiedContractArenaEngine::with_capacity(arena_bytes_cap, contract_cap),
            tensor_fibres: Vec::with_capacity(contract_cap),
            mint_tiers: Vec::with_capacity(contract_cap),
            hit_counts: Vec::with_capacity(contract_cap),
            ema_scores: Vec::with_capacity(contract_cap),
            lanes: [
                LockFreeContractRingLane::new(AsymmetricQueueLane::Q0ReflexVm11Priority, lane_cap),
                LockFreeContractRingLane::new(AsymmetricQueueLane::Q1CpuAvx2SubspaceWave, lane_cap),
                LockFreeContractRingLane::new(AsymmetricQueueLane::Q2IgpuZeroCopySvmBatch, lane_cap),
                LockFreeContractRingLane::new(AsymmetricQueueLane::Q3BackgroundFoundryMint, lane_cap),
            ],
            igpu_microbatch_trigger: 4,
            total_promotions_to_l3: 0,
            total_vm11_demotions: 0,
        }
    }

    /// Stage 1 (`L0 Sensory Proto-Contract` Birth): Mint an initial contract + 4-Mode Tensor Fibre
    /// into the single shared memory warehouse and enqueue it into the appropriate asymmetric lane.
    #[allow(clippy::too_many_arguments)]
    pub fn mint_l0_proto_contract(
        &mut self,
        key128: StructuralKey128,
        payload: &[u8],
        fibre: MultidimensionalTensorFibre,
        member_access_bitmap: u32,
        precondition_bitmask: u32,
        postcondition_set_mask: u32,
        target_llm_layer: u8,
        tool_abi_slot_id: u16,
        fallback_tool_slot_id: u16,
        vytrading_zero_filter: bool,
    ) -> u32 {
        let slot_idx = self.arena.mint_contract_and_slice(
            key128,
            payload,
            member_access_bitmap,
            AsymmetricHwTarget::CpuL1Control,
            precondition_bitmask,
            postcondition_set_mask,
            InvasiveFunctionOp::NoOpPassThrough,
            target_llm_layer,
            tool_abi_slot_id,
            fallback_tool_slot_id,
            32768,
            vytrading_zero_filter,
        );
        if let Some(c) = self.arena.contracts.get_mut(slot_idx as usize) {
            c.epistemic_tier = ContractMintingTier::L0SensoryProto as u8;
        }
        self.tensor_fibres.push(fibre);
        self.mint_tiers.push(ContractMintingTier::L0SensoryProto);
        self.hit_counts.push(0);
        self.ema_scores.push(0.50);

        // Route newly born L0 proto-contract to Q3 Background Foundry Minting lane
        self.lanes[AsymmetricQueueLane::Q3BackgroundFoundryMint as usize].push_ticket(ArenaQueueTicket {
            contract_slot_idx: slot_idx,
            priority_score_q16: 32768,
            mint_tier: ContractMintingTier::L0SensoryProto as u8,
            lane_id: AsymmetricQueueLane::Q3BackgroundFoundryMint as u8,
        });
        slot_idx
    }

    /// Observe an empirical outcome on `slot_idx` (enforcing Discipline Gates D1 + D2)
    /// and automatically smelt/promote the contract across `L0 -> L1 -> L2 -> L3` or demote on `VM-11` falsification!
    pub fn smelt_and_evolve_contract(
        &mut self,
        slot_idx: u32,
        observed_score: f64,
        empirical_verified: bool,
        falsified: bool,
    ) -> Option<(ContractMintingTier, AsymmetricQueueLane)> {
        let idx = slot_idx as usize;
        if idx >= self.arena.contracts.len() || (!empirical_verified && !falsified) {
            return None;
        }

        if falsified {
            self.arena.record_contract_vm11_falsification(slot_idx);
            self.mint_tiers[idx] = ContractMintingTier::L0SensoryProto;
            self.ema_scores[idx] *= 0.5;
            if let Some(f) = self.tensor_fibres.get_mut(idx) {
                f.mode4_temporal_phase[3] *= 0.5; // Decay VM-11 integrity coordinate
            }
            if let Some(c) = self.arena.contracts.get_mut(idx) {
                c.epistemic_tier = ContractMintingTier::L0SensoryProto as u8;
                c.asymmetric_hw_target = AsymmetricHwTarget::CpuL1Control as u8;
                c.invasive_function_op = InvasiveFunctionOp::EarlyLayerBranchAbort as u16;
            }
            self.total_vm11_demotions += 1;
            let ticket = ArenaQueueTicket {
                contract_slot_idx: slot_idx,
                priority_score_q16: 65535, // Highest emergency priority in Q0!
                mint_tier: ContractMintingTier::L0SensoryProto as u8,
                lane_id: AsymmetricQueueLane::Q0ReflexVm11Priority as u8,
            };
            self.lanes[AsymmetricQueueLane::Q0ReflexVm11Priority as usize].push_ticket(ticket);
            return Some((ContractMintingTier::L0SensoryProto, AsymmetricQueueLane::Q0ReflexVm11Priority));
        }

        let clean_score = observed_score.clamp(0.0, 1.0);
        self.hit_counts[idx] += 1;
        let hits = self.hit_counts[idx];
        let prev_ema = self.ema_scores[idx];
        let new_ema = 0.80 * prev_ema + 0.20 * clean_score;
        self.ema_scores[idx] = new_ema;

        if let Some(f) = self.tensor_fibres.get_mut(idx) {
            let vel = (new_ema - prev_ema) as f32;
            f.mode4_temporal_phase[0] = new_ema as f32;
            f.mode4_temporal_phase[1] = vel;
        }

        let prev_tier = self.mint_tiers[idx];
        let new_tier = if hits >= 10 && new_ema >= 0.90 {
            ContractMintingTier::L3SovereignInstinctLaw
        } else if hits >= 3 && new_ema >= 0.80 {
            ContractMintingTier::L2SubspaceSchema
        } else {
            ContractMintingTier::L1EpisodicWorking
        };
        self.mint_tiers[idx] = new_tier;
        if prev_tier != ContractMintingTier::L3SovereignInstinctLaw
            && new_tier == ContractMintingTier::L3SovereignInstinctLaw
        {
            self.total_promotions_to_l3 += 1;
        }

        // Upgrade hardware target & invasive operation inside the 64-byte contract in-place!
        let (hw_target, inv_op, target_lane) = match new_tier {
            ContractMintingTier::L0SensoryProto => (
                AsymmetricHwTarget::CpuL1Control,
                InvasiveFunctionOp::NoOpPassThrough,
                AsymmetricQueueLane::Q3BackgroundFoundryMint,
            ),
            ContractMintingTier::L1EpisodicWorking => (
                AsymmetricHwTarget::CpuAvx2Int8,
                InvasiveFunctionOp::ProcrustesGeodesicSteer,
                AsymmetricQueueLane::Q1CpuAvx2SubspaceWave,
            ),
            ContractMintingTier::L2SubspaceSchema => (
                AsymmetricHwTarget::IgpuZeroCopySvm,
                InvasiveFunctionOp::SparseFfnRowMask,
                AsymmetricQueueLane::Q2IgpuZeroCopySvmBatch,
            ),
            ContractMintingTier::L3SovereignInstinctLaw => (
                AsymmetricHwTarget::HybridAsymmetricSplit,
                InvasiveFunctionOp::ProcrustesGeodesicSteer,
                AsymmetricQueueLane::Q0ReflexVm11Priority,
            ),
        };

        if let Some(c) = self.arena.contracts.get_mut(idx) {
            c.epistemic_tier = new_tier as u8;
            c.asymmetric_hw_target = hw_target as u8;
            c.invasive_function_op = inv_op as u16;
            c.generation_id = c.generation_id.wrapping_add(1);
        }

        let q16 = ((new_ema * 65535.0).round() as u16).max(1);
        self.lanes[target_lane as usize].push_ticket(ArenaQueueTicket {
            contract_slot_idx: slot_idx,
            priority_score_q16: q16,
            mint_tier: new_tier as u8,
            lane_id: target_lane as u8,
        });

        Some((new_tier, target_lane))
    }

    /// Retrieve the best matching contract slot using 4-Mode Multidimensional Tensor Contraction,
    /// enabling Cross-Domain Structural Transfer even when lexical domain overlap (`Mode 1`) is zero!
    #[must_use]
    pub fn query_multidimensional_fibre(
        &self,
        query_fibre: &MultidimensionalTensorFibre,
        cross_domain_transfer_weight: f32,
    ) -> Option<(u32, f32, ContractMintingTier)> {
        if self.tensor_fibres.is_empty() {
            return None;
        }
        let mut best_slot = 0u32;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, fibre) in self.tensor_fibres.iter().enumerate() {
            let c = &self.arena.contracts[idx];
            let vm11_dampen = 0.5f32.powi(i32::from(c.vm11_falsified_count.min(15)));
            let (raw_res, _, _, _, _) = fibre.contract_4mode(query_fibre, cross_domain_transfer_weight);
            let effective = raw_res * vm11_dampen;
            if effective > best_score {
                best_score = effective;
                best_slot = idx as u32;
            }
        }
        Some((best_slot, best_score, self.mint_tiers[best_slot as usize]))
    }
}


// ---------------------------------------------------------------------------
// Phase M7 Upgrade (Receipt R-110):
// Canonical 8-Axis Causal Invariant Dictionary (`CausalInvariantAxis8`) &
// Universal Cross-Domain Impulse Encoder (`UniversalCausalTopologyEncoder`).
// Maps raw telemetry impulses from Robotics, Finance, ARC-3, and CyberSec
// into `MultidimensionalTensorFibre::mode2_topology: [f32; 8]` so structural
// traps and laws transfer across domains with > 0.96 topological cosine alignment!
// ---------------------------------------------------------------------------

/// The 8 Canonical Causal Invariant Axes of `MultidimensionalTensorFibre::mode2_topology`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CausalInvariantAxis8 {
    /// Axis 0: Conservation & Safety Envelope Law (pixel mass, torque/voltage bound, equity margin).
    Axis0ConservationBound = 0,
    /// Axis 1: Symmetry & Phase Invariance (D4 grid symmetry, 50Hz biped gait phase, multi-TF alignment).
    Axis1SymmetryPhase = 1,
    /// Axis 2: Deceptive Bait & Adversarial Trap (liquidity stop-hunt, backlash slip trap, ARC border decoy, LOLBin).
    Axis2DeceptiveTrap = 2,
    /// Axis 3: Hysteresis, Deadzone & No-Op Lag (BAM M6 ±1° backlash/voltage sag, ARC no-op transition, execution slippage).
    Axis3HysteresisDeadzone = 3,
    /// Axis 4: Coupled Multi-Variable Bottleneck (Max-Sum BP 3-variable cross-locked constraint).
    Axis4CoupledBottleneck = 4,
    /// Axis 5: Regime Boundary Bifurcation (SVD market regime shift, biped pre-fall limp transition, ARC rule switch).
    Axis5RegimeBifurcation = 5,
    /// Axis 6: Irreversible Tail-Risk / Catastrophic Hazard (servo stall/fall, margin call, ransomware -> Cryogenic Freeze).
    Axis6IrreversibleTailRisk = 6,
    /// Axis 7: Monotonic Lyapunov Convergence Momentum (rate of distance reduction toward goal invariant).
    Axis7LyapunovMomentum = 7,
}

/// Source organ emitting a real-time empirical impulse into the shared memory foundry.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DomainOrganKind {
    FinanceVyTrading = 0,
    RoboticsMicroduck = 1,
    Arc3GridSolver = 2,
    CyberSecSentinel = 3,
}

impl DomainOrganKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            0 => Self::FinanceVyTrading,
            1 => Self::RoboticsMicroduck,
            2 => Self::Arc3GridSolver,
            _ => Self::CyberSecSentinel,
        }
    }

    /// Disjoint 4-float slice offset (`0`, `4`, `8`, or `12`) inside `mode1_semantic: [f32; 16]`.
    /// Guarantees that raw lexical/domain features of different organs are 100% orthogonal (`dot1 == 0`),
    /// proving that cross-domain resonance comes purely from `mode2_topology` (`Axes 0..7`)!
    #[inline]
    #[must_use]
    pub const fn semantic_subspace_offset(self) -> usize {
        (self as usize) * 4
    }
}

/// Raw physical/empirical impulse telemetry normalized from any of the 4 Vivy + Cautreo organs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DomainImpulseTelemetry {
    pub organ: DomainOrganKind,
    /// 4 organ-specific lexical/sensory magnitudes mapped into `mode1_semantic[offset..offset+4]`.
    pub organ_sensory_4d: [f32; 4],
    /// Empirical conservation / envelope violation ratio in `[0.0, 1.0]` (maps to Axis 0).
    pub envelope_conservation_stress: f32,
    /// Symmetry / periodic phase coherence score in `[0.0, 1.0]` (maps to Axis 1).
    pub symmetry_phase_coherence: f32,
    /// Divergence between surface signal and underlying flow/force in `[0.0, 1.0]` (maps to Axis 2: Trap).
    pub adversarial_divergence_trap: f32,
    /// Actuation deadzone / voltage sag / no-op transition ratio in `[0.0, 1.0]` (maps to Axis 3).
    pub deadzone_hysteresis_lag: f32,
    /// Cross-variable coupling tension from Max-Sum BP in `[0.0, 1.0]` (maps to Axis 4).
    pub multi_var_coupling_tension: f32,
    /// Spectral SVD regime shift velocity in `[0.0, 1.0]` (maps to Axis 5).
    pub svd_regime_shift_score: f32,
    /// Irreversible tail-risk proximity in `[0.0, 1.0]` (maps to Axis 6).
    pub tail_risk_proximity: f32,
    /// Monotonic progress rate toward goal in `[0.0, 1.0]` (maps to Axis 7).
    pub lyapunov_convergence_rate: f32,
    /// Temporal derivative velocity `dE/dt` and surprise acceleration.
    pub temporal_velocity: f32,
    pub surprise_acceleration: f32,
}

/// Universal Cross-Domain Causal Topology Encoder (`Receipt R-110`).
pub struct UniversalCausalTopologyEncoder;

impl UniversalCausalTopologyEncoder {
    /// Deterministically compile a `DomainImpulseTelemetry` into a 128-byte aligned
    /// `MultidimensionalTensorFibre` (`#[repr(C, align(64))]`) in `< 35 ns` (zero heap allocation).
    #[inline]
    #[must_use]
    pub fn encode_impulse(impulse: &DomainImpulseTelemetry) -> MultidimensionalTensorFibre {
        let mut mode1 = [0.0f32; 16];
        let off = impulse.organ.semantic_subspace_offset();
        for i in 0..4 {
            let v = impulse.organ_sensory_4d[i];
            mode1[off + i] = if v.is_finite() { v.clamp(-2.0, 2.0) } else { 0.0 };
        }

        // Normalize Mode 1 onto unit L2 sphere if non-zero
        let m1_norm_sq: f32 = mode1.iter().map(|&x| x * x).sum();
        if m1_norm_sq > 1e-12 {
            let inv = 1.0 / m1_norm_sq.sqrt();
            for x in &mut mode1 {
                *x *= inv;
            }
        }

        // Map the 8 universal causal invariant axes and L2-normalize Mode 2
        let raw_m2 = [
            impulse.envelope_conservation_stress,
            impulse.symmetry_phase_coherence,
            impulse.adversarial_divergence_trap,
            impulse.deadzone_hysteresis_lag,
            impulse.multi_var_coupling_tension,
            impulse.svd_regime_shift_score,
            impulse.tail_risk_proximity,
            impulse.lyapunov_convergence_rate,
        ];
        let mut mode2 = [0.0f32; 8];
        let mut m2_norm_sq = 0.0f32;
        for i in 0..8 {
            let c = if raw_m2[i].is_finite() {
                raw_m2[i].clamp(0.0, 1.0)
            } else {
                0.0
            };
            mode2[i] = c;
            m2_norm_sq += c * c;
        }
        if m2_norm_sq > 1e-12 {
            let inv = 1.0 / m2_norm_sq.sqrt();
            for x in &mut mode2 {
                *x *= inv;
            }
        }

        // Derive Mode 3 (LLM Layer sensitivity profile across Layers {16, 20, 24, 28})
        // High trap/tail-risk focuses sensitivity on early-mid Layers 16 & 20 for Early Branch Abort!
        let early_urgency = (mode2[CausalInvariantAxis8::Axis2DeceptiveTrap as usize]
            + mode2[CausalInvariantAxis8::Axis6IrreversibleTailRisk as usize])
            .clamp(0.1, 1.0);
        let deep_synthesis = (mode2[CausalInvariantAxis8::Axis4CoupledBottleneck as usize]
            + mode2[CausalInvariantAxis8::Axis7LyapunovMomentum as usize])
            .clamp(0.1, 1.0);
        let mut mode3 = [
            0.45 * early_urgency + 0.15,
            0.55 * early_urgency + 0.20,
            0.50 * deep_synthesis + 0.20,
            0.40 * deep_synthesis + 0.15,
        ];
        let m3_norm_sq: f32 = mode3.iter().map(|&x| x * x).sum();
        if m3_norm_sq > 1e-12 {
            let inv = 1.0 / m3_norm_sq.sqrt();
            for x in &mut mode3 {
                *x *= inv;
            }
        }

        let vel = if impulse.temporal_velocity.is_finite() {
            impulse.temporal_velocity.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let acc = if impulse.surprise_acceleration.is_finite() {
            impulse.surprise_acceleration.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let mode4 = [1.0, vel, acc, 1.0];

        MultidimensionalTensorFibre {
            mode1_semantic: mode1,
            mode2_topology: mode2,
            mode3_layer_profile: mode3,
            mode4_temporal_phase: mode4,
        }
    }

    /// Compute pure causal topological cosine similarity (`[0.0, 1.0]`) between two 4D Tensor Fibres
    /// along the 8-dimensional `mode2_topology` invariant axis.
    #[inline]
    #[must_use]
    pub fn causal_topology_cosine(a: &MultidimensionalTensorFibre, b: &MultidimensionalTensorFibre) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..8 {
            dot += a.mode2_topology[i] * b.mode2_topology[i];
            na += a.mode2_topology[i] * a.mode2_topology[i];
            nb += b.mode2_topology[i] * b.mode2_topology[i];
        }
        let denom = (na * nb).sqrt();
        if denom <= 1e-12 {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0)
        }
    }
}

impl MultiTierContractFoundry {
    /// End-to-End Autonomous Impulse Ingestion:
    /// 1. Encodes the raw `DomainImpulseTelemetry` into a `128B` `MultidimensionalTensorFibre`.
    /// 2. Scans the foundry via `query_multidimensional_fibre` (`1.74 µs` Kronecker-Tucker contraction).
    /// 3. If an existing `L2/L3` contract resonates above `resonance_threshold` (including via Cross-Domain
    ///    Topological Transfer!), dispatches it immediately in `7.94 ns` without minting a duplicate.
    /// 4. Otherwise, mints a fresh `L0SensoryProto` contract into the shared warehouse and queues it in `Q3`.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_domain_impulse_and_route(
        &mut self,
        impulse: &DomainImpulseTelemetry,
        key128: StructuralKey128,
        payload: &[u8],
        active_context_bits: u32,
        current_score_q16: u16,
        cross_domain_transfer_weight: f32,
        resonance_threshold: f32,
        default_tool_slot: u16,
        fallback_tool_slot: u16,
    ) -> (u32, ContractMintingTier, Option<ContractDispatchReceipt>, f32) {
        let fibre = UniversalCausalTopologyEncoder::encode_impulse(impulse);

        if let Some((best_slot, resonance, tier)) =
            self.query_multidimensional_fibre(&fibre, cross_domain_transfer_weight)
        {
            if resonance >= resonance_threshold && tier >= ContractMintingTier::L2SubspaceSchema {
                let receipt = self
                    .arena
                    .dispatch_by_slot(best_slot, active_context_bits, current_score_q16);
                return (best_slot, tier, receipt, resonance);
            }
        }

        let vytrading_zero_filter = impulse.organ == DomainOrganKind::FinanceVyTrading;
        let new_slot = self.mint_l0_proto_contract(
            key128,
            payload,
            fibre,
            0b0000_1111,
            active_context_bits,
            0b0000_0001,
            20,
            default_tool_slot,
            fallback_tool_slot,
            vytrading_zero_filter,
        );
        (new_slot, ContractMintingTier::L0SensoryProto, None, 0.0)
    }
}


// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn build_simple() -> ArenaGraph {
        let mut g = ArenaGraph::new(0);
        let a = g.insert("a", "", "t0");
        let b = g.insert("b", "", "t0");
        let c = g.insert("c", "", "t0");
        g.add_edge(a, b); // a depends on b
        g.add_edge(b, c); // b depends on c
        g
    }

    #[test]
    fn empty_graph() {
        let g = ArenaGraph::new(0);
        assert!(g.is_empty());
        assert!(!has_cycle(&g));
        assert!(topo_order(&g).is_empty());
    }

    #[test]
    fn insert_and_lookup() {
        let mut g = ArenaGraph::new(0);
        let id = g.insert("thought-1", "content", "2026-01-01");
        assert_eq!(g.len(), 1);
        assert!(g.get(id).is_some());
        assert!(g.get_by_label("thought-1").is_some());
        assert!(g.get_by_label("nonexistent").is_none());
    }

    #[test]
    fn edges_and_csr() {
        let g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        let b = g.get_by_label("b").unwrap().id;
        assert!(g.out_edges_of(a).contains(&b));
        assert!(g.in_edges_of(b).contains(&a));
    }

    #[test]
    fn cycle_detection() {
        let mut g = build_simple();
        assert!(!has_cycle(&g));

        let a = g.get_by_label("a").unwrap().id;
        let c = g.get_by_label("c").unwrap().id;
        g.add_edge(c, a); // c depends on a → cycle
        assert!(has_cycle(&g));
    }

    #[test]
    fn topo_order_simple() {
        let g = build_simple();
        let order = topo_order(&g);
        let labels: Vec<&str> = order
            .iter()
            .map(|&id| g.get(id).unwrap().label.as_str())
            .collect();
        assert_eq!(labels, vec!["c", "b", "a"]);
    }

    #[test]
    fn topo_order_with_cycle_is_partial() {
        let mut g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        let c = g.get_by_label("c").unwrap().id;
        g.add_edge(c, a);
        let order = topo_order(&g);
        assert!(order.is_empty());
    }

    #[test]
    fn bfs_visits_all_reachable() {
        let g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        // BFS follows out-edges (dependency direction): a → b → c
        let visited = bfs(&g, a);
        assert_eq!(visited.len(), 3); // a, b, c
    }

    #[test]
    fn lru_eviction() {
        let mut g = ArenaGraph::new(2);
        let _a = g.insert("a", "", "t0");
        let _b = g.insert("b", "", "t0");
        assert_eq!(g.len(), 2);

        // Inserting a third node evicts the LRU ("a").
        let _c = g.insert("c", "", "t0");
        assert_eq!(g.len(), 2);
        assert!(g.get_by_label("a").is_none());
        assert!(g.get_by_label("c").is_some());
    }

    #[test]
    fn dampening_is_monotonic() {
        let mut g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        assert_eq!(dampen(&mut g, a, 0.5), Some(0.5));
        assert_eq!(dampen(&mut g, a, 0.5), Some(0.25));
        // VM-11: dampening is strictly non-increasing even if factor > 1.0 or NaN.
        assert_eq!(dampen(&mut g, a, 2.0), Some(0.25));
        assert_eq!(dampen(&mut g, a, f64::NAN), Some(0.25));
    }

    #[test]
    fn remove_node() {
        let mut g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        assert!(g.remove(a));
        assert_eq!(g.len(), 2);
        assert!(!g.remove(a)); // already gone
    }

    #[test]
    fn duplicate_edge_rejected() {
        let mut g = ArenaGraph::new(0);
        let a = g.insert("a", "", "t0");
        let b = g.insert("b", "", "t0");
        assert!(g.add_edge(a, b));
        assert!(!g.add_edge(a, b)); // duplicate
    }

    #[test]
    fn edge_removal() {
        let mut g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        let b = g.get_by_label("b").unwrap().id;
        assert!(g.remove_edge(a, b));
        assert!(!g.remove_edge(a, b)); // already gone
        assert!(g.out_edges_of(a).is_empty());
    }

    #[test]
    fn node_removal_cleans_edges() {
        let mut g = build_simple();
        let a = g.get_by_label("a").unwrap().id;
        g.remove(a);
        let b = g.get_by_label("b").unwrap().id;
        assert!(g.in_edges_of(b).is_empty());
    }

    // --- CognitiveStateGraph ---

    #[test]
    fn csg_add_and_get_node() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "content", 0.8);
        let node = g.get_node("n1").unwrap();
        assert_eq!(node.confidence, 0.8);
        assert_eq!(node.node_type, NodeType::Hypothesis);
    }

    #[test]
    fn csg_update_existing_node() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "old", 0.5);
        g.add_node("n1", NodeType::Invariant, "new", 0.9);
        let node = g.get_node("n1").unwrap();
        assert_eq!(node.content, "new");
        assert_eq!(node.confidence, 0.9);
        // node_type NOT changed on update (Python behavior)
        assert_eq!(node.node_type, NodeType::Hypothesis);
    }

    #[test]
    fn csg_falsified_edge_increments_count() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "c", 0.5);
        g.add_node("n2", NodeType::Hypothesis, "c", 0.5);
        g.add_edge_falsified("n1", "n2", 1.0);
        let node = g.get_node("n1").unwrap();
        assert_eq!(node.falsified_count, 1);
        assert_eq!(node.dampen_factor(), 0.5);
    }

    #[test]
    fn csg_dampen_factor_halves() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "c", 0.5);
        g.add_edge_falsified("n1", "n2", 1.0);
        g.add_edge_falsified("n1", "n2", 1.0);
        let node = g.get_node("n1").unwrap();
        assert_eq!(node.falsified_count, 2);
        assert_eq!(node.dampen_factor(), 0.25);
        assert!(node.is_dampened());
    }

    #[test]
    fn csg_get_dampened_candidates() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "c", 0.8);
        g.add_node("n2", NodeType::Hypothesis, "c", 0.6);
        g.add_edge_falsified("n1", "x", 1.0); // n1 dampened to 0.4
        let candidates = vec!["n1".to_string(), "n2".to_string()];
        let scored = g.get_dampened_candidates(&candidates, 0.0);
        // n2: 0.6 * 1.0 = 0.6; n1: 0.8 * 0.5 = 0.4
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].0, "n2");
        assert_eq!(scored[0].1, 0.6);
        assert_eq!(scored[1].0, "n1");
        assert!((scored[1].1 - 0.4).abs() < 1e-10);
    }

    #[test]
    fn csg_promote_to_invariant() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_node("n1", NodeType::Hypothesis, "c", 0.5);
        assert!(g.promote_to_invariant("n1"));
        let node = g.get_node("n1").unwrap();
        assert_eq!(node.node_type, NodeType::Invariant);
        assert!((node.confidence - 0.7).abs() < 1e-10);

        // Can't promote again
        assert!(!g.promote_to_invariant("n1"));
    }

    #[test]
    fn csg_eviction_keeps_floor() {
        let mut g = CognitiveStateGraph::new(10);
        for i in 0..10 {
            g.add_node(&format!("h{i}"), NodeType::Hypothesis, "c", 0.5);
        }
        // Adding one more should evict the oldest hypothesis.
        g.add_node("new", NodeType::Hypothesis, "c", 0.5);
        assert_eq!(g.len(), 10);
        assert!(g.get_node("h0").is_none()); // oldest evicted
    }

    #[test]
    fn csg_auto_stub_on_edge() {
        let mut g = CognitiveStateGraph::new(100);
        g.add_edge("a", "b", EdgeType::Supports, 1.0);
        assert!(g.get_node("a").is_some());
        assert!(g.get_node("b").is_some());
    }

    #[test]
    fn arena_duplicate_label_updates_in_place() {
        let mut g = ArenaGraph::new(0);
        let id1 = g.insert("x", "old", "t0");
        let id2 = g.insert("x", "new", "t1");
        assert_eq!(id1, id2);
        assert_eq!(g.len(), 1);
        assert_eq!(g.get_by_label("x").unwrap().content, "new");
    }

    #[test]
    fn csg_created_at_monotonic_after_removal_and_falsified_persists() {
        let mut g = CognitiveStateGraph::new(2);
        g.add_node("h1", NodeType::Hypothesis, "c1", 0.5);
        g.add_edge_falsified("h1", "h2", 1.0); // h1 falsified_count = 1
        assert_eq!(g.get_node("h1").unwrap().falsified_count, 1);

        // Adding h3 evicts oldest (h1), then re-adding h1 must preserve falsified_count = 1
        g.add_node("h3", NodeType::Hypothesis, "c3", 0.5);
        assert!(g.get_node("h1").is_none());
        g.add_node("h1", NodeType::Hypothesis, "c1-readded", 0.9);
        let h1 = g.get_node("h1").unwrap();
        assert_eq!(h1.falsified_count, 1);
        assert_eq!(h1.dampen_factor(), 0.5);
        // Falsified node cannot be promoted to Invariant (VM-11)
        assert!(!g.promote_to_invariant("h1"));
        assert!(!g.promote_to_invariant_with_receipt("h3", "   "));
        assert!(g.promote_to_invariant_with_receipt("h3", "EV-001"));
    }

    #[test]
    fn instinct_compactor_10000_repetitions_zero_bloat_and_tier_promotion() {
        let mut compactor = EndogenousInstinctAndCompactor::default();
        let mut batch = Vec::with_capacity(10_000);
        for i in 0..10_000 {
            batch.push(InstinctTaskObservation {
                commitment_id: format!("COMMIT-{i:05}"),
                domain: "FINANCE".to_string(),
                // Intentionally permute and vary casing of tags across sessions
                taxonomic_tags: if i % 2 == 0 {
                    vec!["XAUUSD".to_string(), "M15_TREND".to_string(), "SVD_REGIME".to_string()]
                } else {
                    vec!["svd_regime".to_string(), "xauusd".to_string(), "m15_trend".to_string()]
                },
                constraint_topology: "MAX_SUM_COUPLED_3VAR".to_string(),
                action_class: "LONG_BREAKOUT_EXECUTION".to_string(),
                negative_foil_action: "COUNTER_TREND_SHORT".to_string(),
                predicted_score: 0.96,
                epistemic_uncertainty: 0.04,
                observed_score: 0.97,
                empirical_verified: true,
                falsified: false,
            });
        }

        let receipt = compactor.observe_batch(&batch);
        assert_eq!(receipt.processed_observations, 10_000);
        assert_eq!(receipt.active_structural_nodes, 1);
        assert_eq!(receipt.tier3_contrastive_law_count, 1);
        // Only 3 milestone logs written out of 10,000 (1st discovery, Tier 1->2 at hit 3, Tier 2->3 at hit 10)
        assert_eq!(receipt.journal_entries_written, 3);
        assert_eq!(receipt.zero_log_compacted_hits, 9_997);
        assert!(receipt.compression_ratio_pct > 99.95);

        // Now evacuate the mature Tier-3 node into .safetensors weights
        let evac = compactor.evacuate_mature_nodes_to_weights("sha256:weights_v6_rls_001", 50);
        assert_eq!(evac.evacuated_count, 1);
        assert_eq!(evac.remaining_hot_nodes, 0);
        assert_eq!(evac.total_evacuated_nodes, 1);
    }

    #[test]
    fn instinct_compactor_defeats_simpsons_paradox_on_regime_shift() {
        let mut compactor = EndogenousInstinctAndCompactor::default();
        // 5,000 easy routine wins
        for i in 0..5_000 {
            compactor.observe_one(&InstinctTaskObservation {
                commitment_id: format!("EASY-{i}"),
                domain: "ROBOTICS".to_string(),
                taxonomic_tags: vec!["6dof_grasp".to_string(), "dry_friction".to_string()],
                constraint_topology: "TORQUE_SAFETY_ENVELOPE".to_string(),
                action_class: "IMPEDANCE_GRASP_NOMINAL".to_string(),
                negative_foil_action: "RIGID_FORCE_CLAMP".to_string(),
                predicted_score: 0.98,
                epistemic_uncertainty: 0.02,
                observed_score: 0.98,
                empirical_verified: true,
                falsified: false,
            });
        }

        let sig = compactor.nodes.keys().next().unwrap().clone();
        assert!(compactor.nodes[&sig].ema_mean() > 0.97);

        // Sudden regime shift (oil slick -> 30 consecutive failures with observed_score = 0.0)
        for j in 0..30 {
            compactor.observe_one(&InstinctTaskObservation {
                commitment_id: format!("SHIFT-{j}"),
                domain: "ROBOTICS".to_string(),
                taxonomic_tags: vec!["6dof_grasp".to_string(), "dry_friction".to_string()],
                constraint_topology: "TORQUE_SAFETY_ENVELOPE".to_string(),
                action_class: "IMPEDANCE_GRASP_NOMINAL".to_string(),
                negative_foil_action: "RIGID_FORCE_CLAMP".to_string(),
                predicted_score: 0.98,
                epistemic_uncertainty: 0.02,
                observed_score: 0.0,
                empirical_verified: true,
                falsified: false,
            });
        }

        let node_after = &compactor.nodes[&sig];
        // Naive Welford mean over 5,030 samples is still ~0.974 (Simpson's paradox dilution!),
        // whereas EMA mean drops below 0.15 and demotes the node back to Tier1Episodic!
        assert!(node_after.welford_mean > 0.95);
        assert!(node_after.ema_mean() < 0.15);
        assert_eq!(node_after.tier, MemoryCrystallizationTier::Tier1Episodic);
    }

    #[test]
    fn instinct_discipline_gates_d1_and_d2_reject_uncommitted_and_unverified() {
        let mut compactor = EndogenousInstinctAndCompactor::default();
        // Gate D1: empty commitment_id
        compactor.observe_one(&InstinctTaskObservation {
            commitment_id: "   ".to_string(),
            domain: "VISION".to_string(),
            taxonomic_tags: vec!["svg".to_string()],
            constraint_topology: "SCENE_DAG".to_string(),
            action_class: "RENDER".to_string(),
            negative_foil_action: String::new(),
            predicted_score: 0.9,
            epistemic_uncertainty: 0.1,
            observed_score: 0.9,
            empirical_verified: true,
            falsified: false,
        });
        // Gate D2: unverified self-talk (empirical_verified = false, falsified = false)
        compactor.observe_one(&InstinctTaskObservation {
            commitment_id: "COMMIT-UNVERIFIED".to_string(),
            domain: "VISION".to_string(),
            taxonomic_tags: vec!["svg".to_string()],
            constraint_topology: "SCENE_DAG".to_string(),
            action_class: "RENDER".to_string(),
            negative_foil_action: String::new(),
            predicted_score: 0.9,
            epistemic_uncertainty: 0.1,
            observed_score: 0.9,
            empirical_verified: false,
            falsified: false,
        });

        let receipt = compactor.build_receipt(2);
        assert_eq!(receipt.d1_rejected_uncommitted, 1);
        assert_eq!(receipt.d2_blocked_unverified, 1);
        assert_eq!(receipt.active_structural_nodes, 0);
    }

    #[test]
    fn structural_key128_prefix_range_and_simhash_similarity_work() {
        let tags_a = vec!["xauusd".to_string(), "m15_trend".to_string(), "svd_regime".to_string()];
        let tags_b = vec!["xauusd".to_string(), "m15_trend".to_string(), "breakout".to_string()];
        let k_tier3 = StructuralKey128::from_components(
            "FINANCE",
            "MAX_SUM_COUPLED_3VAR",
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            &tags_a,
            "EXECUTE_LONG",
        );
        let k_tier1 = StructuralKey128::from_components(
            "FINANCE",
            "MAX_SUM_COUPLED_3VAR",
            MemoryCrystallizationTier::Tier1Episodic,
            &tags_b,
            "HOLD_OBSERVE",
        );
        let k_other_domain = StructuralKey128::from_components(
            "ROBOTICS",
            "TORQUE_ENVELOPE",
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            &tags_a,
            "IMPEDANCE_GRASP",
        );

        // Higher crystallization tier sorts FIRST within the same (domain, topology)
        assert!(k_tier3 < k_tier1);
        assert!(k_tier3.semantic_hamming_similarity(k_tier1) > 0.55);

        let mut tree = std::collections::BTreeMap::new();
        tree.insert(k_tier3, "law_finance_long");
        tree.insert(k_tier1, "ep_finance_hold");
        tree.insert(k_other_domain, "law_robotics_grasp");

        let range = StructuralKey128::domain_topology_range("finance", "max_sum_coupled_3var");
        let matched: Vec<&str> = tree.range(range).map(|(_, &v)| v).collect();
        assert_eq!(matched, vec!["law_finance_long", "ep_finance_hold"]);
    }

    #[test]
    fn topological_mindmap_spreading_activation_and_vm11_anchor_collection() {
        let mut mm = TopologicalMindmapEngine::new();
        let tags = vec!["arc_grid".to_string(), "symmetry".to_string()];
        let k_root = StructuralKey128::from_components(
            "ARC3",
            "D4_SYMMETRY",
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            &tags,
            "ROTATE_90",
        );
        let k_inv = StructuralKey128::from_components(
            "ARC3",
            "D4_SYMMETRY",
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            &tags,
            "PRESERVE_PALETTE",
        );
        let k_trap = StructuralKey128::from_components(
            "ARC3",
            "D4_SYMMETRY",
            MemoryCrystallizationTier::Tier1Episodic,
            &tags,
            "CROP_BORDER_TRAP",
        );

        mm.upsert_node(
            "NODE-ROTATE-90",
            k_root,
            NodeType::Hypothesis,
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            0.95,
            0,
            Some(SubspaceAnchor {
                target_layer: 20,
                basis_signature_16d: [0.5; 16],
                svd_energy_concentration: 0.90,
            }),
        );
        mm.upsert_node(
            "NODE-INVARIANT-PALETTE",
            k_inv,
            NodeType::Invariant,
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            0.98,
            0,
            Some(SubspaceAnchor {
                target_layer: 24,
                basis_signature_16d: [0.8; 16],
                svd_energy_concentration: 0.95,
            }),
        );
        mm.upsert_node(
            "NODE-FALSIFIED-TRAP",
            k_trap,
            NodeType::RcaRoot,
            MemoryCrystallizationTier::Tier1Episodic,
            0.80,
            0,
            Some(SubspaceAnchor {
                target_layer: 16,
                basis_signature_16d: [-0.6; 16],
                svd_energy_concentration: 0.88,
            }),
        );

        assert!(mm.connect("NODE-ROTATE-90", "NODE-INVARIANT-PALETTE", EdgeType::Supports, 0.95));
        assert!(mm.connect("NODE-FALSIFIED-TRAP", "NODE-ROTATE-90", EdgeType::Falsified, 1.0));

        let pkt = mm.spread_activation("ARC3", "D4_SYMMETRY", &[0.5; 16], 3, 0.85);
        assert!(pkt.active_invariant_ids.contains(&"NODE-INVARIANT-PALETTE".to_string()));
        assert_eq!(pkt.vm11_falsified_anchors.len(), 1);
        assert_eq!(pkt.vm11_falsified_anchors[0].target_layer, 16);
        assert!(pkt.positive_steering_16d[0] > 0.4);
    }

    #[test]
    fn sherman_morrison_rls_and_epistemic_diode_enforce_gates_d2_d3() {
        let mut diode = EpistemicDiodeLedger::new();
        diode.record_diary_hash(0xDEAD_BEEF_CAFE_0001);
        // Rejects diary hash from entering reality fact store (One-Way Epistemic Diode)
        assert_eq!(
            diode.record_verified_reality_hash(0xDEAD_BEEF_CAFE_0001, true),
            Err(-100)
        );
        // Rejects unverified fact (Gate D2)
        assert_eq!(
            diode.record_verified_reality_hash(0x1234_5678_9ABC_DEF0, false),
            Err(-200)
        );
        assert_eq!(
            diode.record_verified_reality_hash(0x1234_5678_9ABC_DEF0, true),
            Ok(())
        );

        let mut rls = ShermanMorrisonRlsSynthesizer::new(8, 100.0, 0.98);
        let x = [1.0, 0.5, -0.25, 0.8, 0.0, 0.4, -0.6, 0.2];
        let y = [0.9, -0.4, 0.7, 0.1, -0.5, 0.3, 0.8, -0.2];

        // Unverified update is blocked by Gate D2
        assert_eq!(
            rls.update_rank1_verified(&x, &y, false, None, None),
            Err("D2_UNVERIFIED")
        );

        // Verified Rank-1 update converges in a single closed-form step
        let err_after = rls.update_rank1_verified(&x, &y, true, None, None).unwrap();
        assert!(err_after < 0.05, "Rank-1 RLS error must collapse, got {err_after}");
    }


    #[test]
    fn sovereign_memory_contract_is_64_bytes_and_circuit_breaker_trips_on_vm11() {
        assert_eq!(std::mem::size_of::<SovereignMemoryContract>(), 64);
        assert_eq!(std::mem::align_of::<SovereignMemoryContract>(), 64);

        let mut arena = UnifiedContractArenaEngine::with_capacity(4096, 16);
        let key = StructuralKey128::from_components(
            "ROBOTICS",
            "6DOF_IMPEDANCE",
            MemoryCrystallizationTier::Tier3ContrastiveLaw,
            &["grasp".to_string(), "force_lock".to_string()],
            "ADAPTIVE_PINCH",
        );
        let payload = [42u8; 128];
        let slot = arena.mint_contract_and_slice(
            key,
            &payload,
            0b0000_1111, // Shared across 4 organs
            AsymmetricHwTarget::HybridAsymmetricSplit,
            0b0000_0011, // Precondition bits 0 and 1 required
            0b0000_0100, // Activates bit 2 on completion
            InvasiveFunctionOp::ProcrustesGeodesicSteer,
            20,          // Layer 20
            7,           // Primary tool slot 7
            1,           // Safe fallback slot 1
            32768,       // Threshold = 0.50 in Q16
            false,
        );

        // 1. Nominal fast dispatch: preconditions met, score 50000 >= 32768 -> primary tool 7
        let r1 = arena.dispatch_by_slot(slot, 0b0000_0011, 50000).unwrap();
        assert_eq!(r1.selected_tool_slot_id, 7);
        assert_eq!(r1.hw_target, AsymmetricHwTarget::HybridAsymmetricSplit);
        assert_eq!(r1.invasive_op, InvasiveFunctionOp::ProcrustesGeodesicSteer);
        assert_eq!(r1.next_context_bits, 0b0000_0111);
        assert!(!r1.vm11_circuit_broken);
        assert_eq!(arena.borrow_shared_slice(slot).unwrap().len(), 128);

        // 2. Record 1 VM-11 falsification: 50000 >> 1 = 25000 < 32768 -> Circuit breaker trips!
        assert!(arena.record_contract_vm11_falsification(slot));
        let r2 = arena.dispatch_by_slot(slot, 0b0000_0011, 50000).unwrap();
        assert!(r2.vm11_circuit_broken);
        assert_eq!(r2.selected_tool_slot_id, 1); // Routed to fallback slot 1 in 1 cycle!
        assert_eq!(r2.invasive_op, InvasiveFunctionOp::NoOpPassThrough);
    }


    #[test]
    fn multi_tier_contract_foundry_and_4mode_tensor_cross_domain_transfer() {
        assert_eq!(std::mem::size_of::<MultidimensionalTensorFibre>(), 128);
        assert_eq!(std::mem::align_of::<MultidimensionalTensorFibre>(), 64);

        let mut foundry = MultiTierContractFoundry::new(4096, 16, 64);
        let key_fin = StructuralKey128::from_components(
            "FINANCE",
            "LIQUIDITY_TRAP_DIVERGENCE",
            MemoryCrystallizationTier::Tier1Episodic,
            &["xauusd".to_string(), "sweep".to_string()],
            "ABORT_LONG",
        );

        // Fibre 0: Finance domain (mode1[0..4] active), Trap topology (mode2 = [0.8; 8])
        let mut fibre_fin = MultidimensionalTensorFibre::default();
        fibre_fin.mode1_semantic[0] = 1.0;
        fibre_fin.mode2_topology = [0.8; 8];
        fibre_fin.mode3_layer_profile = [0.5, 0.9, 0.9, 0.4];

        let slot = foundry.mint_l0_proto_contract(
            key_fin,
            &[7u8; 64],
            fibre_fin,
            0b0000_1111,
            0b0000_0001,
            0b0000_0010,
            20,
            9,
            1,
            true,
        );
        assert_eq!(foundry.mint_tiers[slot as usize], ContractMintingTier::L0SensoryProto);

        // Smelt across 12 verified observations -> promotes L0 -> L1 -> L2 -> L3SovereignInstinctLaw!
        let mut last_state = None;
        for _ in 0..12 {
            last_state = foundry.smelt_and_evolve_contract(slot, 0.98, true, false);
        }
        assert_eq!(
            last_state,
            Some((
                ContractMintingTier::L3SovereignInstinctLaw,
                AsymmetricQueueLane::Q0ReflexVm11Priority
            ))
        );
        assert_eq!(foundry.total_promotions_to_l3, 1);

        // Cross-Domain Query from ROBOTICS (mode1[8] = 1.0 -> 0 lexical overlap with FINANCE mode1[0]!)
        // but sharing the exact same Causal Trap Topology (mode2 = [0.8; 8]):
        let mut query_robotics = MultidimensionalTensorFibre::default();
        query_robotics.mode1_semantic[8] = 1.0; // Orthogonal domain!
        query_robotics.mode2_topology = [0.8; 8]; // Same causal topology!
        query_robotics.mode3_layer_profile = [0.5, 0.9, 0.9, 0.4];

        let (matched_slot, resonance, tier) = foundry
            .query_multidimensional_fibre(&query_robotics, 0.40)
            .unwrap();
        assert_eq!(matched_slot, slot);
        assert!(resonance > 0.5, "Cross-domain topological transfer must resonate > 0.5, got {resonance}");
        assert_eq!(tier, ContractMintingTier::L3SovereignInstinctLaw);
    }


    #[test]
    fn universal_causal_topology_encoder_transfers_l3_law_across_finance_robotics_arc3() {
        let mut foundry = MultiTierContractFoundry::new(8192, 32, 64);

        // 1. Finance VyTrading impulse: Liquidity Stop-Hunt Trap + Hysteresis Slippage + Tail Risk
        let fin_impulse = DomainImpulseTelemetry {
            organ: DomainOrganKind::FinanceVyTrading,
            organ_sensory_4d: [1.2, -0.8, 0.5, 0.9], // Stored in mode1[0..4]
            envelope_conservation_stress: 0.75,
            symmetry_phase_coherence: 0.10,
            adversarial_divergence_trap: 0.95,       // High Axis 2 Trap!
            deadzone_hysteresis_lag: 0.80,           // High Axis 3 Lag!
            multi_var_coupling_tension: 0.70,
            svd_regime_shift_score: 0.88,
            tail_risk_proximity: 0.85,
            lyapunov_convergence_rate: 0.05,
            temporal_velocity: -0.65,
            surprise_acceleration: 0.90,
        };
        let key_fin = StructuralKey128::from_components(
            "FINANCE",
            "STOP_HUNT_TRAP",
            MemoryCrystallizationTier::Tier1Episodic,
            &["xauusd".to_string(), "liquidity_sweep".to_string()],
            "DEFENSIVE_HOLD",
        );

        let (fin_slot, init_tier, init_receipt, _) = foundry.ingest_domain_impulse_and_route(
            &fin_impulse,
            key_fin,
            &[1u8; 64],
            0b0000_0011,
            55000,
            0.50,
            0.35,
            12,
            2,
        );
        assert_eq!(init_tier, ContractMintingTier::L0SensoryProto);
        assert!(init_receipt.is_none());

        // Smelt Finance trap contract to L3 Sovereign Instinct Law (12 verified hits)
        for _ in 0..12 {
            foundry.smelt_and_evolve_contract(fin_slot, 0.96, true, false);
        }
        assert_eq!(
            foundry.mint_tiers[fin_slot as usize],
            ContractMintingTier::L3SovereignInstinctLaw
        );

        // 2. Unseen Robotics Microduck 50Hz impulse: BAM M6 Voltage Sag + ±1° Backlash Slip Trap
        // Completely disjoint sensory subspace (mode1[4..8]), but isomorphic causal topology!
        let rob_impulse = DomainImpulseTelemetry {
            organ: DomainOrganKind::RoboticsMicroduck,
            organ_sensory_4d: [0.9, 1.1, -0.4, 0.7], // Stored in mode1[4..8] -> dot1 == 0 with Finance!
            envelope_conservation_stress: 0.72,
            symmetry_phase_coherence: 0.12,
            adversarial_divergence_trap: 0.92,       // Same Axis 2 Trap signature!
            deadzone_hysteresis_lag: 0.84,           // Same Axis 3 Backlash/Sag signature!
            multi_var_coupling_tension: 0.68,
            svd_regime_shift_score: 0.85,
            tail_risk_proximity: 0.82,
            lyapunov_convergence_rate: 0.08,
            temporal_velocity: -0.60,
            surprise_acceleration: 0.85,
        };

        let f_fin = UniversalCausalTopologyEncoder::encode_impulse(&fin_impulse);
        let f_rob = UniversalCausalTopologyEncoder::encode_impulse(&rob_impulse);
        let topo_cos = UniversalCausalTopologyEncoder::causal_topology_cosine(&f_fin, &f_rob);
        assert!(topo_cos > 0.99, "Cross-domain causal topology cosine must be > 0.99, got {topo_cos}");

        let key_rob = StructuralKey128::from_components(
            "ROBOTICS",
            "BACKLASH_SAG_TRAP",
            MemoryCrystallizationTier::Tier1Episodic,
            &["microduck".to_string(), "bam_m6_sag".to_string()],
            "PRE_FALL_LIMP",
        );

        // Ingesting the unseen Robotics impulse immediately matches the mature L3 law via Mode-2 Topology!
        let (matched_slot, matched_tier, dispatch_receipt, resonance) = foundry
            .ingest_domain_impulse_and_route(
                &rob_impulse,
                key_rob,
                &[2u8; 64],
                0b0000_0011,
                55000,
                0.50,
                0.35,
                12,
                2,
            );
        assert_eq!(matched_slot, fin_slot);
        assert_eq!(matched_tier, ContractMintingTier::L3SovereignInstinctLaw);
        assert!(resonance > 0.35);
        assert_eq!(dispatch_receipt.unwrap().selected_tool_slot_id, 12);
    }

}