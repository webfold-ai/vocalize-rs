//! The hashmap trinity — one structure, the merge is the only freedom.
//!
//! Working Rust mirror of the Sanguine corpus's `proof/Substrate/Algebra/HashTrinity.lean`
//! and `theory/THE_HASHMAP_PATH.md`. There is ONE data structure worth mastering — the
//! hashmap, the *dictionary-as-applicative* `K → V` — and ONE operation, [`insert_with`]:
//! update a key by **merging** the new value with the old via a function `f`. The merge `f`
//! (collision resolution) is the **only freedom** ([`merge_is_the_only_freedom`] in the Lean);
//! the four standard "structures" are this one operation under the trinity of merges (+ the
//! self-referential loop):
//!
//! | face        | merge `f`            | structure         | what it solves                     |
//! |-------------|----------------------|-------------------|------------------------------------|
//! | **NB** (0)  | idempotent (`‖`)     | Set               | membership · dedup · visited       |
//! | **B** (1)   | replace (last write) | Map               | lookup · memoization · cache       |
//! | **B/U** (/) | a monoid (`+`, `++`) | Accumulator       | counting · group-by · histogram    |
//! | the **4th** | `/` on the keys      | Graph / adjacency | edges · joins · the loop (spinor)  |
//!
//! The corpus *proves* these are the same operation; this module is the working form, so the
//! codebase can NAME the merge it is already doing. A `HashMap` count is the B/U face; a
//! cache is the B face; a visited-set is NB; an adjacency list is the 4th. The reflex on any
//! data-structure question becomes "what is the key, and what is `f`?" — the whole trinity.

use std::collections::HashMap;
use std::hash::Hash;

/// **The one operation.** Update `k` by merging the new value `v` with the old via `f`,
/// applied as `f(new, old)` — exactly `HashTrinity.insertWith`'s `f v (m k)`. Absence is
/// `V::default()` (the dictionary-as-applicative's default). One hash lookup, via `entry`.
pub fn insert_with<K, V, F>(m: &mut HashMap<K, V>, f: F, k: K, v: V)
where
    K: Eq + Hash,
    V: Default,
    F: FnOnce(V, V) -> V,
{
    let slot = m.entry(k).or_default();
    let old = std::mem::take(slot);
    *slot = f(v, old);
}

/// Total read: absence is the default (the dictionary-as-applicative, `HashTrinity.get`).
pub fn get<K, V>(m: &HashMap<K, V>, k: &K) -> V
where
    K: Eq + Hash,
    V: Clone + Default,
{
    m.get(k).cloned().unwrap_or_default()
}

/// The trinity of merges (+ the loop). Pass one of these as `f` to [`insert_with`]; each is
/// one face of the same operation (`HashTrinity` `merge_NB`/`merge_B`/`merge_BU`/`merge_loop`).
pub mod merge {
    /// **NB (0): the idempotent merge** — presence; once in, in. → **Set**.
    pub fn nb(new: bool, old: bool) -> bool {
        new || old
    }

    /// **B (1): replace** — take the new value (last write wins). → **Map**.
    pub fn b<V>(new: V, _old: V) -> V {
        new
    }

    /// **B/U (/): the additive-monoid merge** — combine. → **Accumulator** (a counter).
    pub fn bu(new: u32, old: u32) -> u32 {
        new + old
    }

    /// **The 4th: `/` on the keys** — concatenate the adjacency (`new ++ old`). → **Graph**.
    pub fn graph<T>(mut new: Vec<T>, old: Vec<T>) -> Vec<T> {
        new.extend(old);
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Set (NB).** Insert marks presence; `get` tests membership. (`HashTrinity.set_member`)
    #[test]
    fn set_member() {
        let mut m: HashMap<&str, bool> = HashMap::new();
        insert_with(&mut m, merge::nb, "k", true);
        assert!(get(&m, &"k"));
        assert!(!get(&m, &"absent"));
    }

    /// **Map (B).** Insert stores a value; `get` looks it up, last write wins.
    /// (`HashTrinity.map_lookup`)
    #[test]
    fn map_lookup() {
        let mut m: HashMap<&str, i32> = HashMap::new();
        insert_with(&mut m, merge::b, "k", 7);
        insert_with(&mut m, merge::b, "k", 9);
        assert_eq!(get(&m, &"k"), 9);
    }

    /// **Accumulator (B/U).** Inserting `1` twice at a key counts to `2`.
    /// (`HashTrinity.count_two`)
    #[test]
    fn count_two() {
        let mut m: HashMap<&str, u32> = HashMap::new();
        insert_with(&mut m, merge::bu, "k", 1);
        insert_with(&mut m, merge::bu, "k", 1);
        assert_eq!(get(&m, &"k"), 2);
    }

    /// **Graph (the 4th).** Inserting edges records the adjacency list under the source key.
    /// (`HashTrinity.graph_edge`)
    #[test]
    fn graph_edge() {
        let mut m: HashMap<&str, Vec<&str>> = HashMap::new();
        insert_with(&mut m, merge::graph, "a", vec!["b"]);
        insert_with(&mut m, merge::graph, "a", vec!["c"]);
        let adj = get(&m, &"a");
        assert!(adj.contains(&"b") && adj.contains(&"c") && adj.len() == 2);
    }

    /// **The merge is the only freedom.** Two merges agreeing pointwise give the same map —
    /// the structure is fixed, `f` is the meaning. (`HashTrinity.merge_is_the_only_freedom`)
    #[test]
    fn merge_is_the_only_freedom() {
        let add_a = |new: u32, old: u32| new + old;
        let add_b = |new: u32, old: u32| old + new; // agrees everywhere with add_a
        let (mut x, mut y) = (HashMap::new(), HashMap::new());
        insert_with(&mut x, add_a, "k", 3);
        insert_with(&mut y, add_b, "k", 3);
        insert_with(&mut x, add_a, "k", 4);
        insert_with(&mut y, add_b, "k", 4);
        assert_eq!(get(&x, &"k"), get(&y, &"k"));
    }
}
