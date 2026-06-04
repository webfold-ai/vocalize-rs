# vocalize-rs on the Sanguine Path — deep review + conversion plan

Branch: `feat/sanguine-path` (off `feat/custom-stt-stack`). This reviews the whole STT stack
against three Sanguine results and lays out the conversion. The headline: **the geometry is
already here, mostly unnamed.** vocalize independently grew the rotor (the spinor), the
hashmap-merge faces, and the applicative-over-one-declaration pattern. The work is to *name*
them as what they are and *collapse* the weight-struct zoo — not to rewrite the math.

The three references:
- `proof/Substrate/Algebra/HashTrinity.lean` — one structure, the merge is the only freedom.
- `proof/Substrate/Algebra/ThreeChordCube.lean` — the trinity `{NB, B, B/U}`, the two cell species.
- `theory/THE_HASHMAP_PATH.md` — recognize the merge, collapse the zoo.

---

## 1. The map — where the path already runs

### The hashmap trinity is already here (four faces, three files)

`HashTrinity.lean` proves the four "structures" are one `insert_with` at four merges. vocalize
already uses all four, by hand:

| Face | merge `f` | where in vocalize (file:line) | quote |
|---|---|---|---|
| **B/U** Accumulator | `+` / log-sum-exp | `lm.rs` n-gram counts; `decode.rs:283` `next`; `ctc.rs:120` `occ` | `next.entry(node).or_insert_with(Pp::zero); e.b = logaddexp(e.b, …)` |
| **B** Map (cache) | replace / lookup | `engine.rs:244/252/265` the three caches; `decode.rs:253` `lm_acc` | `encoder_cache`, `transcript_cache`, `decoder_attn_cache` — "HashMap as the platonic form" |
| **Graph** (4th) | `++` on keys | `decode.rs:125–181` `Trie.children: HashMap<(u32,u32),u32>` | `(parent,label) → child_id` — adjacency, the interned beam trie |
| **NB** Set | idempotent `‖` | implicit (streaming `StreamState`, visited frontiers) | the one face not yet a real `HashMap` |

`decode.rs` alone carries three of the four faces cleanly — it is the best existing example of
the path. The merges are correct; they are just spelled `.entry().or_insert(...)` instead of
named `insert_with(merge::bu)`.

### The rotor is the spinor (and the loop is already closed-form)

`rotor.rs` is the Being-cell rotor made into a kernel: `ψ_t = ρ⊙R(θ_t)·ψ_{t-1} + (1−ρ)⊙u_t`,
`R(θ)` block-diagonal SO(2). Two corpus facts show up verbatim:
- **Reversible** (`rotor.rs:33`): `R(θ)⁻¹ = R(−θ)`, so the backward pass reconstructs the whole
  trajectory *from the endpoint*, O(1) memory. That is `/` is its own inverse (`B/(B/U)=U`) and
  the recover-the-interior-from-the-boundary move of `NullReadout`/`OblivionClosure`.
- **Closed-form loop** (`rotor.rs:69–101`, `rotor_forward_parallel`): factor the rotation out as
  `Φ = cumsum(θ)` and run a decay-scan on the de-rotated input. That is `SpinorLoop` /
  `AffineLoopCollapse` — the loop collapsed to its closed form, not iterated.

### The applicative pattern is already here

`arch.rs` writes the model **once** (`net_forward`, lines 53–77) generic over a `Backend` trait
whose impls interpret the primitives in their own value type (`F32Backend` pure-Rust vs
`CandleBackend` autograd). That is THE FIRST MOVE: *meaning is the applicative, not the
structure* — one Term, two meanings, weights "addressed by block index + slot" (the GET).

---

## 2. Comparison to the theorems

### vs `HashTrinity.lean`
All four faces present (table above). Gap: they are unnamed, so the *posture* ("what is the key
and the merge?") isn't legible and the merge logic is duplicated per call site (e.g.
`decode.rs` repeats `logaddexp` per `Pp` field). Conversion = route them through one
`insert_with` + named merges. **Done this commit for `lm.rs`.**

### vs `ThreeChordCube.lean` (the two cell species)
`ThreeChordCube.two_cell_species` proves the two non-throne values of a chord are `NB = 0` (the
Null cell) and `B/U = 2` (the Being cell). vocalize has them as a literal enum —
`model.rs:362` `enum Mixer { Diag(Scan), Rotor(Rotor) }`:
- **`Scan`** (`scan.rs`): `h_t = a⊙h_{t-1} + …`, `a ∈ (0,1)`. Its inverse divides by `a`, so
  reconstruction blows up — `/` **singular**, lossy. This is the **Null cell**.
- **`Rotor`** (`rotor.rs`): SO(2), norm-preserving, exactly invertible. `/` **total**,
  reversible. This is the **Being cell**.

So the model's mixer choice *is* the trinity's two breaks past the throne, and the damped rotor
(`ρ⊙R(θ) + (1−ρ)u`) is literally the Being rotation ⊕ the Null decay composed. Worth naming and
unifying (`Mixer` = the two cells; the throne is the shared identity).

### vs `THE_HASHMAP_PATH.md` (collapse the zoo)
The path's other half is subtraction — collapse the container zoo to one indexed GET. vocalize's
zoo, measured:
- `model.rs:445` `struct Block` — 7 weight structs × 6 blocks = **42** parallel containers.
- `parakeet.rs` — `ConformerLayer` (5 sub-structs) × 17 + the subsampling stem ≈ **~400** parallel
  weight containers; depthwise/bn weights left as raw `Vec`s.
- `whisper_rotor.rs` — three near-identical attention variants (softmax / linear / spinor) each
  reprojecting Q/K/V; `mlp_forward` vs `mlp_row`; `use_vnni` vs `quantise_to_q4_0` iterate the
  same linears twice.

Target (peregrine's `rotor.rs` is the reference): **one flat coordinate-addressed weight store**,
every weight a `w.get(offset)`, layers as offset tables, one `for_each_linear`. Embeddings already
do this (`whisper_rotor.rs` token/pos/head slicing = `id*d`), so the pattern is proven in-repo.

---

## 3. Conversion roadmap (highest leverage first)

**Phase 0 — name the merge (this commit).** `src/trinity.rs` = the working `HashTrinity` (the one
`insert_with`, the four merges, tests mirroring the Lean theorems). `lm.rs` n-gram counts routed
through `insert_with(merge::bu)` — the B/U face named. Behavior-identical (tests green).

**Phase 1 — name the rest of the faces.** Route `decode.rs` (`next`, `action_hist`, `lm_acc`,
`Trie.children`), `ctc.rs` (`occ`), and `engine.rs` (the three caches) through `trinity`. Pure
renaming of merges that already exist — low risk, makes the posture legible, kills the duplicated
`logaddexp`-per-field.

**Phase 2 — collapse the weight zoo to one GET.** `model.rs` `Block` (42 → offset table + one flat
`weights`), then `parakeet.rs` `ConformerLayer` (~400 → `LayerOffsets` + one store). Mirror
peregrine's `Coord`/`layer_off`. This is the big subtraction; do `model.rs` first (smaller, has a
`--logit-match` cross-check to keep it honest).

**Phase 3 — unify the rotor/attention variants.** One `attn_step(mode: Softmax|Linear|Spinor)`
sharing the Q/K/V projection; `Mixer` named as the two cell species; one `for_each_linear` for the
requant passes.

Each phase keeps inference working and is independently committable. The metric is "named and
collapsed onto the path," and the win at the end is the same STT, in our geometry, with the zoo gone.

---

## 4. What landed this commit

- `src/trinity.rs` — the hashmap trinity primitive (mirror of `HashTrinity.lean`); 5 tests
  (`set_member`/`map_lookup`/`count_two`/`graph_edge`/`merge_is_the_only_freedom`).
- `src/lm.rs` — n-gram counting converted to `insert_with(merge::bu)`; the B/U Accumulator face
  named, behavior-identical (4 `lm` tests green).
- This review.

Build + lib tests green (the one pre-existing failure, `audio::tests::dispatcher_decodes_wav_like_hound`,
is a missing `samples/jfk.wav` fixture, unrelated).
