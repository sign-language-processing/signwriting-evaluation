# SignWriting Similarity v3 (`SymbolsDistancesV3`)

`SignWritingSimilarityV3Metric` is a phonologically structured, multi-resolution symbolic similarity metric for SignWriting (FSW / SWU), backed by a parallel Rust kernel (`signwriting_evaluation._similarity_rs.ScorerV3`). It requires no neural encoder over transcriptions and runs at **5–11M single-sign clip-pairs/s** on CPU.

## 1. Key Improvements over v2

1. **Per-class matching & smooth identity curvature**: Replaces `v2`'s sixth-root identity cliff (`x^0.159`) and global cross-class matching with strict within-class matching and class-specific identity curvature.
2. **Phonological symbol weights & tiered facial zones**: Decouples head/face location anchoring from facial identity tiers so unstable mouthing or eyebrow variations do not overwhelm contacts, movement trajectories, or hand-to-head location.
3. **Bounded Lorentzian spatial cost & multiplicative pair similarity**: Replaces `v2`'s unbounded quadratic position error and additive clamping cliff `(d_id + d_pos).min(1)` with a bounded Lorentzian spatial cost combined multiplicatively with identity.
4. **Pure Weighted Soft-F1**: Replaces `v2`'s asymmetric `length_acc^exp_factor` blend (which favored short, sparse signs as hubs) with symmetric Weighted Soft-F1 over matched similarities and class-weighted unexplained residuals.
5. **Fast native Rust multi-sign & timed sequence alignment**: Moves multi-sign sequence scoring, synergy-gated local `1↔2` split-merging, mirror handling, and temporally pruned timed scoring into parallel Rust.

## 2. Formulation

### 2.1 Per-Class Assignment & Multimodal Base-Shape Distance
Symbols are canonicalized (wall/floor plane intersections, heel-of-hand to top-view, ISWA size/plane families) and partitioned into five ISWA 2010 classes: **hands** (`0x100–0x204`), **contact** (`0x205–0x215`), **movement** (`0x216–0x2fe`, grouping finger squeeze/flick with finger hinge), **head/face** (`0x2ff–0x369`), and **torso/other** (`0x36a–0x38b`). Matching runs strictly within each class using closed-form analytical solvers for `1×1`, `1×N`, `N×1`, and `2×2` subproblems and the Hungarian algorithm for larger classes.

Pairwise base-shape distance $d_{\text{shape}}(a, b) \in [0, 1]$ combines four deterministic, precomputed priors via sequential nested interpolation ($d_{\text{name}} \to d_{\text{vis+}} \to d_{\text{ph+}} \to d_{\text{shape}}$):
1. **ISWA name distance** ($0.28$ word Levenshtein + $0.72$ IDF-weighted token cosine over official ISWA names).
2. **Rendered glyph visual distance** ($w_{\text{vis}} = 0.477$): precomputed pixel-space distance over all $652 \times 652$ canonical ISWA glyphs (`glyph_visual_dist_u16.bin`, 415 KB upper-triangle `u16`).
3. **ISWA 2010 phonological taxonomy** ($w_{\text{phono}} = 0.272$ general, $0.338$ movement): 5-finger selection + joint posture for hands; trajectory family, plane, and multiplicity for movements; contact family (touch/grasp/strike/brush/rub) for contacts; for head/face symbols, $d_{\text{shape}} = \max(d_{\text{vis+}}, 0.677 \cdot \mathbf{1}[z_a \neq z_b])$.
4. **3D anatomical handshape distance** ($w_{\text{3D}} = 0.5512$, hands only): precomputed 3D handshape pose distance over all $261 \times 261$ ISWA handshapes (`hand3d_wilor_dist_u16.bin`, 66 KB upper-triangle `u16`).

### 2.2 Multi-Resolution Identity, Orientation, and Spatial Cost
Within each class, smooth normalized identity cost replaces `v2`'s sixth-root cliff:
$$d_{\text{id}}(a, b) = \min\!\Big(1,\; c_{\text{shape}, k}\, d_{\text{shape}}(a, b)^{\alpha_k} + c_{\text{palm}}\, d_{\text{palm}} + c_{\text{plane}}\, d_{\text{plane}} + c_{\text{angle}, k}\, d_{\text{angle}} + c_{\text{size}}\, d_{\text{size}}\Big)$$
with coarse concave curvature for movements ($\alpha_{\text{move}} = 0.51$, $c_{\text{move}} = 0.95$) and high contrast for contacts ($c_{\text{contact}} = 0.961$), versus finer near-linear curvature for handshapes ($\alpha_{\text{hand}} = 0.921$, $c_{\text{hand}} = 0.95$). Hand facing ($0\text{--}5$) decomposes into palm ($\text{facing} \bmod 3$) and wall/floor plane ($\lfloor \text{facing}/3 \rfloor$); movement fills compare modulo $3$ without spurious wall/floor flips; rotations use cyclic 8-way distance plus chirality penalty ($1.2174$).

Spatial displacement uses a bounded Lorentzian cost $d_{\text{pos}}(\Delta x, \Delta y) = \kappa \frac{r^2}{1 + r^2}$ ($\sigma_{\text{pos}} = 42.0$, $\kappa = 0.85$) combined with identity via **smooth multiplicative similarity**:
$$d_{\text{pair}}(a, b) = 1 - (1 - d_{\text{id}}(a, b))(1 - d_{\text{pos}}(a, b))$$
Head/face symbols are anchored spatially on the centroid of matched head symbols ($w_{\text{head-pos}} = 0.90$) while decoupling identity weights into five phonological tiers: **landmarks** (ears/nose, `0.6944`) > **head outline/rims** (`0.299`) > **eyebrows** (`0.212`) > **eyes** (`0.144`) > **mouthing/cheeks** (`0.034`). Secondary surface/dynamics modifiers receive weight `0.35`.

### 2.3 Pure Weighted Soft-F1 & Structural Factors
Each sign pair is scored via pure **Weighted Soft-F1** (using identity-only $\tilde{d}(r, c) = d_{\text{id}}(r, c)$ for matched head pairs and $d_{\text{pair}}(r, c)$ for non-head pairs):
$$S_{\text{base}} = \left[\frac{\sum_{(r,c)\in M} w_{rc}(1 - \tilde{d}(r,c)) - w_{\text{head-pos}}\, d_{\text{pos}}(\Delta\bar{h})}{\sum_{(r,c)\in M} w_{rc} + \alpha_{\text{F1}} \cdot \tfrac{1}{2}(U_{\text{hyp}} + U_{\text{ref}})}\right]_{[0,1]}^{1.45}$$
with $\alpha_{\text{F1}} = 1.109$, contact/movement unexplained multipliers (`1.5593` / `1.15`), implicit-face materialization, and implicit-touch residual discount (`0.235`). Multiplicative structural factors cover collinear $\ge 3$-hand reordering (`2.24`), overlapping z-order, and arrow/facing direction consistency (`0.45` / `0.147`).

When **both** signs form a collinear chain of $\ge 3$ hands (fingerspelling), a **chain-only linear reading-order regularizer** blends ($0.517$) normalized weighted soft Levenshtein similarity over reading-order symbols (zero absolute coordinates), avoiding DP overhead on regular signs while preserving fingerspelling edit-distance correlation.

### 2.4 Multi-Sign Sequences, Timed Alignment & Handedness
Multi-sign clips drop face-only filler segments when manual segments exist. For `1 vs 1` single-sign pairs, the score is the exact single-sign Weighted Soft-F1 score. For multi-sign sequences $(p_1, \dots, p_m)$ and $(g_1, \dots, g_n)$ with per-sign complexity weights $w_i = \max(0.25, \sum_{s \in p_i} w_s)$, v3 uses **Complexity-Weighted Monotonic Soft-Edit (`soft_edit_12`)**:
- A symmetric, order-preserving Needleman–Wunsch Soft-F1 dynamic program normalized by total complexity mass $\frac{1}{2}(W_p + W_g)$:
  - **1:1 substitution** $(i, j)$: contributes $\frac{1}{2}(w^p_i + w^g_j) \cdot S(p_i, g_j)$
  - **Synergy-gated local 2:1 / 1:2 merge**: merges adjacent sign pairs via head-aligned, head-deduplicated bounding-box composition (`smart_merge`, discount `0.92`), admitted only when the merged sign improves over both individual constituents by at least `MERGE_SYNERGY_GATE = 0.05` ($S_{\text{merge}} > \max(S_a, S_b) + 0.05$). This recovers genuine 1-vs.-2 segmentation splits without inflating unrelated pairs.
  - **Insertion / deletion**: skips an unmatched sign with `0` gain, naturally penalizing missing segments, repetitions, and length mismatches.
- **Timing-aware scoring (`score_timed`, `score_timed_all`, `score_timed_all_numpy`)**: accepts sequences of `(fsw_or_swu, start_s, end_s)` segments (multi-sign strings within a segment are evenly subdivided across `[start_s, end_s]`). Each pairwise sign similarity is multiplied by Gaussian temporal proximity $\exp(-\frac{1}{2}(d_t / \sigma)^2)$ over **mean boundary displacement** $d_t = \frac{1}{2}(|s_a - s_b| + |e_a - e_b|) = \max(|\text{mid}_a - \text{mid}_b|,\; \frac{1}{2}|\text{dur}_a - \text{dur}_b|)$ (default `tolerance_s = 2.5`), gently penalizing any timing shift (even within overlap) as well as duration mismatch. Pairs with $d_t > 3.5\sigma$ are **pruned before scoring**, turning $O(MN)$ comparisons on long sequences into near-linear time while disallowing temporally distant alignments, and same-side adjacent 1↔2 merges additionally require the pause between the two segments to satisfy $\text{gap} \le \sigma$. Passing `tolerance_s <= 0` disables temporal gating and reduces to untimed Soft-Edit.

Each clip is scored directly and against its horizontal mirror discounted by `mirror_penalty` (default `0.92`), preserving genuine left-handed signer matches while breaking directional mirror collisions.

### 2.5 When to Use Untimed vs. Timed Scoring

| Scenario | Method | Why |
|---|---|---|
| No timestamps available (FSW/SWU strings only) | `score()` / `score_all()` | Untimed monotonic Soft-Edit aligns sequences by phonological form and sign order alone. |
| **Same exact video** (e.g., evaluating a video-to-SignWriting transcription model against manual annotations, or comparing two annotators on the same recording) | **`score_timed()` / `score_timed_all()`** | Both sequences share a common timeline: temporal gating forbids matching signs far apart in the video, gently penalizes timing drift, and prunes distant pairs before scoring. |
| **Across different videos** (e.g., retrieval / dictionary lookup, clustering within a dataset by label, comparing different signers or signing speeds) | **`score()` / `score_all()`** *(discard timestamps)* | Different recordings have unrelated start offsets, lead-in pauses, and signing rates — comparing timestamps across separate videos would artificially penalize valid matches. |

```python
from signwriting_evaluation.metrics.similarity_v3 import SignWritingSimilarityV3Metric

metric = SignWritingSimilarityV3Metric()

# Untimed: single signs, cross-video retrieval, or inputs without timestamps
s_untimed = metric.score(hyp_fsw, ref_fsw)
mat = metric.score_all_numpy(hyp_list, ref_list)

# Timed: comparing predictions vs. ground truth on the SAME video
hyp_segments = [("M530x538S15a11493x494...", 0.4, 1.2), ("M518x533S1870a489x515...", 1.3, 2.1)]
ref_segments = [("M530x538S15a11493x494...", 0.5, 1.3), ("M518x533S1870a489x515...", 1.4, 2.2)]
s_timed = metric.score_timed(hyp_segments, ref_segments, tolerance_s=2.5)
```

## 3. Built-In Annotation Benchmarks (`v1` vs. `v2` vs. `v3`)

Evaluated on the annotation assets bundled in `assets/annotation/`:

| Benchmark | `v1` | `v2` | `v3` (`SymbolsDistancesV3`) |
|---|---:|---:|---:|
| Human pairwise preferences (`preferences.jsonl`, $n=101$) | 92.1% | 88.1% | **88.1%** (89/101) |
| Human triplets (`triplet_pairs.jsonl`, $n=48$) | 91.7% | 95.8% | **95.8%** (46/48) |
| Same / variation / mirror / different Spearman $\rho$ (`same_pairs.jsonl`) | −0.105 | −0.114 | **+0.247** |

## 4. Regenerating Precomputed Data Tables

Both binary lookup tables in `signwriting_similarity_rs/data/` can be reproduced or verified byte-for-byte with [build_tables.py](build_tables.py):

- `signwriting_similarity_rs/data/glyph_visual_dist_u16.bin`: rendered pairwise pixel cosine distance across all 652 canonical ISWA base symbols (`32×32` centered glyphs with `GaussianBlur(radius=0.6)`, `[2 * stroke, fill]` features, symmetric upper triangle quantized to `<u2`).
- `signwriting_similarity_rs/data/hand3d_wilor_dist_u16.bin`: 3D anatomical handshape distance across the 261 ISWA handshapes (`0x100–0x204`, symmetric upper triangle quantized to `<u2`), built from the WiLoR submission (`benchmark/systems/wilor/cvpr2025.npy` & `cvpr2025_mano.npz`) in [sign-language-processing/3d-hands-benchmark](https://github.com/sign-language-processing/3d-hands-benchmark).

```bash
# Regenerate or verify both tables (fetches WiLoR poses from 3d-hands-benchmark or --benchmark-dir)
python -m signwriting_evaluation.metrics.similarity_v3.build_tables --all --verify
```
