#![allow(clippy::useless_conversion)]
// Rust kernel for SignWriting Similarity v3 (SymbolsDistancesV3).
//
// Multi-resolution phonological Weighted Soft-F1 symbolic distance with:
//   - Smooth multiplicative pair similarity: 1 - (1 - d_id)(1 - d_pos)
//   - Blended base-shape distance: ISWA name Levenshtein + IDF token cosine + rendered glyph visual
//     distance + ISWA 2010 phonological taxonomy + 3D WiLoR handshape anatomical distance
//   - Per-class optimal assignment (analytical 1xN / Nx1 / 2x2 fast paths + Hungarian fallback)
//   - Head-centroid spatial anchor decoupling noisy facial-expression identity from head location
//   - Hierarchical facial-zone weights (landmarks > eyebrows > eyes > mouthing) & modifier weights
//   - Chain-only linear reading-order regularizer for >=3-hand collinear fingerspelling sequences
//   - Multi-sign clip aggregation (complexity-weighted Monotonic Soft-Edit + synergy-gated 1<->2 merge,
//     plus temporally-pruned timed alignment)
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::OnceLock;

// ---- v3 constants (see similarity_v3.md for formulation) ----
const CLASS_WEIGHTS: [f64; 5] = [1.0, 0.578, 0.685, 0.299, 0.6];
const FACE_LANDMARK_WEIGHT: f64 = 0.6944;
const EYEBROW_WEIGHT: f64 = 0.212;
const EYE_WEIGHT: f64 = 0.144;
const MOUTH_WEIGHT: f64 = 0.034;
const FACE_ZONE_PENALTY: f64 = 0.677;
const MODIFIER_WEIGHT: f64 = 0.35;

const NAME_IDF_WEIGHT: f64 = 0.72;
const VISUAL_DIST_WEIGHT: f64 = 0.477;
const PHONO_DIST_WEIGHT: f64 = 0.272;
const MOVE_PHONO_WEIGHT: f64 = 0.338;
const HAND3D_WILOR_WEIGHT: f64 = 0.5512;

const C_SHAPE: f64 = 0.8149;
const C_SHAPE_HAND: f64 = 0.95;
const C_SHAPE_CONTACT: f64 = 0.961;
const C_SHAPE_MOVE: f64 = 0.95;
const SHAPE_POW: f64 = 0.706;
const SHAPE_POW_HAND: f64 = 0.921;
const SHAPE_POW_MOVE: f64 = 0.51;
const C_PALM: f64 = 0.195;
const C_PLANE: f64 = 0.05;
const C_ANGLE: f64 = 0.35;
const C_ANGLE_MOVE: f64 = 0.376;
const C_SIZE: f64 = 0.093;
const CHIRALITY_PENALTY: f64 = 1.2174;

const POSITION_SCALE: f64 = 42.0;
const INV_POS_SCALE_SQ: f64 = 1.0 / (POSITION_SCALE * POSITION_SCALE);
const POS_CAP: f64 = 0.85;
const HEAD_POS_WEIGHT: f64 = 0.9;

const SOFT_F1_ALPHA: f64 = 1.109;
const TOUCH_PENALTY: f64 = 1.5593;
const MOVE_PENALTY: f64 = 1.15;
const IMPLICIT_TOUCH_DISCOUNT: f64 = 0.235;
const SCORE_POWER: f64 = 1.45;

const REORDERING_WEIGHT: f64 = 2.24;
const REORDERING_MIN_HANDS: usize = 3;
const REORDERING_COLLINEARITY: f64 = 0.85;
const MOVEMENT_WEIGHT: f64 = 0.45;
const ARROW_DIR_WEIGHT: f64 = 0.147;
const ARROW_DIR_MAX_ND: f64 = 0.4;
const LINEAR_SEQ_CHAIN_BOOST: f64 = 0.517;
const LINEAR_SEQ_POW: f64 = 1.152;

const MERGE_DISCOUNT: f64 = 0.92;
const MERGE_SYNERGY_GATE: f64 = 0.05;
const TIMED_PRUNE_SIGMAS: f64 = 3.5;

#[derive(Clone, Copy)]
struct Sym {
    shape: u32,
    facing: u8,
    angle: u8,
    size_index: u8,
    class: i32,
    is_facial_expr: bool,
    nidx: i32,
    head_rim: bool,
    sw: f64,
    sh: f64,
    x: f64,
    y: f64,
}

struct V3Data {
    facial_scale: f64,
    overlap_weight: f64,
    overlap_fraction: f64,
    touch_tolerance: f64,
    face_sym: Sym,
    face_shift: f64,
    classes: Vec<(u32, u32)>,
    hand_class: i32,
    head_class: i32,
    contact_class: i32,
    head_rim: (u32, u32),
    size_canon: FxHashMap<u32, (u32, u8)>,
    plane_canon: FxHashMap<u32, u32>,
    heel_to_top: FxHashMap<(u32, u8, u8), (u32, u8, u8)>,
    variant_canonical: FxHashMap<(u8, u8), (u8, u8)>,
    plane_angles: [bool; 16],
    shape_idx: FxHashMap<u32, u32>,
    name_n: usize,
    nd_tbl: Vec<f32>,
    sizes: FxHashMap<u32, (f64, f64)>,
}

static V3_DATA: OnceLock<V3Data> = OnceLock::new();

fn unpack_u16_triu(bytes: &[u8], n: usize) -> Vec<f64> {
    let mut mat = vec![0.0f64; n * n];
    let mut k = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = u16::from_le_bytes([bytes[k], bytes[k + 1]]) as f64 / 65535.0;
            k += 2;
            mat[i * n + j] = v;
            mat[j * n + i] = v;
        }
    }
    mat
}

fn tokenize(name: &str) -> Vec<String> {
    name.split_whitespace()
        .map(|t| t.trim_matches(',').to_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

fn word_lev(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return if a != b { 1.0 } else { 0.0 };
    }
    let (n, m) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        for j in 1..=m {
            let sub = prev[j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(sub);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m] as f64 / n.max(m) as f64
}

fn hand_phono_features(shape: u32, name_lower: &str) -> ([f64; 5], u8) {
    let mut f = if shape <= 0x10d {
        [0.0, 1.0, 0.0, 0.0, 0.0]
    } else if shape <= 0x11d {
        [0.0, 1.0, 1.0, 0.0, 0.0]
    } else if shape <= 0x143 {
        [1.0, 1.0, 1.0, 0.0, 0.0]
    } else if shape <= 0x14b {
        [0.0, 1.0, 1.0, 1.0, 1.0]
    } else if shape <= 0x185 {
        [1.0, 1.0, 1.0, 1.0, 1.0]
    } else if shape <= 0x18d {
        [0.0, 1.0, 1.0, 1.0, 0.0]
    } else if shape <= 0x1aa {
        let mut v = [0.0, 0.0, 0.0, 0.0, 1.0];
        if name_lower.contains("thumb") { v[0] = 1.0; }
        if name_lower.contains("index") { v[1] = 1.0; }
        if name_lower.contains("middle") { v[2] = 1.0; }
        if name_lower.contains("ring") { v[3] = 1.0; }
        v
    } else if shape <= 0x1c3 {
        let mut v = [0.0, 0.0, 0.0, 1.0, 0.0];
        if name_lower.contains("thumb") { v[0] = 1.0; }
        if name_lower.contains("index") { v[1] = 1.0; }
        if name_lower.contains("middle") { v[2] = 1.0; }
        if name_lower.contains("baby") { v[4] = 1.0; }
        v
    } else if shape <= 0x1db {
        let mut v = [0.0, 0.0, 1.0, 0.0, 0.0];
        if name_lower.contains("thumb") { v[0] = 1.0; }
        if name_lower.contains("index") { v[1] = 1.0; }
        if name_lower.contains("ring") { v[3] = 1.0; }
        if name_lower.contains("baby") { v[4] = 1.0; }
        v
    } else if shape <= 0x1f4 {
        [1.0, 1.0, 0.0, 0.0, 0.0]
    } else if shape >= 0x203 {
        [0.0, 0.0, 0.0, 0.0, 0.0]
    } else {
        [1.0, 0.0, 0.0, 0.0, 0.0]
    };
    if shape <= 0x11d && name_lower.contains("thumb") {
        f[0] = 0.5;
    }
    let posture = if name_lower.contains("fist") || name_lower.contains("circle") || name_lower.contains("closed") {
        3u8
    } else if name_lower.contains("hinge")
        || name_lower.contains("bent")
        || name_lower.contains("hook")
        || name_lower.contains("claw")
        || name_lower.contains("angle")
        || name_lower.contains("crossed")
    {
        2u8
    } else if name_lower.contains("cup") || name_lower.contains("curve") || name_lower.contains("oval") {
        1u8
    } else {
        0u8
    };
    (f, posture)
}

fn move_phono_features(shape: u32, name_lower: &str) -> (u8, u8, u8) {
    let traj = if shape <= 0x229 {
        0u8
    } else if name_lower.contains("circle") || name_lower.contains("spiral") || name_lower.contains("loop") {
        4u8
    } else if name_lower.contains("rotation") {
        5u8
    } else if name_lower.contains("shaking") || name_lower.contains("zigzag") {
        6u8
    } else if name_lower.contains("curve") || name_lower.contains("hump") || name_lower.contains("wave") {
        3u8
    } else if name_lower.contains("wrist")
        || name_lower.contains("hinge")
        || name_lower.contains("bend")
        || name_lower.contains("corner")
    {
        2u8
    } else if shape >= 0x2f7 {
        7u8
    } else {
        1u8
    };
    let plane = if name_lower.contains("floor") {
        1u8
    } else if name_lower.contains("diagonal") {
        2u8
    } else if name_lower.contains("ceiling") || name_lower.contains("chest") {
        3u8
    } else {
        0u8
    };
    let mult = if name_lower.contains("triple") || name_lower.contains("alternating") {
        2u8
    } else if name_lower.contains("double") {
        1u8
    } else {
        0u8
    };
    (traj, plane, mult)
}

#[inline]
fn contact_family(shape: u32) -> u8 {
    match shape {
        0x205..=0x207 => 0,
        0x208..=0x20a => 1,
        0x20b..=0x20d => 2,
        0x20e..=0x210 => 3,
        0x211..=0x213 => 4,
        0x214..=0x215 => 5,
        0x216..=0x21a => 6,
        _ => 7,
    }
}

fn compute_phono_pair_dist(sa: u32, na: &str, sb: u32, nb: &str) -> f64 {
    if sa == sb {
        return 0.0;
    }
    if sa <= 0x204 && sb <= 0x204 {
        let (fa, pa) = hand_phono_features(sa, na);
        let (fb, pb) = hand_phono_features(sb, nb);
        let (mut diff, mut union) = (0.0, 0.0);
        for k in 0..5 {
            diff += (fa[k] - fb[k]).abs();
            union += fa[k].max(fb[k]);
        }
        let finger_d = if union > 1e-6 { diff / union } else { 0.0 };
        let posture_d = ((pa as i32 - pb as i32).abs() as f64) / 3.0;
        return (0.72 * finger_d + 0.28 * posture_d).clamp(0.0, 1.0);
    }
    if (0x205..=0x220).contains(&sa) && (0x205..=0x220).contains(&sb) {
        return if contact_family(sa) == contact_family(sb) { 0.15 } else { 0.85 };
    }
    if ((0x216..=0x220).contains(&sa) && (0x221..=0x229).contains(&sb))
        || ((0x216..=0x220).contains(&sb) && (0x221..=0x229).contains(&sa))
    {
        return 0.35;
    }
    if (0x221..=0x2fe).contains(&sa) && (0x221..=0x2fe).contains(&sb) {
        let (ta, pa, ma) = move_phono_features(sa, na);
        let (tb, pb, mb) = move_phono_features(sb, nb);
        let td = if ta == tb {
            0.0
        } else if (ta == 1 && tb == 2)
            || (ta == 2 && tb == 1)
            || (ta == 3 && tb == 4)
            || (ta == 4 && tb == 3)
            || (ta == 4 && tb == 5)
            || (ta == 5 && tb == 4)
        {
            0.45
        } else {
            1.0
        };
        let pd = if pa == pb { 0.0 } else { 1.0 };
        let md = ((ma as i32 - mb as i32).abs() as f64) / 2.0;
        return (0.60 * td + 0.25 * pd + 0.15 * md).clamp(0.0, 1.0);
    }
    1.0
}

#[inline]
fn face_zone(shape: u32) -> u8 {
    if (0x2ff..=0x309).contains(&shape) {
        0 // Head outline, rims, head movement, face direction
    } else if (0x30a..=0x313).contains(&shape) {
        1 // Eyebrows & forehead
    } else if (0x314..=0x329).contains(&shape) {
        2 // Eyes, eyelashes, eyegaze
    } else if (0x330..=0x334).contains(&shape) {
        3 // Ears & nose (facial location landmarks)
    } else {
        4 // Cheeks, air, breath, mouth, lips, tongue, teeth, jaw
    }
}

#[inline]
fn class_of_raw(classes: &[(u32, u32)], shape: u32) -> i32 {
    if (0x216..=0x220).contains(&shape) {
        return 2; // Finger squeeze/flick grouped with finger movements
    }
    for (i, &(s, e)) in classes.iter().enumerate() {
        if shape >= s && shape < e {
            return i as i32;
        }
    }
    -1
}

fn load_v3_data() -> V3Data {
    let v: serde_json::Value = serde_json::from_str(include_str!("../data/rust_data.json")).unwrap();
    let ew = &v["error_weight"];
    let p = &v["params"];
    let classes: Vec<(u32, u32)> = v["classes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c[0].as_u64().unwrap() as u32, c[1].as_u64().unwrap() as u32))
        .collect();
    let hand_class = v["hand_class"].as_i64().unwrap() as i32;
    let head_class = v["head_class"].as_i64().unwrap() as i32;
    let contact_class = v["contact_class"].as_i64().unwrap() as i32;
    let facial_scale = ew["facial_scale"].as_f64().unwrap();

    let names = v["names"].as_object().unwrap();
    let mut shapes: Vec<u32> = names.keys().map(|k| u32::from_str_radix(k, 16).unwrap()).collect();
    shapes.sort_unstable();
    let name_n = shapes.len();
    let mut shape_idx = FxHashMap::default();
    let mut toks: Vec<Vec<String>> = Vec::with_capacity(name_n);
    let mut lower_names: Vec<String> = Vec::with_capacity(name_n);
    for (i, &s) in shapes.iter().enumerate() {
        shape_idx.insert(s, i as u32);
        let raw_name = names[&format!("{:x}", s)].as_str().unwrap();
        toks.push(tokenize(raw_name));
        lower_names.push(raw_name.to_lowercase());
    }

    // IDF-weighted token cosine vectors over ISWA names
    let mut df: FxHashMap<String, f64> = FxHashMap::default();
    for ts in &toks {
        let mut uniq: Vec<&String> = ts.iter().collect();
        uniq.sort_unstable();
        uniq.dedup();
        for t in uniq {
            *df.entry(t.clone()).or_insert(0.0) += 1.0;
        }
    }
    let mut vocab: FxHashMap<String, usize> = FxHashMap::default();
    let mut idf_w: Vec<f64> = Vec::new();
    for (tok, c) in &df {
        let idx = vocab.len();
        vocab.insert(tok.clone(), idx);
        idf_w.push(((name_n as f64 + 1.0) / (*c + 1.0)).ln() + 1.0);
    }
    let mut tfidf_vecs: Vec<Vec<(usize, f64)>> = Vec::with_capacity(name_n);
    for ts in &toks {
        let mut counts: FxHashMap<usize, f64> = FxHashMap::default();
        for t in ts {
            let vi = vocab[t];
            *counts.entry(vi).or_insert(0.0) += idf_w[vi];
        }
        let norm = counts.values().map(|x| x * x).sum::<f64>().sqrt();
        let mut vec: Vec<(usize, f64)> = if norm > 1e-12 {
            counts.into_iter().map(|(k, val)| (k, val / norm)).collect()
        } else {
            Vec::new()
        };
        vec.sort_unstable_by_key(|&(k, _)| k);
        tfidf_vecs.push(vec);
    }

    // Unpack compact u16 upper-triangle visual glyph [652x652] and 3D WiLoR handshape [261x261] tables
    let visual_dist = unpack_u16_triu(include_bytes!("../data/glyph_visual_dist_u16.bin"), name_n);
    let hand3d_wilor = unpack_u16_triu(include_bytes!("../data/hand3d_wilor_dist_u16.bin"), 261);

    // Precompute the final blended [name_n x name_n] base-shape distance table ONCE at startup
    let shape_classes: Vec<i32> = shapes.iter().map(|&sh| class_of_raw(&classes, sh)).collect();
    let mut nd_tbl = vec![1.0f32; name_n * name_n];
    for i in 0..name_n {
        nd_tbl[i * name_n + i] = 0.0;
        let sa = shapes[i];
        let ca = shape_classes[i];
        for j in (i + 1)..name_n {
            let sb = shapes[j];
            let cb = shape_classes[j];
            if ca != cb {
                continue;
            }
            let lev = word_lev(&toks[i], &toks[j]);
            let (a, b) = (&tfidf_vecs[i], &tfidf_vecs[j]);
            let (mut ia, mut ib, mut dot) = (0, 0, 0.0);
            while ia < a.len() && ib < b.len() {
                if a[ia].0 == b[ib].0 {
                    dot += a[ia].1 * b[ib].1;
                    ia += 1;
                    ib += 1;
                } else if a[ia].0 < b[ib].0 {
                    ia += 1;
                } else {
                    ib += 1;
                }
            }
            let idf_d = (1.0 - dot).clamp(0.0, 1.0);
            let name_d = (1.0 - NAME_IDF_WEIGHT) * lev + NAME_IDF_WEIGHT * idf_d;
            let cell = i * name_n + j;
            let base_d = (1.0 - VISUAL_DIST_WEIGHT) * name_d + VISUAL_DIST_WEIGHT * visual_dist[cell];

            let with_phono = if ca == head_class {
                if face_zone(sa) != face_zone(sb) {
                    base_d.max(FACE_ZONE_PENALTY)
                } else {
                    base_d
                }
            } else {
                let pw = if ca == 2 { MOVE_PHONO_WEIGHT } else { PHONO_DIST_WEIGHT };
                let ph = compute_phono_pair_dist(sa, &lower_names[i], sb, &lower_names[j]);
                (1.0 - pw) * base_d + pw * ph
            };

            let raw = if ca == hand_class && (0x100..=0x204).contains(&sa) && (0x100..=0x204).contains(&sb) {
                let hcell = (sa - 0x100) as usize * 261 + (sb - 0x100) as usize;
                (1.0 - HAND3D_WILOR_WEIGHT) * with_phono + HAND3D_WILOR_WEIGHT * hand3d_wilor[hcell]
            } else {
                with_phono
            };

            let final_d = (if ca == head_class { raw * facial_scale } else { raw }) as f32;
            nd_tbl[i * name_n + j] = final_d;
            nd_tbl[j * name_n + i] = final_d;
        }
    }

    let mut size_canon = FxHashMap::default();
    for (k, val) in v["size_canon"].as_object().unwrap() {
        let a = val.as_array().unwrap();
        size_canon.insert(
            u32::from_str_radix(k, 16).unwrap(),
            (a[0].as_u64().unwrap() as u32, a[1].as_u64().unwrap() as u8),
        );
    }
    let mut plane_canon = FxHashMap::default();
    for (k, val) in v["plane_canon"].as_object().unwrap() {
        plane_canon.insert(u32::from_str_radix(k, 16).unwrap(), val.as_u64().unwrap() as u32);
    }
    let mut heel_to_top = FxHashMap::default();
    for (k, val) in v["heel_to_top"].as_object().unwrap() {
        let q: Vec<u32> = k.split(',').map(|x| u32::from_str_radix(x, 16).unwrap()).collect();
        let a = val.as_array().unwrap();
        heel_to_top.insert(
            (q[0], q[1] as u8, q[2] as u8),
            (
                a[0].as_u64().unwrap() as u32,
                a[1].as_u64().unwrap() as u8,
                a[2].as_u64().unwrap() as u8,
            ),
        );
    }
    let mut variant_canonical = FxHashMap::default();
    for pair in v["wall_floor"].as_array().unwrap() {
        let pp = pair.as_array().unwrap();
        let a = (pp[0][0].as_u64().unwrap() as u8, pp[0][1].as_u64().unwrap() as u8);
        let b = (pp[1][0].as_u64().unwrap() as u8, pp[1][1].as_u64().unwrap() as u8);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        variant_canonical.insert(hi, lo);
    }
    let mut plane_angles = [false; 16];
    for x in v["plane_intersection_angles"].as_array().unwrap() {
        plane_angles[x.as_u64().unwrap() as usize] = true;
    }
    let sizes_v: serde_json::Value = serde_json::from_str(include_str!("../data/sizes.json")).unwrap();
    let mut sizes = FxHashMap::default();
    for (k, val) in sizes_v.as_object().unwrap() {
        let a = val.as_array().unwrap();
        sizes.insert(
            u32::from_str_radix(k, 16).unwrap(),
            (a[0].as_f64().unwrap(), a[1].as_f64().unwrap()),
        );
    }
    let face_pos = p["implicit_face_position"].as_array().unwrap();
    let (fx, fy) = (face_pos[0].as_f64().unwrap(), face_pos[1].as_f64().unwrap());
    let face_shape = 0x2ffu32;
    let (fsw_w, fsw_h) = sizes.get(&0x2ff00).copied().unwrap_or((0.0, 0.0));
    let face_sym = Sym {
        shape: face_shape,
        facing: 0,
        angle: 0,
        size_index: 0,
        class: head_class,
        is_facial_expr: false,
        nidx: shape_idx.get(&face_shape).map(|&i| i as i32).unwrap_or(-1),
        head_rim: false,
        sw: fsw_w,
        sh: fsw_h,
        x: fx,
        y: fy,
    };

    V3Data {
        facial_scale,
        overlap_weight: p["overlap_weight"].as_f64().unwrap(),
        overlap_fraction: p["overlap_fraction"].as_f64().unwrap(),
        touch_tolerance: p["touch_tolerance"].as_f64().unwrap(),
        face_sym,
        face_shift: p["implicit_face_shift"].as_f64().unwrap(),
        classes,
        hand_class,
        head_class,
        contact_class,
        head_rim: (
            v["head_rim"][0].as_u64().unwrap() as u32,
            v["head_rim"][1].as_u64().unwrap() as u32,
        ),
        size_canon,
        plane_canon,
        heel_to_top,
        variant_canonical,
        plane_angles,
        shape_idx,
        name_n,
        nd_tbl,
        sizes,
    }
}

fn v3_data() -> &'static V3Data {
    V3_DATA.get_or_init(load_v3_data)
}

#[inline]
fn sym_weight(s: &Sym) -> f64 {
    if s.is_facial_expr {
        return match face_zone(s.shape) {
            1 => EYEBROW_WEIGHT,
            2 => EYE_WEIGHT,
            3 => FACE_LANDMARK_WEIGHT,
            _ => MOUTH_WEIGHT,
        };
    }
    if (0x214..=0x215).contains(&s.shape) || (0x2f7..=0x2fe).contains(&s.shape) {
        return MODIFIER_WEIGHT;
    }
    if s.class >= 0 && (s.class as usize) < 5 {
        CLASS_WEIGHTS[s.class as usize]
    } else {
        1.0
    }
}

fn parse_sign(d: &V3Data, fsw: &str) -> Vec<Sym> {
    let b = fsw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'S' && i + 6 <= b.len() && b[i + 1..i + 6].iter().all(|c| c.is_ascii_hexdigit()) {
            let mut j = i + 6;
            let x0 = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j < b.len() && b[j] == b'x' && j > x0 {
                let x: f64 = fsw[x0..j].parse().unwrap_or(0.0);
                j += 1;
                let y0 = j;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                let y: f64 = fsw[y0..j].parse().unwrap_or(0.0);
                if !x.is_finite() || !y.is_finite() {
                    i = j;
                    continue;
                }
                let raw5 = u32::from_str_radix(&fsw[i + 1..i + 6], 16).unwrap();
                let key = &fsw[i..i + 6];
                let kb = key.as_bytes();
                let mut shape = u32::from_str_radix(&key[1..4], 16).unwrap();
                let mut facing = (kb[4] as char).to_digit(16).unwrap() as u8;
                let mut angle = (kb[5] as char).to_digit(16).unwrap() as u8;
                if let Some(&(s, f, a)) = d.heel_to_top.get(&(shape, facing, angle)) {
                    shape = s;
                    facing = f;
                    angle = a;
                }
                if class_of_raw(&d.classes, shape) == d.hand_class {
                    if let Some(&(f, a)) = d.variant_canonical.get(&(facing, angle)) {
                        facing = f;
                        angle = a;
                    }
                }
                let mut size_index = 0u8;
                if let Some(&(rep, si)) = d.size_canon.get(&shape) {
                    shape = rep;
                    size_index = si;
                }
                if d.plane_angles[angle as usize] {
                    if let Some(&rep) = d.plane_canon.get(&shape) {
                        shape = rep;
                    }
                }
                let (sw, sh) = d.sizes.get(&raw5).copied().unwrap_or((0.0, 0.0));
                out.push(Sym {
                    shape,
                    facing,
                    angle,
                    size_index,
                    class: class_of_raw(&d.classes, shape),
                    is_facial_expr: (0x30a..0x36a).contains(&shape),
                    nidx: d.shape_idx.get(&shape).map(|&idx| idx as i32).unwrap_or(-1),
                    head_rim: shape >= d.head_rim.0 && shape < d.head_rim.1,
                    sw,
                    sh,
                    x,
                    y,
                });
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

#[inline]
fn cyclic_angle_diff(a: u8, b: u8) -> f64 {
    let (ca, ra) = (a / 8, (a % 8) as i32);
    let (cb, rb) = (b / 8, (b % 8) as i32);
    let diff = (ra - rb).abs();
    let rot8 = diff.min(8 - diff) as f64;
    if ca == cb {
        rot8
    } else {
        CHIRALITY_PENALTY + rot8
    }
}

#[inline]
fn nd_lookup(d: &V3Data, a: &Sym, b: &Sym) -> f64 {
    if a.shape == b.shape {
        0.0
    } else if a.nidx >= 0 && b.nidx >= 0 {
        d.nd_tbl[a.nidx as usize * d.name_n + b.nidx as usize] as f64
    } else if a.class == d.head_class && b.class == d.head_class {
        d.facial_scale
    } else {
        1.0
    }
}

#[inline]
fn identity_cost(d: &V3Data, a: &Sym, b: &Sym) -> f64 {
    if a.class < 0 || b.class < 0 || a.class != b.class {
        return 1.0;
    }
    let nd = nd_lookup(d, a, b);
    let c_shape_eff = if a.class == d.hand_class {
        C_SHAPE_HAND
    } else if a.class == d.contact_class {
        C_SHAPE_CONTACT
    } else if a.class == 2 {
        C_SHAPE_MOVE
    } else {
        C_SHAPE
    };
    let shape_pow_eff = if a.class == d.hand_class {
        SHAPE_POW_HAND
    } else if a.class == 2 {
        SHAPE_POW_MOVE
    } else {
        SHAPE_POW
    };
    let shape_term = if nd <= 0.0 { 0.0 } else { c_shape_eff * nd.powf(shape_pow_eff) };

    let (palm_d, plane_d) = if a.class == d.hand_class {
        let pa = (a.facing % 3) as i32;
        let pb = (b.facing % 3) as i32;
        let pla = a.facing / 3;
        let plb = b.facing / 3;
        ((pa - pb).abs() as f64 * 0.5, if pla != plb { 1.0 } else { 0.0 })
    } else if a.class == 2 {
        let fa = (a.facing % 3) as i32;
        let fb = (b.facing % 3) as i32;
        let df_norm = if fa == fb {
            0.0
        } else if fa == 2 || fb == 2 {
            0.5
        } else {
            1.0
        };
        (df_norm, 0.0)
    } else {
        let df_norm = (a.facing as f64 - b.facing as f64).abs() * 0.2;
        let pl = if (a.facing > 2) != (b.facing > 2) { 1.0 } else { 0.0 };
        (df_norm, pl)
    };

    let da = if a.angle == b.angle { 0.0 } else { cyclic_angle_diff(a.angle, b.angle) };
    let angle_d = (da / (4.0 + CHIRALITY_PENALTY)).min(1.0);
    let size_d = if a.shape == b.shape {
        (a.size_index as f64 - b.size_index as f64).abs() / 3.0
    } else {
        0.0
    };
    let c_angle_eff = if a.class == 2 { C_ANGLE_MOVE } else { C_ANGLE };
    (shape_term + C_PALM * palm_d + C_PLANE * plane_d + c_angle_eff * angle_d + C_SIZE * size_d).min(1.0)
}

#[inline]
fn pos_cost(dx: f64, dy: f64) -> f64 {
    let r2 = (dx * dx + dy * dy) * INV_POS_SCALE_SQ;
    POS_CAP * r2 / (1.0 + r2)
}

#[inline]
fn pair_cost(id_cost: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let ic = id_cost.min(1.0);
    let pc = pos_cost(ax - bx, ay - by).min(1.0);
    ic + pc - ic * pc
}

#[derive(Default)]
struct HungarianBuffers {
    u: Vec<f64>,
    v: Vec<f64>,
    minv: Vec<f64>,
    p: Vec<usize>,
    way: Vec<usize>,
    used: Vec<bool>,
    rc: Vec<usize>,
}

#[derive(Default)]
struct Scratch {
    sub_cost: Vec<f64>,
    sub_id: Vec<f64>,
    hungarian: HungarianBuffers,
    matched: Vec<(usize, usize, f64, f64)>,
    taken: Vec<bool>,
    w: Vec<f64>,
    hp: Vec<(f64, f64)>,
    rp: Vec<(f64, f64)>,
    hpr: Vec<f64>,
    rpr: Vec<f64>,
    dp_prev: Vec<f64>,
    dp_cur: Vec<f64>,
}

fn reset<T: Clone>(buf: &mut Vec<T>, len: usize, val: T) {
    buf.clear();
    buf.resize(len, val);
}

fn hungarian(cost: &[f64], n: usize, buf: &mut HungarianBuffers) {
    reset(&mut buf.u, n + 1, 0.0);
    reset(&mut buf.v, n + 1, 0.0);
    reset(&mut buf.p, n + 1, 0);
    reset(&mut buf.way, n + 1, 0);
    for i in 1..=n {
        buf.p[0] = i;
        let mut j0 = 0usize;
        reset(&mut buf.minv, n + 1, f64::INFINITY);
        reset(&mut buf.used, n + 1, false);
        loop {
            buf.used[j0] = true;
            let i0 = buf.p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !buf.used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - buf.u[i0] - buf.v[j];
                    if cur < buf.minv[j] {
                        buf.minv[j] = cur;
                        buf.way[j] = j0;
                    }
                    if buf.minv[j] < delta {
                        delta = buf.minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if buf.used[j] {
                    buf.u[buf.p[j]] += delta;
                    buf.v[j] -= delta;
                } else {
                    buf.minv[j] -= delta;
                }
            }
            j0 = j1;
            if buf.p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = buf.way[j0];
            buf.p[j0] = buf.p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    reset(&mut buf.rc, n, 0);
    for j in 1..=n {
        if buf.p[j] > 0 {
            buf.rc[buf.p[j] - 1] = j - 1;
        }
    }
}

fn centroid(s: &[Sym]) -> (f64, f64) {
    let n = s.len() as f64;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    (s.iter().map(|p| p.x).sum::<f64>() / n, s.iter().map(|p| p.y).sum::<f64>() / n)
}

fn principal_axis_with_collinearity(pts: &[(f64, f64)]) -> Option<((f64, f64), f64)> {
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for &(x, y) in pts {
        cxx += x * x;
        cxy += x * y;
        cyy += y * y;
    }
    let tr = cxx + cyy;
    if tr <= 1e-12 {
        return None;
    }
    let diff = cxx - cyy;
    let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
    let lam1 = 0.5 * (tr + disc);
    let collinearity = lam1 / tr;
    let (vx, vy) = if cxy.abs() > 1e-12 {
        (lam1 - cyy, cxy)
    } else if cxx >= cyy {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let n = (vx * vx + vy * vy).sqrt();
    Some(((vx / n, vy / n), collinearity))
}

fn discordant_fraction(
    hp: &[(f64, f64)],
    rp: &[(f64, f64)],
    axis: (f64, f64),
    w: &[f64],
    hpr: &mut Vec<f64>,
    rpr: &mut Vec<f64>,
) -> f64 {
    hpr.clear();
    hpr.extend(hp.iter().map(|&(x, y)| x * axis.0 + y * axis.1));
    rpr.clear();
    rpr.extend(rp.iter().map(|&(x, y)| x * axis.0 + y * axis.1));
    let n = hp.len();
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..n {
        for j in (i + 1)..n {
            let ho = hpr[i] - hpr[j];
            let ro = rpr[i] - rpr[j];
            if ho.abs() > 1e-6 && ro.abs() > 1e-6 {
                let pw = w[i] * w[j];
                den += pw;
                if ho.signum() != ro.signum() {
                    num += pw;
                }
            }
        }
    }
    if den == 0.0 { 0.0 } else { num / den }
}

fn hand_contact_count(d: &V3Data, s: &[Sym]) -> i64 {
    let n = s.len();
    let mut cnt = 0i64;
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (&s[i], &s[j]);
            let gap_x = a.x.max(b.x) - (a.x + a.sw).min(b.x + b.sw);
            let gap_y = a.y.max(b.y) - (a.y + a.sh).min(b.y + b.sh);
            let touching = gap_x.max(0.0).max(gap_y.max(0.0)) <= d.touch_tolerance;
            let ah = a.class == d.hand_class;
            let bh = b.class == d.hand_class;
            let involved = (ah && (bh || b.class == d.head_class)) || (bh && a.class == d.head_class);
            if touching && involved {
                cnt += 1;
            }
        }
    }
    cnt
}

fn implicit_classes(d: &V3Data, s: &[Sym]) -> (i64, i64) {
    let head = if s.iter().any(|x| x.class == d.head_class) { 0 } else { 1 };
    let contact = s.iter().filter(|x| x.head_rim).count() as i64 + hand_contact_count(d, s);
    (head, contact)
}

#[inline]
fn overlap(d: &V3Data, a: &Sym, b: &Sym) -> bool {
    let ox = ((a.x + a.sw).min(b.x + b.sw) - a.x.max(b.x)).max(0.0);
    let oy = ((a.y + a.sh).min(b.y + b.sh) - a.y.max(b.y)).max(0.0);
    ox * oy >= d.overlap_fraction * (a.sw * a.sh).min(b.sw * b.sh)
}

struct Form {
    syms: Vec<Sym>,
    ids: Vec<u32>,
    weights: Vec<f64>,
    cx: Vec<f64>,
    cy: Vec<f64>,
    is_implicit_touch: Vec<bool>,
    leftover_base_w: Vec<f64>,
    class_buckets: [Vec<usize>; 5],
    linear_order: Vec<usize>,
    linear_w: Vec<f64>,
    linear_class: Vec<i32>,
    linear_wsum: f64,
    is_linear_chain: bool,
    implicit: (i64, i64),
    weight_sum: f64,
}

fn is_hand_linear_chain(d: &V3Data, syms: &[Sym]) -> bool {
    let mut pts: Vec<(f64, f64)> = syms
        .iter()
        .filter(|s| s.class == d.hand_class)
        .map(|s| (s.x + 0.5 * s.sw, s.y + 0.5 * s.sh))
        .collect();
    if pts.len() < 3 {
        return false;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    for p in &mut pts {
        p.0 -= mx;
        p.1 -= my;
    }
    matches!(principal_axis_with_collinearity(&pts), Some((_, col)) if col >= 0.85)
}

fn compute_linear_order(syms: &[Sym]) -> Vec<usize> {
    let n = syms.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n <= 1 {
        return order;
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for s in syms {
        let cx = s.x + 0.5 * s.sw;
        let cy = s.y + 0.5 * s.sh;
        if cx < min_x { min_x = cx; }
        if cx > max_x { max_x = cx; }
        if cy < min_y { min_y = cy; }
        if cy > max_y { max_y = cy; }
    }
    let horiz = (max_x - min_x) > 1.5 * (max_y - min_y);
    order.sort_by(|&a, &b| {
        let ax = syms[a].x + 0.5 * syms[a].sw;
        let ay = syms[a].y + 0.5 * syms[a].sh;
        let bx = syms[b].x + 0.5 * syms[b].sw;
        let by = syms[b].y + 0.5 * syms[b].sh;
        if horiz {
            let ba = (ax / 8.0).round() as i64;
            let bb = (bx / 8.0).round() as i64;
            ba.cmp(&bb).then_with(|| ay.total_cmp(&by)).then_with(|| ax.total_cmp(&bx))
        } else {
            let ba = (ay / 8.0).round() as i64;
            let bb = (by / 8.0).round() as i64;
            ba.cmp(&bb).then_with(|| ax.total_cmp(&bx)).then_with(|| ay.total_cmp(&by))
        }
    });
    order
}

fn build_form(d: &V3Data, syms: Vec<Sym>, implicit_enabled: bool) -> Form {
    let is_linear_chain = is_hand_linear_chain(d, &syms);
    let linear_order = if is_linear_chain { compute_linear_order(&syms) } else { Vec::new() };
    let n = syms.len();
    let mut weights = Vec::with_capacity(n);
    let mut is_implicit_touch = Vec::with_capacity(n);
    let mut leftover_base_w = Vec::with_capacity(n);
    let mut class_buckets: [Vec<usize>; 5] = Default::default();
    let mut weight_sum = 0.0;
    for (idx, s) in syms.iter().enumerate() {
        let cw = sym_weight(s);
        weights.push(cw);
        weight_sum += cw;
        is_implicit_touch.push(s.class == d.contact_class);
        let is_mod = (0x214..=0x215).contains(&s.shape) || (0x2f7..=0x2fe).contains(&s.shape);
        let bw = if s.class == d.contact_class && !is_mod {
            TOUCH_PENALTY * cw
        } else if s.class == 2 && !is_mod {
            MOVE_PENALTY * cw
        } else {
            cw
        };
        leftover_base_w.push(bw);
        if s.class >= 0 && (s.class as usize) < 5 {
            class_buckets[s.class as usize].push(idx);
        }
    }
    let ctr = if syms.is_empty() {
        (0.0, 0.0)
    } else {
        let n_heads = class_buckets[d.head_class as usize].len() as f64;
        let head_w = if n_heads > 0.0 { HEAD_POS_WEIGHT / n_heads } else { 0.0 };
        let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
        for (idx, s) in syms.iter().enumerate() {
            let w = if s.class == d.head_class { head_w } else { weights[idx] };
            sx += w * s.x;
            sy += w * s.y;
            sw += w;
        }
        if sw > 1e-12 { (sx / sw, sy / sw) } else { centroid(&syms) }
    };
    let cx: Vec<f64> = syms.iter().map(|s| s.x - ctr.0).collect();
    let cy: Vec<f64> = syms.iter().map(|s| s.y - ctr.1).collect();
    let linear_w: Vec<f64> = linear_order.iter().map(|&idx| weights[idx]).collect();
    let linear_class: Vec<i32> = linear_order.iter().map(|&idx| syms[idx].class).collect();
    let linear_wsum: f64 = linear_w.iter().sum();
    let implicit = if implicit_enabled { implicit_classes(d, &syms) } else { (0, 0) };
    Form {
        syms,
        ids: Vec::new(),
        weights,
        cx,
        cy,
        is_implicit_touch,
        leftover_base_w,
        class_buckets,
        linear_order,
        linear_w,
        linear_class,
        linear_wsum,
        is_linear_chain,
        implicit,
        weight_sum,
    }
}

struct Prepared {
    has_face: bool,
    plain: Form,
    faced: Option<Form>,
}

fn add_face(d: &V3Data, s: &[Sym]) -> Vec<Sym> {
    let mut out = Vec::with_capacity(s.len() + 1);
    out.push(d.face_sym);
    for x in s {
        let mut y = *x;
        y.y += d.face_shift;
        out.push(y);
    }
    out
}

fn prepare(d: &V3Data, implicit: bool, fsw: &str) -> Prepared {
    let syms = parse_sign(d, fsw);
    let hf = syms.iter().any(|x| x.class == d.head_class);
    let faced = if implicit && !syms.is_empty() && !hf {
        Some(build_form(d, add_face(d, &syms), true))
    } else {
        None
    };
    Prepared { has_face: hf, plain: build_form(d, syms, implicit), faced }
}

fn prepare_merged_clip(d: &V3Data, implicit: bool, clip: &[String]) -> Prepared {
    if clip.len() <= 1 {
        return prepare(d, implicit, clip.first().map(|s| s.as_str()).unwrap_or(""));
    }
    let mut merged: Vec<Sym> = Vec::new();
    let mut has_head_already = false;
    let mut has_facial_already = false;
    for s in clip {
        let syms = parse_sign(d, s);
        if syms.is_empty() {
            continue;
        }
        let (mut hx, mut hy, mut hcnt) = (0.0, 0.0, 0.0);
        for sym in &syms {
            if sym.class == d.head_class {
                hx += sym.x;
                hy += sym.y;
                hcnt += 1.0;
            }
        }
        let (ax, ay) = if hcnt > 0.0 { (hx / hcnt, hy / hcnt) } else { centroid(&syms) };
        let (dx, dy) = (500.0 - ax, 500.0 - ay);
        let mut added_head_this = false;
        let mut added_facial_this = false;
        for mut sym in syms {
            sym.x += dx;
            sym.y += dy;
            if sym.class == d.head_class {
                if sym.is_facial_expr {
                    if has_facial_already { continue; }
                    added_facial_this = true;
                } else {
                    if has_head_already { continue; }
                    added_head_this = true;
                }
            } else {
                let dup = merged.iter().any(|m| {
                    m.shape == sym.shape
                        && m.facing == sym.facing
                        && m.angle == sym.angle
                        && (m.x - sym.x).abs() <= 14.0
                        && (m.y - sym.y).abs() <= 14.0
                });
                if dup { continue; }
            }
            merged.push(sym);
        }
        if added_head_this { has_head_already = true; }
        if added_facial_this { has_facial_already = true; }
    }
    let hf = merged.iter().any(|x| x.class == d.head_class);
    let faced = if implicit && !merged.is_empty() && !hf {
        Some(build_form(d, add_face(d, &merged), true))
    } else {
        None
    };
    Prepared { has_face: hf, plain: build_form(d, merged, implicit), faced }
}

#[inline]
fn forms<'a>(implicit: bool, h: &'a Prepared, r: &'a Prepared) -> (&'a Form, &'a Form, bool) {
    if !implicit {
        return (&h.plain, &r.plain, false);
    }
    match (h.has_face, r.has_face) {
        (true, false) if r.faced.is_some() => (&h.plain, r.faced.as_ref().unwrap(), false),
        (false, true) if h.faced.is_some() => (h.faced.as_ref().unwrap(), &r.plain, true),
        _ => (&h.plain, &r.plain, false),
    }
}

#[inline]
fn unexplained_penalty_form(
    d: &V3Data,
    form: &Form,
    mask: u64,
    taken: &[bool],
    use_mask: bool,
    mut head: i64,
    mut contact: i64,
) -> (f64, f64) {
    let s = &form.syms;
    let weights = &form.weights;
    let is_imp_touch = &form.is_implicit_touch;
    let base_w = &form.leftover_base_w;
    let (mut penalty, mut left_w) = (0.0, 0.0);
    for idx in 0..s.len() {
        let is_taken = if use_mask { ((mask >> idx) & 1) != 0 } else { taken[idx] };
        if is_taken { continue; }
        let k = s[idx].class;
        let cw = weights[idx];
        left_w += cw;
        if k == d.head_class && head > 0 {
            head -= 1;
        } else if is_imp_touch[idx] && contact > 0 {
            contact -= 1;
            penalty += IMPLICIT_TOUCH_DISCOUNT * cw;
        } else {
            penalty += base_w[idx];
        }
    }
    (penalty, left_w)
}

fn score_parsed(
    d: &V3Data,
    hyp_form: &Form,
    ref_form: &Form,
    identity: impl Fn(usize, usize) -> f64,
    scratch: &mut Scratch,
) -> f64 {
    let Scratch {
        sub_cost,
        sub_id,
        hungarian: assignment,
        matched,
        taken,
        w,
        hp,
        rp,
        hpr,
        rpr,
        dp_prev,
        dp_cur,
    } = scratch;
    let (hyp, ref_) = (&hyp_form.syms[..], &ref_form.syms[..]);
    if hyp.is_empty() || ref_.is_empty() {
        return 0.0;
    }
    let (m, n) = (hyp.len(), ref_.len());
    let (hcx, hcy) = (&hyp_form.cx[..], &hyp_form.cy[..]);
    let (rcx, rcy) = (&ref_form.cx[..], &ref_form.cy[..]);
    let (hw, rw) = (&hyp_form.weights[..], &ref_form.weights[..]);

    matched.clear();
    for c_id in 0..5usize {
        let hb = &hyp_form.class_buckets[c_id];
        let rb = &ref_form.class_buckets[c_id];
        let (mc, nc) = (hb.len(), rb.len());
        if mc == 0 || nc == 0 {
            continue;
        }
        if mc == 1 && nc == 1 {
            let (hi, rj) = (hb[0], rb[0]);
            let id_c = identity(hi, rj);
            let pc0 = pair_cost(id_c, hcx[hi], hcy[hi], rcx[rj], rcy[rj]);
            matched.push((hi, rj, id_c, pc0));
            continue;
        }
        if mc == 1 {
            let hi = hb[0];
            let (ax, ay) = (hcx[hi], hcy[hi]);
            let mut best_rj = rb[0];
            let mut best_id = identity(hi, best_rj);
            let mut best_pc = pair_cost(best_id, ax, ay, rcx[best_rj], rcy[best_rj]);
            for &rj in &rb[1..] {
                let id_c = identity(hi, rj);
                let pc0 = pair_cost(id_c, ax, ay, rcx[rj], rcy[rj]);
                if pc0 < best_pc {
                    best_pc = pc0;
                    best_id = id_c;
                    best_rj = rj;
                }
            }
            matched.push((hi, best_rj, best_id, best_pc));
            continue;
        }
        if nc == 1 {
            let rj = rb[0];
            let (bx, by) = (rcx[rj], rcy[rj]);
            let mut best_hi = hb[0];
            let mut best_id = identity(best_hi, rj);
            let mut best_pc = pair_cost(best_id, hcx[best_hi], hcy[best_hi], bx, by);
            for &hi in &hb[1..] {
                let id_c = identity(hi, rj);
                let pc0 = pair_cost(id_c, hcx[hi], hcy[hi], bx, by);
                if pc0 < best_pc {
                    best_pc = pc0;
                    best_id = id_c;
                    best_hi = hi;
                }
            }
            matched.push((best_hi, rj, best_id, best_pc));
            continue;
        }
        if mc == 2 && nc == 2 {
            let (h0, h1) = (hb[0], hb[1]);
            let (r0, r1) = (rb[0], rb[1]);
            let id00 = identity(h0, r0);
            let pc00 = pair_cost(id00, hcx[h0], hcy[h0], rcx[r0], rcy[r0]);
            let id01 = identity(h0, r1);
            let pc01 = pair_cost(id01, hcx[h0], hcy[h0], rcx[r1], rcy[r1]);
            let id10 = identity(h1, r0);
            let pc10 = pair_cost(id10, hcx[h1], hcy[h1], rcx[r0], rcy[r0]);
            let id11 = identity(h1, r1);
            let pc11 = pair_cost(id11, hcx[h1], hcy[h1], rcx[r1], rcy[r1]);
            if pc00 + pc11 <= pc01 + pc10 {
                matched.push((h0, r0, id00, pc00));
                matched.push((h1, r1, id11, pc11));
            } else {
                matched.push((h0, r1, id01, pc01));
                matched.push((h1, r0, id10, pc10));
            }
            continue;
        }
        let kc = mc.max(nc);
        reset(sub_cost, kc * kc, 1e6);
        sub_id.clear();
        sub_id.reserve(mc * nc);
        for (ii, &hi) in hb.iter().enumerate() {
            let (ax, ay) = (hcx[hi], hcy[hi]);
            let row_off = ii * kc;
            for (jj, &rj) in rb.iter().enumerate() {
                let id_c = identity(hi, rj);
                sub_id.push(id_c);
                sub_cost[row_off + jj] = pair_cost(id_c, ax, ay, rcx[rj], rcy[rj]);
            }
        }
        hungarian(sub_cost, kc, assignment);
        for ii in 0..mc {
            let jj = assignment.rc[ii];
            if jj < nc {
                matched.push((hb[ii], rb[jj], sub_id[ii * nc + jj], sub_cost[ii * kc + jj]));
            }
        }
    }
    if matched.is_empty() {
        return 0.0;
    }
    matched.sort_unstable_by_key(|&(r, _, _, _)| r);

    // Weighted re-alignment + head-centroid anchor
    let mut n_matched_heads_u = 0usize;
    for &(r, c, _, _) in matched.iter() {
        if hyp[r].class == d.head_class && ref_[c].class == d.head_class {
            n_matched_heads_u += 1;
        }
    }
    let n_matched_heads = n_matched_heads_u as f64;
    let head_pw_each = if n_matched_heads > 0.0 { HEAD_POS_WEIGHT / n_matched_heads } else { 0.0 };
    let (mut hx, mut hy, mut rx, mut ry, mut wsum_pos) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(r, c, _, _) in matched.iter() {
        let is_head_pair = hyp[r].class == d.head_class && ref_[c].class == d.head_class;
        let pw = if is_head_pair { head_pw_each } else { 0.5 * (hw[r] + rw[c]) };
        hx += pw * hyp[r].x;
        hy += pw * hyp[r].y;
        rx += pw * ref_[c].x;
        ry += pw * ref_[c].y;
        wsum_pos += pw;
    }
    let off = if wsum_pos > 1e-12 {
        (hx / wsum_pos - rx / wsum_pos, hy / wsum_pos - ry / wsum_pos)
    } else {
        (0.0, 0.0)
    };

    let mut soft_sim_num = 0.0;
    let (mut hc_hx, mut hc_hy, mut hc_rx, mut hc_ry) = (0.0, 0.0, 0.0, 0.0);
    for &(r, c, id_c, _) in matched.iter() {
        let id_w = 0.5 * (hw[r] + rw[c]);
        if hyp[r].class == d.head_class && ref_[c].class == d.head_class {
            hc_hx += hyp[r].x - off.0;
            hc_hy += hyp[r].y - off.1;
            hc_rx += ref_[c].x;
            hc_ry += ref_[c].y;
            let contrib = id_w * id_c.min(1.0);
            soft_sim_num += (id_w - contrib).max(0.0);
        } else {
            let ic = id_c.min(1.0);
            let p = pos_cost((hyp[r].x - off.0) - ref_[c].x, (hyp[r].y - off.1) - ref_[c].y).min(1.0);
            let pc = ic + p - ic * p;
            soft_sim_num += id_w * (1.0 - pc);
        }
    }
    if n_matched_heads > 0.0 {
        let hdx = (hc_hx - hc_rx) / n_matched_heads;
        let hdy = (hc_hy - hc_ry) / n_matched_heads;
        let hpos_c = pos_cost(hdx, hdy).min(1.0);
        soft_sim_num = (soft_sim_num - HEAD_POS_WEIGHT * hpos_c).max(0.0);
    }

    // Pure Weighted Soft-F1 over matched & unexplained symbols
    let ((hh, hc), (rh, rc)) = (hyp_form.implicit, ref_form.implicit);
    let (ref_unexp, ref_left_w) = if n <= 64 {
        let mut mask = 0u64;
        for &(_, c, _, _) in matched.iter() { mask |= 1u64 << c; }
        unexplained_penalty_form(d, ref_form, mask, &[], true, hh, hc)
    } else {
        reset(taken, n, false);
        for &(_, c, _, _) in matched.iter() { taken[c] = true; }
        unexplained_penalty_form(d, ref_form, 0, taken, false, hh, hc)
    };
    let (hyp_unexp, hyp_left_w) = if m <= 64 {
        let mut mask = 0u64;
        for &(r, _, _, _) in matched.iter() { mask |= 1u64 << r; }
        unexplained_penalty_form(d, hyp_form, mask, &[], true, rh, rc)
    } else {
        reset(taken, m, false);
        for &(r, _, _, _) in matched.iter() { taken[r] = true; }
        unexplained_penalty_form(d, hyp_form, 0, taken, false, rh, rc)
    };
    let extra_pen = SOFT_F1_ALPHA * 0.5 * (ref_unexp + hyp_unexp);
    let matched_w = 0.5 * ((hyp_form.weight_sum - hyp_left_w) + (ref_form.weight_sum - ref_left_w));
    let mut score = (soft_sim_num / (matched_w + extra_pen).max(1e-9)).clamp(0.0, 1.0).powf(SCORE_POWER);

    // --- Collinear >=3-hand reordering factor (fingerspelling) ---
    let hc_idx = d.hand_class as usize;
    if score > 0.0
        && hyp_form.class_buckets[hc_idx].len() >= REORDERING_MIN_HANDS
        && ref_form.class_buckets[hc_idx].len() >= REORDERING_MIN_HANDS
    {
        w.clear();
        hp.clear();
        rp.clear();
        for &(r, c, _, pc0) in matched.iter() {
            if hyp[r].class == d.hand_class && ref_[c].class == d.hand_class {
                let pw = 0.5 * (hw[r] + rw[c]);
                w.push(pw * (1.0 - pc0));
                hp.push((hyp[r].x, hyp[r].y));
                rp.push((ref_[c].x, ref_[c].y));
            }
        }
        if hp.len() >= REORDERING_MIN_HANDS {
            let fcnt = hp.len() as f64;
            let hm = (hp.iter().map(|p| p.0).sum::<f64>() / fcnt, hp.iter().map(|p| p.1).sum::<f64>() / fcnt);
            let rm = (rp.iter().map(|p| p.0).sum::<f64>() / fcnt, rp.iter().map(|p| p.1).sum::<f64>() / fcnt);
            for p in hp.iter_mut() { p.0 -= hm.0; p.1 -= hm.1; }
            for p in rp.iter_mut() { p.0 -= rm.0; p.1 -= rm.1; }
            if let (Some((ah, ch)), Some((ar, cr))) =
                (principal_axis_with_collinearity(hp), principal_axis_with_collinearity(rp))
            {
                if ch >= REORDERING_COLLINEARITY && cr >= REORDERING_COLLINEARITY {
                    let disc = 0.5 * (discordant_fraction(hp, rp, ah, w, hpr, rpr)
                        + discordant_fraction(hp, rp, ar, w, hpr, rpr));
                    if disc > 0.0 {
                        score *= (-REORDERING_WEIGHT * disc).exp();
                    }
                }
            }
        }
    }

    // --- Overlap z-order factor ---
    if score > 0.0 && d.overlap_weight > 0.0 && matched.len() >= 2 {
        let (mut inv_ov, mut ov) = (0.0, 0.0);
        for a in 0..matched.len() {
            let (ra, ca, _, _) = matched[a];
            let (ha, rca) = (&hyp[ra], &ref_[ca]);
            for &(rb, cb, _, _) in &matched[a + 1..] {
                if overlap(d, ha, &hyp[rb]) || overlap(d, rca, &ref_[cb]) {
                    ov += 1.0;
                    if ca > cb { inv_ov += 1.0; }
                }
            }
        }
        if inv_ov > 0.0 && ov > 0.0 {
            score *= (-d.overlap_weight * inv_ov / ov).exp();
        }
    }

    // --- Direction & palm/plane consistency factor ---
    if score > 0.0 {
        let (mut total, mut arrow_total) = (0.0, 0.0);
        let inv_max_ang = 1.0 / (4.0 + CHIRALITY_PENALTY);
        let pp_denom = C_PALM + C_PLANE;
        for &(r, c, _, _) in matched.iter() {
            let (hr, rcs) = (&hyp[r], &ref_[c]);
            let need_arrow = hr.class == 2 && rcs.class == 2;
            let need_move = hr.shape == rcs.shape;
            if !need_arrow && !need_move {
                continue;
            }
            let angle = if hr.angle == rcs.angle {
                0.0
            } else {
                cyclic_angle_diff(hr.angle, rcs.angle) * inv_max_ang
            };
            if need_arrow && angle > 0.0 && (hr.shape == rcs.shape || nd_lookup(d, hr, rcs) <= ARROW_DIR_MAX_ND) {
                arrow_total += 0.5 * (hw[r] + rw[c]) * angle;
            }
            if need_move {
                let facing = if hr.facing == rcs.facing {
                    0.0
                } else if hr.class == d.hand_class {
                    let pa = (hr.facing % 3) as i32;
                    let pb = (rcs.facing % 3) as i32;
                    let palm_d = (pa - pb).abs() as f64 * 0.5;
                    let plane_d = if (hr.facing / 3) != (rcs.facing / 3) { 1.0 } else { 0.0 };
                    (C_PALM * palm_d + C_PLANE * plane_d) / pp_denom
                } else {
                    (hr.facing as f64 - rcs.facing as f64).abs() * 0.2
                };
                total += 0.5 * (hw[r] + rw[c]) * (angle + facing) * 0.5;
            }
        }
        if total != 0.0 || arrow_total != 0.0 {
            score *= (-MOVEMENT_WEIGHT * total - ARROW_DIR_WEIGHT * arrow_total).exp();
        }
    }

    // --- Chain-only reading-order regularizer (fires ONLY when both signs are >=3-hand collinear chains) ---
    if hyp_form.is_linear_chain
        && ref_form.is_linear_chain
        && !hyp_form.linear_order.is_empty()
        && !ref_form.linear_order.is_empty()
    {
        let (h_ord, r_ord) = (&hyp_form.linear_order, &ref_form.linear_order);
        let (h_lw, r_lw) = (&hyp_form.linear_w, &ref_form.linear_w);
        let (h_lc, r_lc) = (&hyp_form.linear_class, &ref_form.linear_class);
        let (lm, ln) = (h_ord.len(), r_ord.len());
        dp_prev.clear();
        dp_prev.push(0.0);
        let mut acc = 0.0;
        for &wj in r_lw.iter() {
            acc += wj;
            dp_prev.push(acc);
        }
        dp_cur.resize(ln + 1, 0.0);
        for i in 0..lm {
            let (hi, wi, hc_i) = (h_ord[i], h_lw[i], h_lc[i]);
            dp_cur[0] = dp_prev[0] + wi;
            for j in 0..ln {
                let wj = r_lw[j];
                let mut best = (dp_prev[j + 1] + wi).min(dp_cur[j] + wj);
                if hc_i >= 0 && hc_i == r_lc[j] {
                    let id_c = identity(hi, r_ord[j]).min(1.0);
                    let sub = dp_prev[j] + 0.5 * (wi + wj) * id_c + 0.5 * (wi - wj).abs();
                    if sub < best { best = sub; }
                }
                dp_cur[j + 1] = best;
            }
            std::mem::swap(dp_prev, dp_cur);
        }
        let denom = hyp_form.linear_wsum.max(ref_form.linear_wsum).max(1e-9);
        let linear_sim = (1.0 - dp_prev[ln] / denom).clamp(0.0, 1.0).powf(LINEAR_SEQ_POW);
        score = (1.0 - LINEAR_SEQ_CHAIN_BOOST) * score + LINEAR_SEQ_CHAIN_BOOST * linear_sim;
    }

    score
}

type Identity = (u32, u8, u8, u8, i32, i32);

fn intern_per_class<'a>(forms: impl Iterator<Item = &'a mut Form>) -> [Vec<Sym>; 5] {
    let mut index: [FxHashMap<Identity, u32>; 5] = Default::default();
    let mut distinct: [Vec<Sym>; 5] = Default::default();
    for form in forms {
        form.ids = form
            .syms
            .iter()
            .map(|s| {
                if s.class >= 0 && (s.class as usize) < 5 {
                    let c = s.class as usize;
                    *index[c]
                        .entry((s.shape, s.facing, s.angle, s.size_index, s.class, s.nidx))
                        .or_insert_with(|| {
                            distinct[c].push(*s);
                            distinct[c].len() as u32 - 1
                        })
                } else {
                    0
                }
            })
            .collect();
    }
    distinct
}

struct QueryTableF64 {
    row_offsets: Vec<usize>,
    data: Vec<f64>,
}

impl QueryTableF64 {
    fn build(d: &V3Data, form: &Form, distinct: &[Vec<Sym>; 5]) -> Self {
        let mut row_offsets = Vec::with_capacity(form.syms.len());
        let mut data = Vec::new();
        for a in &form.syms {
            row_offsets.push(data.len());
            if a.class >= 0 && (a.class as usize) < 5 {
                let bucket = &distinct[a.class as usize];
                data.reserve(bucket.len());
                for b in bucket {
                    data.push(identity_cost(d, a, b));
                }
            }
        }
        Self { row_offsets, data }
    }

    #[inline(always)]
    fn get(&self, i: usize, ref_id: u32) -> f64 {
        self.data[self.row_offsets[i] + ref_id as usize]
    }
}

struct QueryTableF32 {
    row_offsets: Vec<usize>,
    data: Vec<f32>,
}

impl QueryTableF32 {
    fn build(d: &V3Data, form: &Form, distinct: &[Vec<Sym>; 5]) -> Self {
        let mut row_offsets = Vec::with_capacity(form.syms.len());
        let mut data = Vec::new();
        for a in &form.syms {
            row_offsets.push(data.len());
            if a.class >= 0 && (a.class as usize) < 5 {
                let bucket = &distinct[a.class as usize];
                data.reserve(bucket.len());
                for b in bucket {
                    data.push(identity_cost(d, a, b) as f32);
                }
            }
        }
        Self { row_offsets, data }
    }

    #[inline(always)]
    fn get(&self, i: usize, ref_id: u32) -> f64 {
        self.data[self.row_offsets[i] + ref_id as usize] as f64
    }
}

#[inline(always)]
fn interval_gap(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    let lo = a0.max(b0);
    let hi = a1.min(b1);
    if lo > hi { lo - hi } else { 0.0 }
}

/// Mean boundary displacement between two intervals `[a0, a1]` and `[b0, b1]`.
/// Algebraically identical to `max(|mid_a - mid_b|, 0.5 * |dur_a - dur_b|)`:
/// zero iff the intervals match exactly, smoothly penalizes any timing shift
/// (even within overlap) as well as duration mismatch, and is always `>= interval_gap`.
#[inline(always)]
fn interval_dist(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    0.5 * ((a0 - b0).abs() + (a1 - b1).abs())
}

#[inline(always)]
fn time_weight(dist: f64, sigma: f64) -> f64 {
    if !dist.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        0.0
    } else if dist <= 0.0 {
        1.0
    } else {
        let z = dist / sigma;
        (-0.5 * z * z).exp()
    }
}

#[derive(Default)]
struct SeqScratch {
    s_eff: Vec<f64>,
    s_raw: Vec<f64>,
    s21: Vec<f64>,
    s12: Vec<f64>,
    dp0: Vec<f64>,
    dp1: Vec<f64>,
    dp2: Vec<f64>,
}

/// Complexity-weighted Monotonic Soft-Edit (Needleman-Wunsch Soft-F1) with synergy-gated
/// local 1<->2 head-aligned split/merge transitions.
///
/// Reduces identically to `s_eff[0]` for 1-vs-1 clips, preserves exact symmetry, is bounded
/// in `[0, 1]`, penalizes order inversions and repetitions, and bridges genuine 1-vs-2
/// segmentation splits without merging whole long sequences into a single symbol soup.
fn soft_edit_12(
    q_len: usize,
    r_len: usize,
    q_w: &[f64],
    r_w: &[f64],
    scratch: &mut SeqScratch,
) -> f64 {
    if q_len == 0 || r_len == 0 {
        return 0.0;
    }
    if q_len == 1 && r_len == 1 {
        return scratch.s_eff[0];
    }
    let q_sum: f64 = q_w.iter().sum();
    let r_sum: f64 = r_w.iter().sum();
    let denom = 0.5 * (q_sum + r_sum);
    if denom <= 1e-12 {
        return 0.0;
    }

    let s = &scratch.s_eff;
    let s21 = &scratch.s21;
    let s12 = &scratch.s12;
    let has_21 = q_len >= 2 && !s21.is_empty();
    let has_12 = r_len >= 2 && !s12.is_empty();

    let n1 = r_len + 1;
    scratch.dp0.clear();
    scratch.dp0.resize(n1, 0.0);
    scratch.dp1.clear();
    scratch.dp1.resize(n1, 0.0);
    scratch.dp2.clear();
    scratch.dp2.resize(n1, 0.0);

    for i in 1..=q_len {
        scratch.dp2[0] = 0.0;
        let row = (i - 1) * r_len;
        let wi = q_w[i - 1];
        let row21 = if has_21 && i >= 2 { Some((i - 2) * r_len) } else { None };
        let row12 = if has_12 { Some((i - 1) * (r_len - 1)) } else { None };
        for j in 1..=r_len {
            let mut best = scratch.dp1[j - 1] + 0.5 * (wi + r_w[j - 1]) * s[row + j - 1];
            let skip_q = scratch.dp1[j];
            if skip_q > best { best = skip_q; }
            let skip_r = scratch.dp2[j - 1];
            if skip_r > best { best = skip_r; }
            if let Some(off21) = row21 {
                let v21 = s21[off21 + j - 1];
                if v21 > 0.0 {
                    let cand = scratch.dp0[j - 1]
                        + MERGE_DISCOUNT * 0.5 * (q_w[i - 2] + wi + r_w[j - 1]) * v21;
                    if cand > best { best = cand; }
                }
            }
            if j >= 2 {
                if let Some(off12) = row12 {
                    let v12 = s12[off12 + j - 2];
                    if v12 > 0.0 {
                        let cand = scratch.dp1[j - 2]
                            + MERGE_DISCOUNT * 0.5 * (wi + r_w[j - 2] + r_w[j - 1]) * v12;
                        if cand > best { best = cand; }
                    }
                }
            }
            scratch.dp2[j] = best;
        }
        std::mem::swap(&mut scratch.dp0, &mut scratch.dp1);
        std::mem::swap(&mut scratch.dp1, &mut scratch.dp2);
    }

    (scratch.dp1[r_len] / denom).clamp(0.0, 1.0)
}

#[inline]
fn eval_sign_pair(
    d: &V3Data,
    implicit: bool,
    a: &Prepared,
    a_tbl: &(QueryTableF32, Option<QueryTableF32>),
    b: &Prepared,
    scratch: &mut Scratch,
) -> f64 {
    let (hf, rf, hyp_faced) = forms(implicit, a, b);
    let tbl = if hyp_faced { a_tbl.1.as_ref().unwrap() } else { &a_tbl.0 };
    score_parsed(d, hf, rf, |i, j| tbl.get(i, rf.ids[j]), scratch)
}

struct ClipRefSide<'a> {
    signs: &'a [Prepared],
    pairs: &'a [Prepared],
    weights: &'a [f64],
    times: Option<&'a [(f64, f64)]>,
}

struct ClipHypSide<'a> {
    signs: &'a [Prepared],
    sign_tbls: &'a [(QueryTableF32, Option<QueryTableF32>)],
    pairs: &'a [Prepared],
    pair_tbls: &'a [(QueryTableF32, Option<QueryTableF32>)],
    weights: &'a [f64],
    times: Option<&'a [(f64, f64)]>,
}

fn score_clip_orientation(
    d: &V3Data,
    implicit: bool,
    hyp: &ClipHypSide<'_>,
    ref_: &ClipRefSide<'_>,
    tolerance_s: Option<f64>,
    scratch: &mut Scratch,
    seq: &mut SeqScratch,
) -> f64 {
    let q_len = hyp.signs.len();
    let r_len = ref_.signs.len();
    if q_len == 0 || r_len == 0 {
        return 0.0;
    }

    let sigma = tolerance_s.filter(|&t| t.is_finite() && t > 0.0);
    let max_gap = sigma.map(|s| TIMED_PRUNE_SIGMAS * s);
    let timed = match (sigma, hyp.times, ref_.times) {
        (Some(s), Some(ht), Some(rt)) if ht.len() == q_len && rt.len() == r_len => Some((s, max_gap.unwrap(), ht, rt)),
        _ => None,
    };

    if q_len == 1 && r_len == 1 {
        if let Some((sig, mg, ht, rt)) = timed {
            let td = interval_dist(ht[0].0, ht[0].1, rt[0].0, rt[0].1);
            if !td.is_finite() || td > mg {
                return 0.0;
            }
            return time_weight(td, sig) * eval_sign_pair(d, implicit, &hyp.signs[0], &hyp.sign_tbls[0], &ref_.signs[0], scratch);
        }
        return eval_sign_pair(d, implicit, &hyp.signs[0], &hyp.sign_tbls[0], &ref_.signs[0], scratch);
    }

    // 1. Single-sign similarity matrix (with pre-scoring temporal pruning when timed)
    seq.s_raw.clear();
    seq.s_raw.reserve(q_len * r_len);
    seq.s_eff.clear();
    seq.s_eff.reserve(q_len * r_len);
    for i in 0..q_len {
        let a = &hyp.signs[i];
        let tbl = &hyp.sign_tbls[i];
        for j in 0..r_len {
            if let Some((sig, mg, ht, rt)) = timed {
                let td = interval_dist(ht[i].0, ht[i].1, rt[j].0, rt[j].1);
                if !td.is_finite() || td > mg {
                    seq.s_raw.push(0.0);
                    seq.s_eff.push(0.0);
                    continue;
                }
                let s = eval_sign_pair(d, implicit, a, tbl, &ref_.signs[j], scratch);
                seq.s_raw.push(s);
                seq.s_eff.push(time_weight(td, sig) * s);
            } else {
                let s = eval_sign_pair(d, implicit, a, tbl, &ref_.signs[j], scratch);
                seq.s_raw.push(s);
                seq.s_eff.push(s);
            }
        }
    }

    // 2. Local adjacent 2:1 merges (hyp[i..i+2] vs ref[j]), synergy-gated & temporally pruned
    seq.s21.clear();
    if q_len >= 2 {
        seq.s21.reserve((q_len - 1) * r_len);
        for i in 0..(q_len - 1) {
            let ap = &hyp.pairs[i];
            let tbl = &hyp.pair_tbls[i];
            let adj_ok = match timed {
                Some((sig, _, ht, _)) => {
                    let g = interval_gap(ht[i].0, ht[i].1, ht[i + 1].0, ht[i + 1].1);
                    g.is_finite() && g <= sig
                }
                None => true,
            };
            for j in 0..r_len {
                if !adj_ok {
                    seq.s21.push(0.0);
                    continue;
                }
                let wt = if let Some((sig, mg, ht, rt)) = timed {
                    let m0 = ht[i].0.min(ht[i + 1].0);
                    let m1 = ht[i].1.max(ht[i + 1].1);
                    let td = interval_dist(m0, m1, rt[j].0, rt[j].1);
                    if !td.is_finite() || td > mg {
                        seq.s21.push(0.0);
                        continue;
                    }
                    time_weight(td, sig)
                } else {
                    1.0
                };
                let s_m = eval_sign_pair(d, implicit, ap, tbl, &ref_.signs[j], scratch);
                let base_max = seq.s_raw[i * r_len + j].max(seq.s_raw[(i + 1) * r_len + j]);
                if s_m > base_max + MERGE_SYNERGY_GATE {
                    seq.s21.push(wt * s_m);
                } else {
                    seq.s21.push(0.0);
                }
            }
        }
    }

    // 3. Local adjacent 1:2 merges (hyp[i] vs ref[j..j+2]), synergy-gated & temporally pruned
    seq.s12.clear();
    if r_len >= 2 {
        seq.s12.reserve(q_len * (r_len - 1));
        for i in 0..q_len {
            let a = &hyp.signs[i];
            let tbl = &hyp.sign_tbls[i];
            for j in 0..(r_len - 1) {
                let wt = if let Some((sig, mg, ht, rt)) = timed {
                    let g = interval_gap(rt[j].0, rt[j].1, rt[j + 1].0, rt[j + 1].1);
                    if !(g.is_finite() && g <= sig) {
                        seq.s12.push(0.0);
                        continue;
                    }
                    let m0 = rt[j].0.min(rt[j + 1].0);
                    let m1 = rt[j].1.max(rt[j + 1].1);
                    let td = interval_dist(ht[i].0, ht[i].1, m0, m1);
                    if !td.is_finite() || td > mg {
                        seq.s12.push(0.0);
                        continue;
                    }
                    time_weight(td, sig)
                } else {
                    1.0
                };
                let s_m = eval_sign_pair(d, implicit, a, tbl, &ref_.pairs[j], scratch);
                let base_max = seq.s_raw[i * r_len + j].max(seq.s_raw[i * r_len + j + 1]);
                if s_m > base_max + MERGE_SYNERGY_GATE {
                    seq.s12.push(wt * s_m);
                } else {
                    seq.s12.push(0.0);
                }
            }
        }
    }

    soft_edit_12(q_len, r_len, hyp.weights, ref_.weights, seq)
}

fn has_manual_fsw(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i + 4 <= b.len() {
        if b[i] == b'S' && b[i + 1..i + 4].iter().all(|c| c.is_ascii_hexdigit()) {
            if let Ok(sh) = u32::from_str_radix(&s[i + 1..i + 4], 16) {
                if (0x100..=0x2fe).contains(&sh) {
                    return true;
                }
            }
            i += 4;
            continue;
        }
        i += 1;
    }
    false
}

fn keep_mask(c: &[String]) -> Vec<bool> {
    if c.len() <= 1 {
        return vec![true; c.len()];
    }
    let m: Vec<bool> = c.iter().map(|s| has_manual_fsw(s)).collect();
    if m.iter().any(|&x| x) { m } else { vec![true; c.len()] }
}

#[pyclass]
pub struct ScorerV3 {
    implicit: bool,
    mirror_penalty: f64,
}

#[pymethods]
impl ScorerV3 {
    #[new]
    #[pyo3(signature = (implicit=true, mirror_penalty=0.92))]
    fn new(implicit: bool, mirror_penalty: f64) -> Self {
        let _ = v3_data();
        Self { implicit, mirror_penalty }
    }

    fn score_single(&self, hyp: &str, ref_: &str) -> f64 {
        let d = v3_data();
        let h = prepare(d, self.implicit, hyp);
        let r = prepare(d, self.implicit, ref_);
        let (hf, rf, _) = forms(self.implicit, &h, &r);
        let mut scratch = Scratch::default();
        score_parsed(d, hf, rf, |i, j| identity_cost(d, &hf.syms[i], &rf.syms[j]), &mut scratch)
    }

    fn score_matrix<'py>(&self, py: Python<'py>, hyps: Vec<String>, refs: Vec<String>) -> Bound<'py, pyo3::types::PyBytes> {
        let d = v3_data();
        let implicit = self.implicit;
        let bytes: Vec<u8> = py.allow_threads(|| {
            let h: Vec<Prepared> = hyps.par_iter().map(|s| prepare(d, implicit, s)).collect();
            let mut r: Vec<Prepared> = refs.par_iter().map(|s| prepare(d, implicit, s)).collect();
            let distinct = intern_per_class(
                r.iter_mut().flat_map(|p| std::iter::once(&mut p.plain).chain(p.faced.as_mut())),
            );
            let (r, distinct) = (&r, &distinct);
            h.par_iter()
                .flat_map_iter(|a| {
                    let mut scratch = Scratch::default();
                    let plain = QueryTableF64::build(d, &a.plain, distinct);
                    let faced = a.faced.as_ref().map(|form| QueryTableF64::build(d, form, distinct));
                    r.iter().flat_map(move |b| {
                        let (hf, rf, hyp_faced) = forms(implicit, a, b);
                        let table = if hyp_faced { faced.as_ref().unwrap() } else { &plain };
                        score_parsed(d, hf, rf, |i, j| table.get(i, rf.ids[j]), &mut scratch).to_le_bytes()
                    })
                })
                .collect()
        });
        pyo3::types::PyBytes::new_bound(py, &bytes)
    }

    fn score_clips<'py>(
        &self,
        py: Python<'py>,
        hyp_clips: Vec<Vec<String>>,
        ref_clips: Vec<Vec<String>>,
        ref_clips_mir: Vec<Vec<String>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.score_clips_impl(py, hyp_clips, None, ref_clips, None, ref_clips_mir, None)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (hyp_clips, hyp_times, ref_clips, ref_times, ref_clips_mir, tolerance_s=2.5))]
    fn score_timed_clips<'py>(
        &self,
        py: Python<'py>,
        hyp_clips: Vec<Vec<String>>,
        hyp_times: Vec<Vec<(f64, f64)>>,
        ref_clips: Vec<Vec<String>>,
        ref_times: Vec<Vec<(f64, f64)>>,
        ref_clips_mir: Vec<Vec<String>>,
        tolerance_s: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.score_clips_impl(
            py,
            hyp_clips,
            Some(hyp_times),
            ref_clips,
            Some(ref_times),
            ref_clips_mir,
            Some(tolerance_s),
        )
    }
}

impl ScorerV3 {
    #[allow(clippy::too_many_arguments)]
    fn score_clips_impl<'py>(
        &self,
        py: Python<'py>,
        hyp_clips: Vec<Vec<String>>,
        hyp_times: Option<Vec<Vec<(f64, f64)>>>,
        ref_clips: Vec<Vec<String>>,
        ref_times: Option<Vec<Vec<(f64, f64)>>>,
        ref_clips_mir: Vec<Vec<String>>,
        tolerance_s: Option<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        if let Some(ref ht) = hyp_times {
            if ht.len() != hyp_clips.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "hyp_times length ({}) must match hyp_clips length ({})",
                    ht.len(),
                    hyp_clips.len()
                )));
            }
            for (i, (c, t)) in hyp_clips.iter().zip(ht.iter()).enumerate() {
                if c.len() != t.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "hyp_times[{i}] length ({}) must match hyp_clips[{i}] length ({})",
                        t.len(),
                        c.len()
                    )));
                }
            }
        }
        if let Some(ref rt) = ref_times {
            if rt.len() != ref_clips.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "ref_times length ({}) must match ref_clips length ({})",
                    rt.len(),
                    ref_clips.len()
                )));
            }
            for (i, (c, t)) in ref_clips.iter().zip(rt.iter()).enumerate() {
                if c.len() != t.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "ref_times[{i}] length ({}) must match ref_clips[{i}] length ({})",
                        t.len(),
                        c.len()
                    )));
                }
            }
        }
        let d = v3_data();
        let implicit = self.implicit;
        let mir_pen = self.mirror_penalty;
        let use_mirror = mir_pen > 0.0 && ref_clips_mir.len() == ref_clips.len();

        let bytes: Vec<u8> = py.allow_threads(|| {
            let mut hyp_filtered: Vec<Vec<String>> = Vec::with_capacity(hyp_clips.len());
            let mut hyp_t_filtered: Vec<Vec<(f64, f64)>> = Vec::with_capacity(if hyp_times.is_some() { hyp_clips.len() } else { 0 });
            for (idx, c) in hyp_clips.iter().enumerate() {
                let m = keep_mask(c);
                hyp_filtered.push(c.iter().zip(m.iter()).filter(|(_, &k)| k).map(|(s, _)| s.clone()).collect());
                if let Some(ref ht) = hyp_times {
                    let t = &ht[idx];
                    hyp_t_filtered.push(t.iter().zip(m.iter()).filter(|(_, &k)| k).map(|(&x, _)| x).collect());
                }
            }

            let mut ref_filtered: Vec<Vec<String>> = Vec::with_capacity(ref_clips.len());
            let mut mir_filtered: Vec<Vec<String>> = Vec::with_capacity(if use_mirror { ref_clips.len() } else { 0 });
            let mut ref_t_filtered: Vec<Vec<(f64, f64)>> = Vec::with_capacity(if ref_times.is_some() { ref_clips.len() } else { 0 });
            for (idx, c) in ref_clips.iter().enumerate() {
                let m = keep_mask(c);
                ref_filtered.push(c.iter().zip(m.iter()).filter(|(_, &k)| k).map(|(s, _)| s.clone()).collect());
                if use_mirror {
                    let mc = &ref_clips_mir[idx];
                    mir_filtered.push(mc.iter().zip(m.iter()).filter(|(_, &k)| k).map(|(s, _)| s.clone()).collect());
                }
                if let Some(ref rt) = ref_times {
                    let t = &rt[idx];
                    ref_t_filtered.push(t.iter().zip(m.iter()).filter(|(_, &k)| k).map(|(&x, _)| x).collect());
                }
            }

            let has_times = hyp_times.is_some() && ref_times.is_some();

            // Deduplicate unique query and reference clips (lossless canonical IEEE-754 bits when timed)
            type TimeKey = Vec<(u64, u64)>;
            type HypKey = (Vec<String>, TimeKey);
            type RefKey = (Vec<String>, Vec<String>, TimeKey);
            let canon_bits = |x: f64| -> u64 {
                if x == 0.0 {
                    0u64
                } else if x.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    x.to_bits()
                }
            };
            let quant_t = |ts: &[(f64, f64)]| -> TimeKey {
                ts.iter().map(|&(a, b)| (canon_bits(a), canon_bits(b))).collect()
            };

            let mut uniq_hyp: Vec<Vec<String>> = Vec::new();
            let mut uniq_hyp_t: Vec<Vec<(f64, f64)>> = Vec::new();
            let mut hyp_map: FxHashMap<HypKey, usize> = FxHashMap::default();
            let mut hyp_to_uniq: Vec<usize> = Vec::with_capacity(hyp_filtered.len());
            for idx in 0..hyp_filtered.len() {
                let c = hyp_filtered[idx].clone();
                let tk = if has_times { quant_t(&hyp_t_filtered[idx]) } else { Vec::new() };
                let u = *hyp_map.entry((c.clone(), tk)).or_insert_with(|| {
                    let id = uniq_hyp.len();
                    uniq_hyp.push(c);
                    if has_times { uniq_hyp_t.push(hyp_t_filtered[idx].clone()); }
                    id
                });
                hyp_to_uniq.push(u);
            }

            let mut uniq_ref: Vec<Vec<String>> = Vec::new();
            let mut uniq_mir: Vec<Vec<String>> = Vec::new();
            let mut uniq_ref_t: Vec<Vec<(f64, f64)>> = Vec::new();
            let mut ref_map: FxHashMap<RefKey, usize> = FxHashMap::default();
            let mut ref_to_uniq: Vec<usize> = Vec::with_capacity(ref_filtered.len());
            for idx in 0..ref_filtered.len() {
                let rc = ref_filtered[idx].clone();
                let mc = if use_mirror { mir_filtered[idx].clone() } else { Vec::new() };
                let tk = if has_times { quant_t(&ref_t_filtered[idx]) } else { Vec::new() };
                let u = *ref_map.entry((rc.clone(), mc.clone(), tk)).or_insert_with(|| {
                    let id = uniq_ref.len();
                    uniq_ref.push(rc);
                    if use_mirror { uniq_mir.push(mc); }
                    if has_times { uniq_ref_t.push(ref_t_filtered[idx].clone()); }
                    id
                });
                ref_to_uniq.push(u);
            }

            // Parallel prepare of unique signs + adjacent 2-sign head-aligned merges
            let q_preps: Vec<Vec<Prepared>> = uniq_hyp
                .par_iter()
                .map(|c| c.iter().map(|s| prepare(d, implicit, s)).collect())
                .collect();
            let mut q_flat = Vec::new();
            let mut q_ranges = Vec::with_capacity(uniq_hyp.len());
            let mut q_weights = Vec::new();
            for ps in q_preps {
                let s0 = q_flat.len();
                for p in ps {
                    q_weights.push(p.plain.weight_sum.max(0.25));
                    q_flat.push(p);
                }
                q_ranges.push((s0, q_flat.len()));
            }

            let q_pair_preps: Vec<Vec<Prepared>> = uniq_hyp
                .par_iter()
                .map(|c| (0..c.len().saturating_sub(1)).map(|i| prepare_merged_clip(d, implicit, &c[i..i + 2])).collect())
                .collect();
            let mut qp_flat = Vec::new();
            let mut qp_ranges = Vec::with_capacity(uniq_hyp.len());
            for ps in q_pair_preps {
                let s0 = qp_flat.len();
                for p in ps { qp_flat.push(p); }
                qp_ranges.push((s0, qp_flat.len()));
            }

            let r_preps: Vec<Vec<Prepared>> = uniq_ref
                .par_iter()
                .map(|c| c.iter().map(|s| prepare(d, implicit, s)).collect())
                .collect();
            let mut r_flat = Vec::new();
            let mut r_ranges = Vec::with_capacity(uniq_ref.len());
            let mut r_weights = Vec::new();
            for ps in r_preps {
                let s0 = r_flat.len();
                for p in ps {
                    r_weights.push(p.plain.weight_sum.max(0.25));
                    r_flat.push(p);
                }
                r_ranges.push((s0, r_flat.len()));
            }

            let r_pair_preps: Vec<Vec<Prepared>> = uniq_ref
                .par_iter()
                .map(|c| (0..c.len().saturating_sub(1)).map(|i| prepare_merged_clip(d, implicit, &c[i..i + 2])).collect())
                .collect();
            let mut rp_flat = Vec::new();
            let mut rp_ranges = Vec::with_capacity(uniq_ref.len());
            for ps in r_pair_preps {
                let s0 = rp_flat.len();
                for p in ps { rp_flat.push(p); }
                rp_ranges.push((s0, rp_flat.len()));
            }

            let mut rm_flat = Vec::new();
            let mut rm_ranges = Vec::with_capacity(uniq_mir.len());
            let mut rmp_flat = Vec::new();
            let mut rmp_ranges = Vec::with_capacity(uniq_mir.len());
            if use_mirror {
                let rm_preps: Vec<Vec<Prepared>> = uniq_mir
                    .par_iter()
                    .map(|c| c.iter().map(|s| prepare(d, implicit, s)).collect())
                    .collect();
                for ps in rm_preps {
                    let s0 = rm_flat.len();
                    for p in ps { rm_flat.push(p); }
                    rm_ranges.push((s0, rm_flat.len()));
                }
                let rmp_preps: Vec<Vec<Prepared>> = uniq_mir
                    .par_iter()
                    .map(|c| (0..c.len().saturating_sub(1)).map(|i| prepare_merged_clip(d, implicit, &c[i..i + 2])).collect())
                    .collect();
                for ps in rmp_preps {
                    let s0 = rmp_flat.len();
                    for p in ps { rmp_flat.push(p); }
                    rmp_ranges.push((s0, rmp_flat.len()));
                }
            }

            let distinct = intern_per_class(
                r_flat
                    .iter_mut()
                    .chain(rp_flat.iter_mut())
                    .chain(rm_flat.iter_mut())
                    .chain(rmp_flat.iter_mut())
                    .flat_map(|p| std::iter::once(&mut p.plain).chain(p.faced.as_mut())),
            );

            let (n_uq, n_ur) = (uniq_hyp.len(), uniq_ref.len());
            let (n_q, n_r) = (hyp_clips.len(), ref_clips.len());

            let uniq_rows: Vec<Vec<f32>> = (0..n_uq)
                .into_par_iter()
                .map(|qi| {
                    let mut scratch = Scratch::default();
                    let mut seq = SeqScratch::default();
                    let (qs, qe) = q_ranges[qi];
                    let (qps, qpe) = qp_ranges[qi];
                    let q_tables: Vec<(QueryTableF32, Option<QueryTableF32>)> = (qs..qe)
                        .map(|idx| {
                            let a = &q_flat[idx];
                            (
                                QueryTableF32::build(d, &a.plain, &distinct),
                                a.faced.as_ref().map(|f| QueryTableF32::build(d, f, &distinct)),
                            )
                        })
                        .collect();
                    let qp_tables: Vec<(QueryTableF32, Option<QueryTableF32>)> = (qps..qpe)
                        .map(|idx| {
                            let a = &qp_flat[idx];
                            (
                                QueryTableF32::build(d, &a.plain, &distinct),
                                a.faced.as_ref().map(|f| QueryTableF32::build(d, f, &distinct)),
                            )
                        })
                        .collect();

                    let hyp_side = ClipHypSide {
                        signs: &q_flat[qs..qe],
                        sign_tbls: &q_tables,
                        pairs: &qp_flat[qps..qpe],
                        pair_tbls: &qp_tables,
                        weights: &q_weights[qs..qe],
                        times: if has_times { Some(&uniq_hyp_t[qi]) } else { None },
                    };

                    let mut u_row = Vec::with_capacity(n_ur);
                    for ri in 0..n_ur {
                        let (rs, re) = r_ranges[ri];
                        let (rps, rpe) = rp_ranges[ri];
                        let ref_side = ClipRefSide {
                            signs: &r_flat[rs..re],
                            pairs: &rp_flat[rps..rpe],
                            weights: &r_weights[rs..re],
                            times: if has_times { Some(&uniq_ref_t[ri]) } else { None },
                        };
                        let mut clip_sim = score_clip_orientation(
                            d, implicit, &hyp_side, &ref_side, tolerance_s, &mut scratch, &mut seq,
                        );
                        if use_mirror {
                            let (rms, rme) = rm_ranges[ri];
                            let (rmps, rmpe) = rmp_ranges[ri];
                            let mir_side = ClipRefSide {
                                signs: &rm_flat[rms..rme],
                                pairs: &rmp_flat[rmps..rmpe],
                                weights: &r_weights[rs..re],
                                times: if has_times { Some(&uniq_ref_t[ri]) } else { None },
                            };
                            let m_sc = mir_pen * score_clip_orientation(
                                d, implicit, &hyp_side, &mir_side, tolerance_s, &mut scratch, &mut seq,
                            );
                            if m_sc > clip_sim { clip_sim = m_sc; }
                        }
                        u_row.push(clip_sim as f32);
                    }
                    u_row
                })
                .collect();

            let mut out = vec![0u8; n_q * n_r * 4];
            out.par_chunks_mut(n_r * 4).enumerate().for_each(|(qi, row_bytes)| {
                let u_row = &uniq_rows[hyp_to_uniq[qi]];
                if n_ur == n_r {
                    for (ri, &s) in u_row.iter().enumerate() {
                        row_bytes[ri * 4..(ri + 1) * 4].copy_from_slice(&s.to_le_bytes());
                    }
                } else {
                    for (ri, &u_ri) in ref_to_uniq.iter().enumerate() {
                        row_bytes[ri * 4..(ri + 1) * 4].copy_from_slice(&u_row[u_ri].to_le_bytes());
                    }
                }
            });
            out
        });
        Ok(pyo3::types::PyBytes::new_bound(py, &bytes))
    }
}
