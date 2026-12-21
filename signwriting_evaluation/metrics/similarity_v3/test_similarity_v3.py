import json
import struct
import unittest
from pathlib import Path

from scipy.stats import spearmanr
from signwriting.formats.fsw_to_swu import fsw2swu
from signwriting.utils.mirror import mirror_sign

from signwriting_evaluation.metrics.similarity_v3 import SignWritingSimilarityV3Metric

ANN_DIR = Path(__file__).resolve().parents[3] / "assets" / "annotation"


class TestSignWritingSimilarityV3(unittest.TestCase):
    def setUp(self):
        self.metric = SignWritingSimilarityV3Metric()

    def test_score_basic_and_float_types(self):
        h = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        r = "M519x534S37900497x466S3770b497x485S15a51491x501S22f03481x513"
        s = self.metric.score(h, r)
        self.assertIsInstance(s, float)
        self.assertGreater(s, 0.0)
        self.assertLessEqual(s, 1.0)
        self.assertAlmostEqual(self.metric.score(h, h), 1.0, places=6)
        self.assertEqual(self.metric.score(None, r), 0.0)
        self.assertEqual(self.metric.score(h, None), 0.0)
        self.assertEqual(self.metric.score("", r), 0.0)
        self.assertIsInstance(self.metric.score(None, None), float)

    def test_score_is_symmetric(self):
        a = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        b = "M519x534S37900497x466S3770b497x485S15a51491x501S22f03481x513"
        self.assertAlmostEqual(self.metric.score_single_sign(a, b), self.metric.score_single_sign(b, a), places=12)
        self.assertAlmostEqual(self.metric.score(a, b), self.metric.score(b, a), places=5)
        # Multi-sign symmetry
        ma = f"{a} M518x533S1870a489x515S18701482x490"
        mb = f"{b} M510x510S10000490x490S2ff00482x465"
        self.assertAlmostEqual(self.metric.score(ma, mb), self.metric.score(mb, ma), places=5)

    def test_score_matrix_matches_score_single(self):
        signs = [
            "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517",
            "M519x534S37900497x466S3770b497x485S15a51491x501S22f03481x513",
            "M510x510S10000490x490S2ff00482x465",
            "M510x510S10000490x490S35000482x465",
            "M518x533S1870a489x515S18701482x490",
            "M542x522S15d39459x486S1f051471x478S1f056515x493S15d39510x486S20500462x480S20500532x492",
            "M510x510S10000490x490",
            "M510x510Sfff00490x490S10000490x490",
            "",
        ]
        raw = self.metric._rs.score_matrix(signs, signs[::-1])
        self.assertEqual(len(raw), 8 * len(signs) ** 2)
        matrix = [list(row) for row in struct.iter_unpack(f"<{len(signs)}d", raw)]
        expected = [[self.metric.score_single_sign(h, r) for r in signs[::-1]] for h in signs]
        for row_m, row_e in zip(matrix, expected):
            for vm, ve in zip(row_m, row_e):
                self.assertAlmostEqual(vm, ve, places=12)

    def test_score_all_matches_score(self):
        one = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        two = "M519x534S37900497x466S3770b497x485S15a51491x501S22f03481x513"
        three = "M518x533S1870a489x515S18701482x490"
        hyps = [one, f"{one} {two}", three, mirror_sign(two), ""]
        refs = [two, three, f"{three} {one}", one, None]
        got = self.metric.score_all(hyps, refs)
        for i, h in enumerate(hyps):
            for j, r in enumerate(refs):
                self.assertIsInstance(got[i][j], float)
                self.assertAlmostEqual(got[i][j], self.metric.score(h, r), places=5)
        self.assertEqual(self.metric.score_all([], refs), [])
        self.assertEqual(self.metric.score_all(hyps, []), [[] for _ in hyps])

    def test_mirror_penalty(self):
        sign = "M530x538S15a11493x494S20e00488x510S22f03469x517"
        mir = mirror_sign(sign)
        self.assertAlmostEqual(self.metric.score(sign, mir), self.metric.mirror_penalty, delta=0.01)
        no_mir = SignWritingSimilarityV3Metric(mirror_penalty=0.0)
        self.assertLess(no_mir.score(sign, mir), 0.7)

    def test_phonological_hierarchy_facial_zones(self):
        # Changing mouthing should cost strictly less than changing eyebrows, which should cost
        # strictly less than dropping a contact touch or movement arrow.
        base = "M525x555S30a00482x482S34700482x482S15a10490x525S20500495x515S22a04505x535"
        diff_mouth = "M525x555S30a00482x482S35000482x482S15a10490x525S20500495x515S22a04505x535"
        diff_brow = "M525x555S30f00482x482S34700482x482S15a10490x525S20500495x515S22a04505x535"
        drop_touch = "M525x555S30a00482x482S34700482x482S15a10490x525S22a04505x535"
        s_mouth = self.metric.score_single_sign(base, diff_mouth)
        s_brow = self.metric.score_single_sign(base, diff_brow)
        s_touch = self.metric.score_single_sign(base, drop_touch)
        self.assertGreater(s_mouth, s_brow)
        self.assertGreater(s_brow, s_touch)

    def test_fingerspelling_order_penalized(self):
        # Reversing a 4-hand horizontal collinear fingerspelling chain must score well below 1.
        fwd = "M580x520S10000420x490S14c00460x490S15a00500x490S1f500540x490"
        rev = "M580x520S1f500420x490S15a00460x490S14c00500x490S10000540x490"
        self.assertLess(self.metric.score_single_sign(fwd, rev), 0.5)

    def test_overlapping_reorder_penalized(self):
        h = "M542x522S15d39459x486S1f051471x478S1f056515x493S15d39510x486S20500462x480S20500532x492"
        r = "M542x522S15d39459x486S1f051471x478S20500532x492S15d39510x486S20500462x480S1f056515x493"
        self.assertLess(self.metric.score_single_sign(h, r), 1.0)

    def test_multi_sign_face_filler_and_split_merge(self):
        # Face-only filler segments are dropped when manual segments exist.
        manual = "M530x538S15a11493x494S20e00488x510S22f03469x517"
        face_only = "M518x518S2ff00482x482S33e00482x482"
        self.assertAlmostEqual(self.metric.score(manual, f"{face_only} {manual}"), 1.0, places=5)
        # Head-aligned smart_merge bridges a 1-vs-2 segmentation split (discounted by 0.92).
        split_a = "M530x538S2ff00482x482S15a11493x514"
        split_b = "M530x538S2ff00482x482S20e00488x530S22f03469x537"
        whole = "M530x538S2ff00482x482S15a11493x514S20e00488x530S22f03469x537"
        self.assertGreater(self.metric.score(whole, f"{split_a} {split_b}"), 0.85)
        self.assertAlmostEqual(
            self.metric.score(whole, f"{split_a} {split_b}"),
            self.metric.score(f"{split_a} {split_b}", whole),
            places=5,
        )

    def test_long_sequence_order_and_repetition(self):
        signs = [
            "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517",
            "M510x510S10000490x490S2ff00482x465",
            "M518x533S1870a489x515S18701482x490",
            "M542x522S15d39459x486S1f051471x478S1f056515x493S15d39510x486S20500462x480S20500532x492",
            "M525x555S30a00482x482S34700482x482S15a10490x525S20500495x515S22a04505x535",
        ]
        seq = " ".join(signs)
        rev = " ".join(reversed(signs))
        rep2 = " ".join(signs + signs)
        half = " ".join(signs[:2])
        swapped = " ".join([signs[0], signs[2], signs[1], signs[3], signs[4]])

        self.assertAlmostEqual(self.metric.score(seq, seq), 1.0, places=5)
        self.assertLess(self.metric.score(seq, rev), 0.55)
        self.assertLess(self.metric.score(seq, rep2), 0.72)
        self.assertLess(self.metric.score(seq, half), 0.65)
        self.assertLess(self.metric.score(seq, swapped), 0.96)
        self.assertGreater(self.metric.score(seq, swapped), self.metric.score(seq, rev))
        self.assertAlmostEqual(self.metric.score(seq, half), self.metric.score(half, seq), places=5)
        self.assertAlmostEqual(self.metric.score(seq, rep2), self.metric.score(rep2, seq), places=5)

    def test_score_timed_basic_and_symmetry(self):
        a = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        b = "M518x533S1870a489x515S18701482x490"
        c = "M510x510S10000490x490S2ff00482x465"
        face_only = "M518x518S2ff00482x482S33e00482x482"

        seq_a = [(a, 0.0, 1.0), (b, 1.0, 2.0), (c, 2.0, 3.0)]
        seq_b = [(a, 0.2, 1.2), (c, 2.1, 3.0)]
        self.assertAlmostEqual(self.metric.score_timed(seq_a, seq_a), 1.0, places=5)
        self.assertAlmostEqual(
            self.metric.score_timed(seq_a, seq_b),
            self.metric.score_timed(seq_b, seq_a),
            places=5,
        )
        # Multi-sign segment expands evenly across [t0, t1]
        packed = [(f"{a} {b}", 0.0, 2.0), (c, 2.0, 3.0)]
        self.assertAlmostEqual(self.metric.score_timed(packed, seq_a), 1.0, places=5)
        # Face-only filler segment is ignored when manual segments exist
        with_filler = [(face_only, 0.0, 0.5), (a, 0.5, 1.5)]
        self.assertAlmostEqual(self.metric.score_timed(with_filler, [(a, 0.5, 1.5)]), 1.0, places=5)
        # Empty / None handling
        self.assertEqual(self.metric.score_timed(None, seq_a), 0.0)
        self.assertEqual(self.metric.score_timed(seq_a, []), 0.0)

    def test_score_timed_jitter_shift_and_pruning(self):
        a = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        b = "M518x533S1870a489x515S18701482x490"
        c = "M510x510S10000490x490S2ff00482x465"
        ref = [(a, 0.0, 1.0), (b, 1.0, 2.0), (c, 2.0, 3.0)]
        jitter = [(a, 0.3, 1.3), (b, 1.3, 2.3), (c, 2.3, 3.3)]
        shifted_far = [(a, 20.0, 21.0), (b, 21.0, 22.0), (c, 22.0, 23.0)]

        # Small timing shift (+0.3s) is gently penalized even within overlap: exp(-0.5*(0.3/2.5)^2) ~= 0.9928
        s_jitter = self.metric.score_timed(ref, jitter, tolerance_s=2.5)
        self.assertLess(s_jitter, 1.0)
        self.assertAlmostEqual(s_jitter, 0.99283, places=3)
        # Duration mismatch with identical center ([0, 8] vs [3.5, 4.5], d = 3.5s) is also penalized
        self.assertLess(self.metric.score_timed([(a, 0.0, 8.0)], [(a, 3.5, 4.5)], tolerance_s=2.5), 0.5)
        # Single-sign exact 1-sigma shift (+2.5s) scales by exp(-0.5) ~= 0.6065
        self.assertAlmostEqual(
            self.metric.score_timed([(a, 0.0, 1.0)], [(a, 2.5, 3.5)], tolerance_s=2.5),
            0.60653,
            places=3,
        )
        # Beyond 3.5 * tolerance_s (8.75s) is pruned to exact 0.0
        self.assertEqual(self.metric.score_timed([(a, 0.0, 1.0)], [(a, 10.0, 11.0)], tolerance_s=2.5), 0.0)
        self.assertEqual(self.metric.score_timed(ref, shifted_far, tolerance_s=2.5), 0.0)
        # tolerance_s <= 0 disables temporal gating and matches untimed score()
        untimed = self.metric.score(f"{a} {b} {c}", f"{a} {b} {c}")
        self.assertAlmostEqual(self.metric.score_timed(ref, shifted_far, tolerance_s=0.0), untimed, places=5)

    def test_score_timed_all_matches_score_timed(self):
        one = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        two = "M519x534S37900497x466S3770b497x485S15a51491x501S22f03481x513"
        three = "M518x533S1870a489x515S18701482x490"
        hyps = [
            [(one, 0.0, 1.0), (two, 1.0, 2.0)],
            [(one, 0.0, 1.0), (two, 1.0, 2.0)],  # intentional duplicate
            [(three, 10.0, 11.0)],
            [(mirror_sign(two), 0.5, 1.5)],
            [],
        ]
        refs = [
            [(one, 0.2, 1.1), (two, 1.2, 2.1)],
            [(three, 0.0, 1.0), (one, 1.0, 2.0)],
            [(two, 0.5, 1.5)],
            None,
        ]
        got = self.metric.score_timed_all(hyps, refs, tolerance_s=2.5)
        for i, h in enumerate(hyps):
            for j, r in enumerate(refs):
                self.assertIsInstance(got[i][j], float)
                self.assertAlmostEqual(got[i][j], self.metric.score_timed(h, r, tolerance_s=2.5), places=5)
        self.assertEqual(self.metric.score_timed_all([], refs), [])
        self.assertEqual(self.metric.score_timed_all(hyps, []), [[] for _ in hyps])

    def test_empty_and_box_only_signs_score_zero_against_faced(self):
        faced = "M518x518S2ff00482x482"
        faced_manual = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        for empty in ("", "M500x500"):
            for target in (faced, faced_manual):
                self.assertEqual(self.metric.score_single_sign(empty, target), 0.0)
                self.assertEqual(self.metric.score_single_sign(target, empty), 0.0)
                self.assertEqual(self.metric.score(empty, target), 0.0)
                self.assertEqual(self.metric.score(target, empty), 0.0)
                self.assertEqual(self.metric.score_all([empty], [target])[0][0], 0.0)

    def test_collinear_chain_with_unknown_symbol_safe_and_consistent(self):
        chain_a = "M590x520S10000420x490S14c00460x490S15a00500x490Sfff00540x490"
        chain_b = "M590x520S10000420x490S14c00460x490S15a00500x490Sfff00540x490"
        s_single = self.metric.score_single_sign(chain_a, chain_b)
        s_mat = struct.unpack("<d", self.metric._rs.score_matrix([chain_a], [chain_b]))[0]
        s_clip = struct.unpack("<f", self.metric._rs.score_clips([[chain_a]], [[chain_b]], []))[0]
        self.assertAlmostEqual(s_single, s_mat, places=12)
        self.assertAlmostEqual(s_single, s_clip, places=5)
        self.assertGreater(s_single, 0.0)
        self.assertLessEqual(s_single, 1.0)

    def test_corpus_score_and_score_self_contract(self):
        a = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        b = "M518x533S1870a489x515S18701482x490"
        c = "M510x510S10000490x490S2ff00482x465"
        # SacreBLEU layout: references has shape [num_ref_sets][num_hyps]
        self.assertAlmostEqual(self.metric.corpus_score([a, b], [[a, b]]), 1.0, places=5)
        self.assertAlmostEqual(self.metric.corpus_score([a, b], [[c, c], [a, b]]), 1.0, places=5)
        self.assertLess(self.metric.corpus_score([a, b], [[b, c]]), 0.5)
        self.assertTrue(self.metric.SYMMETRIC)
        self_mat = self.metric.score_self([a, b])
        self.assertAlmostEqual(self_mat[0][0], 1.0, places=5)
        self.assertAlmostEqual(self_mat[0][1], self_mat[1][0], places=5)

    def test_implicit_false_disables_head_and_contact_forgiveness(self):
        m_imp = SignWritingSimilarityV3Metric(implicit=True)
        m_no_imp = SignWritingSimilarityV3Metric(implicit=False)
        no_head = "M515x515S15a11490x490"
        with_head = "M518x538S2ff00482x482S15a11490x531"
        self.assertGreater(m_imp.score_single_sign(no_head, with_head), m_no_imp.score_single_sign(no_head, with_head))
        touch_overlap = "M525x525S15a11490x490S15a19492x492S20500491x491"
        no_touch = "M525x525S15a11490x490S15a19492x492"
        self.assertGreater(
            m_imp.score_single_sign(touch_overlap, no_touch),
            m_no_imp.score_single_sign(touch_overlap, no_touch),
        )

    def test_swu_and_timed_edge_cases(self):
        a = "M530x538S37602508x462S15a11493x494S20e00488x510S22f03469x517"
        swu_a = fsw2swu(a)
        self.assertAlmostEqual(self.metric.score(a, swu_a), 1.0, places=5)
        self.assertAlmostEqual(self.metric.score_timed([(swu_a, 0.0, 1.0)], [(a, 0.0, 1.0)]), 1.0, places=5)
        # Non-finite timestamps safely return 0.0 (never NaN)
        s_nan = self.metric.score_timed([(a, float("nan"), 1.0)], [(a, 0.0, 1.0)], tolerance_s=2.5)
        self.assertEqual(s_nan, 0.0)
        # Direct Rust binding rejects mismatched time lengths cleanly with ValueError
        with self.assertRaises(ValueError):
            self.metric._rs.score_timed_clips([[a]], [], [[a]], [[(0.0, 1.0)]], [], 2.5)
        with self.assertRaises(ValueError):
            self.metric._rs.score_timed_clips([[a]], [[(0.0, 1.0), (1.0, 2.0)]], [[a]], [[(0.0, 1.0)]], [], 2.5)
        # Timed 1<->2 merge allowed when adjacent pause <= tolerance_s, blocked when pause > tolerance_s
        split_a = "M530x538S2ff00482x482S15a11493x514"
        split_b = "M530x538S2ff00482x482S20e00488x530S22f03469x537"
        whole = "M530x538S2ff00482x482S15a11493x514S20e00488x530S22f03469x537"
        s_close = self.metric.score_timed([(whole, 0.0, 2.0)], [(split_a, 0.0, 1.0), (split_b, 1.0, 2.0)], 2.5)
        s_paused = self.metric.score_timed([(whole, 0.0, 2.0)], [(split_a, 0.0, 1.0), (split_b, 4.0, 5.0)], 2.5)
        self.assertGreater(s_close, 0.85)
        self.assertLess(s_paused, s_close)

    def test_human_annotation_guardrails(self):
        if not ANN_DIR.exists():
            self.skipTest("annotation assets not present")
        m = self.metric

        with (ANN_DIR / "preferences.jsonl").open(encoding="utf-8") as f:
            pref_rows = [json.loads(line) for line in f if line.strip()]
        valid_p = [
            r for r in pref_rows if len(r.get("candidates", [])) == 2 and r.get("human_preferred") in r["candidates"]
        ]
        p_ok = sum(
            (
                r["candidates"][0]
                if m.score(r["query"], r["candidates"][0]) >= m.score(r["query"], r["candidates"][1])
                else r["candidates"][1]
            )
            == r["human_preferred"]
            for r in valid_p
        )
        self.assertGreaterEqual(p_ok / len(valid_p), 0.87)

        with (ANN_DIR / "triplet_pairs.jsonl").open(encoding="utf-8") as f:
            tri_rows = [json.loads(line) for line in f if line.strip()]
        valid_t = [r for r in tri_rows if r.get("closest") and r.get("farthest") and r.get("human_closer") == "closest"]
        t_ok = sum(m.score(r["query"], r["closest"]) > m.score(r["query"], r["farthest"]) for r in valid_t)
        self.assertGreaterEqual(t_ok / len(valid_t), 0.95)

        order = {"same": 3, "variation": 2, "mirror": 1, "different": 0}
        with (ANN_DIR / "same_pairs.jsonl").open(encoding="utf-8") as f:
            sp_rows = [json.loads(line) for line in f if line.strip()]
        valid_s = [r for r in sp_rows if r.get("label") in order]
        sc = [m.score(r["sign_a"], r["sign_b"]) for r in valid_s]
        y = [order[r["label"]] for r in valid_s]
        self.assertGreater(float(spearmanr(sc, y).statistic), 0.20)


if __name__ == "__main__":
    unittest.main()
