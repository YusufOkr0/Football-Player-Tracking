"""Faz 1 modüllerinin testleri: saha filtresi, takipçi, takım oylaması, iz birleştirme,
kaleci takımı, top seçimi ve kalibrasyon tutarlılığı. Model gerekmez."""

import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import supervision as sv

from backend.ball import add_candidates, apply_zoom, select_ball, spot_marks, window_at, zoom_centers
from backend.field_detection import FieldCalibration, VERTICES, deviation
from backend.field_mask import inside_pitch, keep_on_pitch, on_grass, grass_mask, plausible_matrix
from backend.identity import assign_numbers, change_windows, split_on_team_change, swap_crossed_roles
from backend.postprocess import (appearance_roles, class_vote, drop_chain_duplicates, goalkeeper_teams,
                                 off_pitch_tracks, reassign_roles, stitch)
from backend.teams import CropCollector, crop_labels, isolated, torso_box, track_votes, vote
from backend.tracking import PlayerTracker


def record(boxes, tids, cls=None, conf=None, pitch=None):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    n = len(boxes)
    return {"xyxy": boxes, "tid": np.asarray(tids, dtype=int),
            "cls": np.asarray(cls if cls is not None else [2] * n, dtype=int),
            "conf": np.asarray(conf if conf is not None else [.9] * n, dtype=np.float32),
            "pitch": None if pitch is None else np.asarray(pitch, dtype=np.float32)}


class FieldMaskTests(unittest.TestCase):
    def test_homography_filter_drops_people_outside_pitch(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        stretch = np.diag([2.0, 1.0, 1.0])  # görüntünün sağ yarısı saha dışı
        keep = keep_on_pitch(cv2, frame, [[10, 10, 20, 40], [150, 10, 160, 40]], stretch)
        self.assertEqual(keep.tolist(), [True, False])

    def test_absurd_homography_rejected_by_people_on_grass(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[:] = (40, 160, 40)  # her yer çim
        boxes = [[10, 10, 20, 40], [60, 10, 70, 40], [120, 10, 130, 40], [170, 10, 180, 40]]
        self.assertTrue(plausible_matrix(cv2, frame, boxes, np.eye(3)))
        far = np.array([[1, 0, 5.0], [0, 1, 5.0], [0, 0, 1]])  # herkes ~600 m dışarıda
        self.assertFalse(plausible_matrix(cv2, frame, boxes, far))
        self.assertTrue(plausible_matrix(cv2, frame, boxes[:2], far))  # az kişiyle karar verme
        self.assertTrue(plausible_matrix(cv2, np.zeros_like(frame), boxes, far))  # çim yoksa (tribün) karar verme

    def test_far_but_on_grass_kept_when_homography_wrong(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[60:, :] = (40, 140, 40)  # alt yarı çim, üst yarı tribün
        far = np.eye(3)
        far[0, 2] = -.9  # homografi herkesi ~45 m dışarı koyuyor
        keep = keep_on_pitch(cv2, frame, [[100, 30, 110, 70], [100, 0, 110, 40]], far)
        self.assertEqual(keep.tolist(), [True, False])  # çimdeki oyuncu kalır, tribündeki gider

    def test_loose_margin_keeps_goalkeeper_on_grass_only(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[60:, :100] = (40, 140, 40)  # sol alt çim
        shift = np.eye(3)
        shift[0, 2] = -.05  # normalize x -0.05 kaydır: sol kenardakiler ~6 m dışarı düşer
        boxes = [[1, 30, 3, 70], [1, 0, 3, 40]]  # ikisi de sol kenarda; sadece ilki çimde
        keep = keep_on_pitch(cv2, frame, boxes, shift)
        self.assertEqual(keep.tolist(), [True, False])

    def test_margin_keeps_touchline_runner(self):
        self.assertEqual(inside_pitch([[1.01, .5], [1.05, .5]], 2.0).tolist(), [True, False])

    def test_grass_fallback_without_homography(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[100:] = (40, 140, 40)  # alt yarı çim (BGR yeşil), üst yarı tribün (siyah)
        mask = grass_mask(cv2, frame)
        keep = on_grass([[90, 40, 110, 100], [90, 10, 110, 50]], *mask)
        self.assertEqual(keep.tolist(), [True, False])


class TrackerTests(unittest.TestCase):
    def test_low_confidence_cannot_start_but_can_continue_track(self):
        tracker = PlayerTracker(10, gmc=False)
        strong = sv.Detections(xyxy=np.asarray([[10, 10, 30, 50]], dtype=np.float32),
                               confidence=np.asarray([.9], dtype=np.float32), class_id=np.asarray([2]))
        weak = sv.Detections(xyxy=np.asarray([[11, 10, 31, 50], [100, 10, 120, 50]], dtype=np.float32),
                             confidence=np.asarray([.2, .2], dtype=np.float32), class_id=np.asarray([2, 2]))
        first = tracker.update(strong)
        second = tracker.update(weak)
        self.assertEqual(len(first), 1)
        self.assertEqual(second.tracker_id.tolist(), first.tracker_id.tolist())  # sadece süren iz


class TeamTests(unittest.TestCase):
    def test_vote_requires_clear_majority(self):
        self.assertEqual(vote([0, 0, 0, 1]), 0)
        self.assertEqual(vote([0, 1]), -1)
        self.assertEqual(vote([-1, -1]), -1)
        self.assertEqual(vote([1, -1, 1]), 1)

    def test_torso_box_is_upper_middle(self):
        np.testing.assert_allclose(torso_box([0, 0, 10, 100]), [2, 15, 8, 55])

    def test_overlapping_box_is_not_sampled(self):
        boxes = np.asarray([[0, 0, 10, 30], [5, 0, 15, 30], [50, 0, 60, 30]], dtype=np.float32)
        self.assertFalse(isolated(boxes, 0))
        self.assertTrue(isolated(boxes, 2))

    def test_collector_samples_spaced_clean_crops(self):
        collector = CropCollector(fps=4, per_track=3)
        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        tracked = sv.Detections(xyxy=np.asarray([[10, 10, 30, 70]], dtype=np.float32),
                                confidence=np.asarray([.9], dtype=np.float32),
                                class_id=np.asarray([2]), tracker_id=np.asarray([7]))
        for index in range(20):
            collector.offer(frame, index, tracked)
        self.assertEqual(len(collector.crops[7]), 3)

    def test_staged_clustering_sets_aside_small_third_group(self):
        import umap
        from backend.teams import TeamClassifier
        classifier = TeamClassifier.__new__(TeamClassifier)  # SigLIP yüklemeden
        classifier.umap, classifier.stages = umap, []
        rng = np.random.default_rng(0)
        # İki yakın takım + uzakta küçük bir grup (ör. sarı formalı hakem/kaleci)
        team_a = rng.normal(0, .3, (60, 16)) + np.r_[1.5, np.zeros(15)]
        team_b = rng.normal(0, .3, (60, 16)) - np.r_[1.5, np.zeros(15)]
        other = rng.normal(0, .3, (12, 16)) + np.r_[0, 40, np.zeros(14)]
        classifier.fit_features(np.vstack([team_a, team_b, other]))
        labels = classifier.predict_features(np.vstack([team_a[:10], team_b[:10], other[:5]]))
        self.assertEqual(len(set(labels[:10]) - {-1}), 1)
        self.assertEqual(len(set(labels[10:20]) - {-1}), 1)
        self.assertNotEqual(max(labels[:10]), max(labels[10:20]))
        self.assertTrue((labels[20:] < 0).all())  # -2 'diğer' küme veya -1 aykırı

    def test_classify_tracks_votes_per_track(self):
        classifier = Mock()
        classifier.embed.side_effect = lambda crops: np.asarray([[c[0, 0, 0]] for c in crops], dtype=np.float32)
        classifier.predict_features.side_effect = lambda f: np.where(f[:, 0] > 100, 1, 0)
        red, blue = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 200, np.uint8)
        crops = {1: [red] * 6, 2: [blue] * 5 + [red], 3: [red, blue]}
        teams, _ = track_votes(crop_labels(classifier, crops, [1, 2, 3]))
        self.assertEqual(teams, {1: 0, 2: 1, 3: -1})


class PostprocessTests(unittest.TestCase):
    def test_class_vote_is_confidence_weighted(self):
        records = [record([[0, 0, 10, 30]], [1], cls=[3], conf=[.9]),
                   record([[0, 0, 10, 30]], [1], cls=[2], conf=[.3]),
                   record([[0, 0, 10, 30]], [1], cls=[2], conf=[.3])]
        self.assertEqual(class_vote(records), {1: 3})

    def test_stitch_joins_nearby_gap_and_renumbers(self):
        records = [record([[100, 100, 110, 130]], [5]) for _ in range(10)]
        records += [record([], []) for _ in range(5)]
        records += [record([[104, 100, 114, 130]], [9]) for _ in range(10)]  # aynı yerde yeni ID
        mapping = stitch(records, 10, {5: 2, 9: 2}, {5: 0, 9: 0})
        self.assertEqual(mapping[9], mapping[5])
        result = assign_numbers(records, mapping, {5: 2, 9: 2}, {5: 0, 9: 0}, 10, 3)
        self.assertEqual(result["team"], {2: 0})  # takım 0'ın ilk saha oyuncusu numarası
        self.assertEqual(records[0]["tid"].tolist(), [2])
        self.assertEqual(records[-1]["tid"].tolist(), [2])

    def test_stitch_refuses_far_jump_or_other_team(self):
        records = [record([[100, 100, 110, 130]], [5]) for _ in range(5)]
        records += [record([[900, 100, 910, 130]], [9]) for _ in range(5)]  # 1 karede çok uzak
        self.assertNotEqual(*[stitch(records, 10, {5: 2, 9: 2}, {})[t] for t in (5, 9)])
        records = [record([[100, 100, 110, 130]], [5]) for _ in range(5)]
        records += [record([[101, 100, 111, 130]], [9]) for _ in range(5)]
        mapping = stitch(records, 10, {5: 2, 9: 2}, {5: 0, 9: 1})
        self.assertNotEqual(mapping[5], mapping[9])

    def test_one_frame_fragment_does_not_steal_the_link(self):
        """Mac9: oyuncunun izi 5 biter; 3 kare sonra üzerinde tek karelik kırıntı (7) ve asıl devamı (9)
        aynı karede başlar. Kırıntı bağlantıyı kapınca 9 uzaktaki başka bir ize (6) bağlanıyordu."""
        records = [record([[100, 100, 110, 130], [400, 100, 410, 130]], [5, 6]) for _ in range(10)]
        records = records[:3] + [record([[100, 100, 110, 130]], [5]) for _ in range(7)]  # 6 erken biter
        records += [record([], []) for _ in range(2)]
        records += [record([[101, 100, 111, 130], [108, 100, 118, 130]], [7, 9])]
        records += [record([[108, 100, 118, 130]], [9]) for _ in range(10)]
        classes, teams = {5: 2, 6: 2, 7: 2, 9: 2}, {5: 0, 6: 0, 7: 0, 9: 0}
        mapping = stitch(records, 10, classes, teams)
        self.assertEqual(mapping[9], mapping[5])
        self.assertEqual(mapping[7], 7)
        self.assertNotEqual(mapping[6], mapping[9])

    def test_overlapping_handoff_is_joined_without_double_boxes(self):
        """Takipçi aynı kişiye ikinci iz (9) açıp eskisini (5) 5 kare sonra bırakıyor: bağlanır, çakışan
        karelerde tek kutu kalır. Çakışan ama uzaktaki kişi (8) bağlanmaz."""
        records = [record([[100, 100, 110, 130]], [5], conf=[.8]) for _ in range(10)]
        records += [record([[100, 100, 110, 130], [102, 101, 112, 131], [300, 100, 310, 130]], [5, 9, 8],
                           conf=[.5, .9, .9]) for _ in range(5)]
        records += [record([[103, 100, 113, 130], [300, 100, 310, 130]], [9, 8]) for _ in range(10)]
        classes, teams = {5: 2, 8: 2, 9: 2}, {5: 0, 8: 0, 9: 0}
        mapping = stitch(records, 10, classes, teams)
        self.assertEqual(mapping[9], mapping[5])
        self.assertNotEqual(mapping[8], mapping[5])
        self.assertEqual(drop_chain_duplicates(records, mapping), 5)
        self.assertEqual(records[12]["tid"].tolist(), [9, 8])  # güveni yüksek olan kaldı
        assign_numbers(records, mapping, classes, teams, 10, 3)
        self.assertEqual({int(records[f]["tid"][0]) for f in (0, 12, 24)}, {2})

    def test_short_noise_tracks_are_dropped(self):
        records = [record([[0, 0, 10, 30], [50, 0, 60, 30]], [1, 2]) for _ in range(2)]
        records += [record([[0, 0, 10, 30]], [1]) for _ in range(8)]
        assign_numbers(records, {1: 1, 2: 2}, {1: 2, 2: 2}, {1: 0, 2: 0}, 10, 5)
        self.assertEqual(records[0]["tid"].tolist(), [2])


class IdentityTests(unittest.TestCase):
    def test_team_pools_keep_numbers_apart(self):
        # takım 0: üç oyuncu, takım 1: iki oyuncu + kaleci, bir hakem, takımı bilinmeyen biri
        boxes = [[i * 40, 0, i * 40 + 10, 30] for i in range(8)]
        records = [record(boxes, [1, 2, 3, 4, 5, 6, 7, 8], cls=[2, 2, 2, 2, 2, 1, 3, 2]) for _ in range(5)]
        classes = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1, 7: 3, 8: 2}
        teams = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 8: -1}
        result = assign_numbers(records, {t: t for t in range(1, 9)}, classes, teams, 10, 3)
        self.assertEqual(records[0]["tid"].tolist(), [2, 3, 4, 13, 14, 12, 23, 30])
        self.assertEqual(result["team"], {2: 0, 3: 0, 4: 0, 13: 1, 14: 1, 12: 1, 23: -1, 30: -1})
        self.assertEqual(records[0]["cls"].tolist(), [2, 2, 2, 2, 2, 1, 3, 2])

    def test_full_team_reuses_nearest_free_number_and_overflows(self):
        # 11 saha oyuncusu aynı anda: 10'u 2..11, fazlası 30+ (yanlış takım/yedek olabilir)
        pitch = [[.08 * i, .5] for i in range(11)]
        boxes = [[i * 40, 0, i * 40 + 10, 30] for i in range(11)]
        records = [record(boxes, list(range(1, 12)), pitch=pitch) for _ in range(5)]
        records += [record([], [], pitch=np.zeros((0, 2))) for _ in range(100)]
        # 10 sn sonra (birleştirme süresinin dışında) 4. oyuncunun kaybolduğu yerde biri belirir
        records += [record([[0, 0, 10, 30]], [20], pitch=[[.08 * 3 + .01, .5]]) for _ in range(5)]
        classes = {t: 2 for t in list(range(1, 12)) + [20]}
        teams = {t: 0 for t in classes}
        mapping = stitch(records, 10, classes, teams)
        self.assertNotEqual(mapping[20], mapping[4])
        assign_numbers(records, mapping, classes, teams, 10, 3)
        self.assertEqual(records[0]["tid"].tolist(), list(range(2, 12)) + [30])
        self.assertEqual(records[-1]["tid"].tolist(), [5])  # 4. oyuncunun numarası (2,3,4,5…)

    def test_short_wait_for_free_number_hides_frames_instead_of_extra_number(self):
        # Takımda 10 saha oyuncusu; 11. kişi 10. oyuncu bitmeden 2 kare önce başlıyor (havuz dolu).
        # 2 kare için geçici 30+ numara yerine o kareler çizilmez, sonra boşalan numarayı alır.
        boxes = [[i * 40, 0, i * 40 + 10, 30] for i in range(11)]
        records = [record(boxes[:10], list(range(1, 11))) for _ in range(10)]
        records += [record(boxes, list(range(1, 12))) for _ in range(2)]
        records += [record(boxes[:9] + boxes[10:], list(range(1, 10)) + [11]) for _ in range(10)]
        classes, teams = {t: 2 for t in range(1, 12)}, {t: 0 for t in range(1, 12)}
        result = assign_numbers(records, {t: t for t in range(1, 12)}, classes, teams, 10, 3)
        self.assertEqual(records[10]["tid"].tolist(), list(range(2, 12)))
        self.assertEqual(records[12]["tid"].tolist(), list(range(2, 11)) + [11])
        self.assertNotIn(30, result["team"])

    def test_team_change_inside_track_splits_at_crossing(self):
        # a (takım 0) soldan sağa, b (takım 1) sağdan sola; 10. karede üst üste biniyorlar ve
        # takipçi ID'leri değiştiriyor: iz 1 önce a sonra b, iz 2 önce b sonra a.
        def box(x):
            return [x, 0, x + 20, 50]
        records = []
        for f in range(21):
            a, b = box(10 * f), box(200 - 10 * f)
            records.append(record([a, b] if f < 10 else [b, a], [1, 2]))
        frames = [0, 2, 4, 6, 14, 16, 18, 20]
        labels = {1: np.asarray([0, 0, 0, 0, 1, 1, 1, 1]), 2: np.asarray([1, 1, 1, 1, 0, 0, 0, 0])}
        labels, _, swaps, splits = split_on_team_change(records, labels, {1: frames, 2: frames})
        self.assertEqual(len(swaps), 1)
        self.assertIn(swaps[0][2], (10, 11))  # 10. karede kutular aynı: iki kare de tutarlı
        self.assertEqual(splits, [])
        self.assertEqual({tid: set(own.tolist()) for tid, own in labels.items()}, {1: {0}, 2: {1}})
        teams = {tid: int(np.bincount(own).argmax()) for tid, own in labels.items()}
        classes = {tid: 2 for tid in teams}
        mapping = stitch(records, 10, classes, teams)
        assign_numbers(records, mapping, classes, teams, 10, 3)
        number_a = records[0]["tid"][0]  # a başta x=0
        last = records[-1]
        self.assertEqual(last["tid"][int(np.argmax(last["xyxy"][:, 0]))], number_a)  # a sonda x=200

    def test_goalkeeper_crossing_player_swaps_by_model_class(self):
        # Kaleci k (sınıf 1) soldan sağa, oyuncu p (takım 0) sağdan sola; 20. karede kesişiyorlar ve
        # takipçi ID'leri değiştiriyor. Kalecinin takım etiketi yok → takım takası göremez; modelin
        # sınıfı ise iki izde ters yönde kalıcı değişiyor.
        def box(x, y):
            return [x, y, x + 20, y + 40]
        records = []
        for f in range(40):
            k, p = box(100 + 5 * f, 300), box(300 - 5 * f, 306)
            records.append(record([k, p] if f < 20 else [p, k], [1, 2], cls=[1, 2] if f < 20 else [2, 1]))
        labels = {2: np.asarray([0, 0, 0, -2, -2])}
        crops = {2: [2, 6, 10, 24, 28]}
        labels, crop_frames, swaps = swap_crossed_roles(records, labels, crops, 10)
        self.assertEqual(swaps, [(1, 2, 20)])
        for f in (0, 19, 20, 39):  # iz 1 baştan sona kaleci
            self.assertEqual(records[f]["cls"][records[f]["tid"] == 1].tolist(), [1])
        self.assertEqual((labels[1].tolist(), crop_frames[1]), ([-2, -2], [24, 28]))
        self.assertEqual((labels[2].tolist(), crop_frames[2]), ([0, 0, 0], [2, 6, 10]))
        # Tek başına sınıf değişimi (eşi yok) takas sayılmaz
        alone = [record([box(5 * f, 0)], [1], cls=[1 if f < 20 else 2]) for f in range(40)]
        self.assertEqual(swap_crossed_roles(alone, {}, {}, 10)[2], [])

    def test_label_noise_does_not_split(self):
        frames = list(range(0, 20, 2))
        self.assertEqual(change_windows([0, 0, 0, 1, 1, 0, 0, 0, 0, 0], frames), [])
        self.assertEqual(change_windows([0, 0, -1, 0, 1, -2, 1, 1, 1, 1], frames), [(6, 8, 0, 1)])

    def test_unpaired_team_change_splits_track(self):
        # Takipçi kaybettiği oyuncunun ID'sini yakındaki rakibe verdi; eski oyuncunun izi yok
        records = [record([[10 * f, 0, 10 * f + 20, 50]], [1]) for f in range(20)]
        frames = [0, 2, 4, 6, 12, 14, 16, 18]
        labels, crop_frames, swaps, splits = split_on_team_change(
            records, {1: np.asarray([0, 0, 0, 0, 1, 1, 1, 1])}, {1: frames})
        self.assertEqual(swaps, [])
        self.assertEqual(len(splits), 1)
        new = splits[0][2]
        self.assertEqual(labels[1].tolist(), [0, 0, 0, 0])
        self.assertEqual(labels[new].tolist(), [1, 1, 1, 1])
        self.assertTrue(all(r["tid"][0] == (1 if i < splits[0][1] else new) for i, r in enumerate(records)))

    def test_non_team_player_becomes_keeper_or_referee(self):
        box = [[0, 0, 10, 30]]
        records = [record(box * 3, [1, 2, 3], pitch=[[.05, .5], [.5, .5], [.5, .3]]) for _ in range(5)]
        crops = {1: 5, 2: 5, 3: 5}
        roles = reassign_roles(records, {1: 2, 2: 2, 3: 2}, {1: 1.0, 2: .9, 3: .2}, crops)
        self.assertEqual(roles, {1: 1, 2: 3, 3: 2})  # ceza sahasında → kaleci, ortada → hakem
        # Az kırpıntı veya kalibrasyon yokken: kaleci denmez, en fazla hakem
        self.assertEqual(reassign_roles(records, {1: 2}, {1: 1.0}, {1: 2}), {1: 2})
        uncalibrated = [record(box, [1]) for _ in range(5)]
        self.assertEqual(reassign_roles(uncalibrated, {1: 2}, {1: 1.0}, {1: 5}), {1: 3})

    def test_appearance_fixes_referee_player_confusion(self):
        """Forma görünüşü: hakem formalı "oyuncu" → hakem, takım formalı "hakem" → oyuncu;
        model çok eminse hakem kalır; hakem forması bir takımınkine çok benziyorsa dokunulmaz."""
        kit = lambda axis, n, noise=0.: np.tile(np.eye(3)[axis] + noise, (n, 1))
        features = {1: kit(0, 6), 2: kit(1, 6), 3: kit(2, 200),  # örnek izler (hakem merkezi = 3)
                    4: kit(2, 5),  # model "oyuncu", forma hakem
                    5: kit(0, 5),  # model "hakem" (az emin), forma takım 0
                    6: kit(0, 5),  # model "hakem" (çok emin), forma takım 0
                    7: kit(2, 2),  # kısa iz, iki kırpıntı da hakem
                    8: np.r_[kit(2, 2), kit(0, 1)],  # kısa iz, karışık → karar yok
                    9: kit(2, 1),  # tek kırpıntı → karar yok
                    10: np.tile(np.array([.45, .45, .77]) / np.linalg.norm([.45, .45, .77]), (5, 1)),  # hakeme en yakın ama benzemiyor (çimde leke)
                    11: kit(2, 5)}  # hakem formalı ama ceza sahasında → kaleci kuralına kalır
        labels = {tid: np.where(f.argmax(1) == 2, -2, f.argmax(1)) for tid, f in features.items()}  # -2 = diğer
        track_class = {1: 2, 2: 2, 3: 3, 4: 2, 5: 3, 6: 3, 7: 2, 8: 2, 9: 2, 10: 2, 11: 2}
        shares = {3: {3: .9}, 5: {3: .6, 2: .4}, 6: {3: .9, 2: .1}}
        unlike = set()
        roles = appearance_roles(track_class, labels, features, shares, {4: .1, 11: .9}, unlike)
        self.assertEqual(roles, {1: 2, 2: 2, 3: 3, 4: 3, 5: 2, 6: 3, 7: 3, 8: 2, 9: 2, 10: 2, 11: 2})
        self.assertEqual(unlike, {6})  # model çok emin, hakem kalır ama forması hakem forması değil
        # hakem forması takım 0'ınkiyle neredeyse aynı → görünüş ayırt edemez, değişiklik yok
        similar = {**features, 3: kit(0, 200, .01), 4: kit(0, 5, .01)}
        self.assertEqual(appearance_roles(track_class, labels, similar, shares), track_class)

    def test_referee_clustered_into_a_team_is_judged_without_own_crops(self):
        """Takım kümelemesi hakemi takım 0'a koymuş (Mac9): kırpıntıları takım 0 merkezini kendine
        çeker. İzin kendi kırpıntıları merkezden çıkarılınca hakem formasına en yakın çıkar → hakem."""
        unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
        referee_kit, off_kit = unit([.3, 0, .954]), unit([.4, 0, .917])
        features = {1: np.tile(np.eye(3)[0], (6, 1)), 2: np.tile(np.eye(3)[1], (6, 1)),
                    3: np.r_[np.tile(np.eye(3)[2], (180, 1)), np.tile(off_kit, (20, 1))],  # hakem örnekleri
                    12: np.tile(referee_kit, (40, 1))}  # model "oyuncu", kümeleme "takım 0"
        labels = {1: np.zeros(6, int), 2: np.ones(6, int), 3: np.full(200, -2), 12: np.zeros(40, int)}
        track_class = {1: 2, 2: 2, 3: 3, 12: 2}
        roles = appearance_roles(track_class, labels, features, {3: {3: .9}, 12: {2: .96, 3: .04}})
        self.assertEqual(roles, {1: 2, 2: 2, 3: 3, 12: 3})

    def test_sideline_staff_called_referee_is_flagged(self):
        """Mac7: kenardaki sarı yelekli görevli modelce %100 "hakem", kırpıntıları takım formasına yakın.
        Hakem örneği sayılsa da (≥4 kırpıntı) sınıfı değişmez, unlike_referee kümesine girer; orta
        hakem girmez. Kısa izde kırpıntıların hepsi takım formasına yakın olmalı; tek kırpıntıya karar yok."""
        unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
        kit = lambda axis, n: np.tile(np.eye(3)[axis], (n, 1))
        features = {1: kit(0, 6), 2: kit(1, 6), 3: kit(2, 100),  # takım 0, takım 1, orta hakem
                    13: np.tile(unit([0, 1, .35]), (6, 1)),  # görevli: takım 1'e yakın
                    14: kit(0, 2), 15: kit(0, 1)}  # kısa iz (hepsi takım), tek kırpıntı
        labels = {1: np.zeros(6, int), 2: np.ones(6, int), 3: np.full(100, -2), 13: np.ones(6, int),
                  14: np.zeros(2, int), 15: np.zeros(1, int)}
        track_class = {1: 2, 2: 2, 3: 3, 13: 3, 14: 3, 15: 3}
        shares = {3: {3: .9}, 13: {3: 1.0}, 14: {3: 1.0}, 15: {3: 1.0}}
        unlike = set()
        self.assertEqual(appearance_roles(track_class, labels, features, shares, None, unlike), track_class)
        self.assertEqual(unlike, {13, 14})

    def test_unlike_referee_on_touchline_is_off_pitch(self):
        """Forması hakem formasına benzemeyen "hakem" taç çizgisindeyse atılır; saha içindeyse, sınıfı
        hakem değilse ya da hakem forması taşıyorsa kalır."""
        near_line, inside = .5 / 68, 10 / 68  # çizginin 0.5 m ve 10 m içi (normalize y)
        records = []
        for _ in range(4):
            r = record([[0, 0, 10, 30]] * 4, [21, 22, 23, 24], cls=[3, 3, 3, 2],
                       pitch=[[.4, near_line], [.5, near_line], [.6, inside], [.7, near_line]])
            r["calibration"] = "ptz"
            records.append(r)
        track_class = {21: 3, 22: 3, 23: 3, 24: 2}
        self.assertEqual(off_pitch_tracks(records, track_class, {}, {21, 23, 24}), {21})
        self.assertEqual(off_pitch_tracks(records, track_class, {}), set())

    def test_goalkeeper_joins_nearest_team(self):
        boxes = [[0, 0, 10, 30], [20, 0, 30, 30], [500, 0, 510, 30], [520, 0, 530, 30], [40, 0, 50, 30]]
        records = [record(boxes, [1, 2, 3, 4, 5], cls=[2, 2, 2, 2, 1]) for _ in range(3)]
        teams = goalkeeper_teams(records, {1: 2, 2: 2, 3: 2, 4: 2, 5: 1}, {1: 0, 2: 0, 3: 1, 4: 1})
        self.assertEqual(teams, {5: 0})


class BallTests(unittest.TestCase):
    def frames(self, centers, extra=None, people=((0, 0, 1, 1),)):
        result = []
        person = np.asarray([[300, 300, 320, 354]], dtype=np.float32)  # boy 54 px = 30 px/m
        for index, (x, y) in enumerate(centers):
            boxes = [[x - 3, y - 3, x + 3, y + 3]]
            conf = [.6]
            if extra and index in extra:
                boxes.append(extra[index][0])
                conf.append(extra[index][1])
            result.append({"balls": np.asarray(boxes, dtype=np.float32), "conf": np.asarray(conf),
                           "keep": np.ones(len(boxes), dtype=bool), "people": person})
        return result

    def test_consistent_trajectory_beats_isolated_false_positive(self):
        centers = [(100 + 5 * i, 100) for i in range(10)]
        # Kare 5'te uzakta daha güvenli ama tek karelik yanlış aday (ör. krampon)
        frames = self.frames(centers, extra={5: ([600, 600, 606, 606], .9)})
        frames[5]["conf"][0] = .3
        boxes = select_ball(frames, 10)
        self.assertTrue(all(b is not None for b in boxes))
        self.assertLess(abs((boxes[5][0] + boxes[5][2]) / 2 - 125), 1)

    def test_short_gap_is_interpolated_and_off_pitch_dropped(self):
        frames = self.frames([(100 + 5 * i, 100) for i in range(6)])
        frames[2]["balls"] = np.zeros((0, 4), dtype=np.float32)
        frames[2]["conf"] = np.zeros(0)
        frames[2]["keep"] = np.zeros(0, dtype=bool)
        frames[4]["keep"] = np.asarray([False])
        boxes = select_ball(frames, 10)
        self.assertIsNotNone(boxes[2])
        self.assertAlmostEqual(float((boxes[2][0] + boxes[2][2]) / 2), 110, places=3)
        self.assertIsNotNone(boxes[4])  # saha dışı aday atıldı, araya yorum yapıldı

    def test_penalty_spot_is_not_ball_unless_kicked(self):
        def frames(spots):
            result = []
            for position in spots:
                pitch = np.asarray([position], dtype=float) / (105.0, 68.0)
                result.append({"balls": np.asarray([[400, 300, 406, 306]], dtype=np.float32),
                               "conf": np.asarray([.7]), "keep": np.asarray([True]),
                               "people": np.zeros((0, 4)), "pitch": pitch})
            return result
        # Durağan aday penaltı noktasında (0.5 m hata) ve hiç hareket etmiyor → işaret, top değil
        still = frames([(11.4, 34.2)] * 20)
        self.assertTrue(all(mark.all() for mark in spot_marks(still, 10)))
        self.assertTrue(all(box is None for box in select_ball(still, 10)))
        # Aynı aday, ardından top noktadan uzaklaşıyor (penaltı vuruşu) → korunur
        kick = frames([(11.4, 34.2)] * 10 + [(11 + 2.0 * i, 34) for i in range(1, 8)])
        self.assertFalse(any(mark.any() for mark in spot_marks(kick, 10)))
        self.assertIsNotNone(select_ball(kick, 10)[3])
        # Kalibrasyon yoksa karar verilmez; orta nokta da işarettir
        self.assertFalse(spot_marks([dict(still[0], pitch=None)], 10)[0].any())
        self.assertTrue(spot_marks(frames([(52.5, 34.6)] * 5), 10)[0].all())

    def test_zoom_centers_follow_known_ball(self):
        box = lambda x: np.asarray([x - 3, 447, x + 3, 453], dtype=float)
        chosen = [box(800)] + [None] * 3 + [box(900)] + [None] * 14
        frames = [{"balls": np.asarray([b if b is not None else box(0)], np.float32), "conf": np.asarray([.6]),
                   "keep": np.asarray([True]), "people": np.zeros((0, 4))} for b in chosen]
        centers = zoom_centers(chosen, frames, 10)
        self.assertEqual(window_at(centers[2], (1600, 900)), (530, 270, 1170, 630))  # iki ucun ortası
        self.assertEqual(sorted(centers), [1, 2, 3] + list(range(5, 15)))  # ≤1 sn (10 kare) yakın
        self.assertEqual(window_at(centers[14], (1600, 900))[:2], (580, 270))  # yalnız önceki top
        self.assertEqual(window_at((5, 5), (1600, 900))[:2], (0, 0))  # pencere karenin içinde kalır
        self.assertIsNone(window_at((5, 5), (640, 360)))  # büyütme kazancı yok
        # Seçilen top zayıf ve ayakta → doğrulama için yakın çekim
        frames[0].update(conf=np.asarray([.3]), people=np.asarray([[790, 400, 810, 452]], np.float32))
        self.assertIn(0, zoom_centers(chosen, frames, 10))

    def test_zoom_rejects_cleat_and_keeps_confirmed_ball(self):
        person = np.asarray([[90, 60, 110, 104]], np.float32)  # ayak bölgesi y 93–106
        frames = [{"balls": np.asarray([[98, 98, 104, 104]], np.float32), "conf": np.asarray([.3]),
                   "keep": np.asarray([True]), "people": person} for _ in range(13)]
        window = (0, 0, 640, 360)
        nothing = (window, np.zeros((0, 4)), np.zeros(0), np.zeros(0, bool), None)
        weak_echo = (window, np.asarray([[98, 98, 104, 104]]), np.asarray([.1]), np.asarray([True]), None)
        confirmed = (window, np.asarray([[99, 98, 105, 104], [300, 200, 306, 206]]), np.asarray([.5, .4]),
                     np.asarray([True, True]), None)
        found = {0: weak_echo,  # yakından yalnız .1, ±0.5 sn içinde doğrulama da yok → krampon
                 9: nothing,  # yakında top yok ama 12. karede aynı yerde doğrulandı → korunur
                 12: confirmed}
        self.assertEqual(apply_zoom(frames, found, 10), 1)
        self.assertEqual(frames[0]["keep"].tolist(), [False])  # krampon; yakın çekim yankısı eklenmez
        self.assertEqual(frames[9]["keep"].tolist(), [True])
        self.assertEqual(len(frames[12]["balls"]), 3)  # yakın çekim algılamaları (güvenleriyle) eklenir
        self.assertEqual(frames[12]["balls"][2].tolist(), [300, 200, 306, 206])
        # Top bu karede zaten seçilmiş ve doğrulanmışsa yeni rakip aday eklenmez
        again = [{"balls": np.asarray([[98, 98, 104, 104]], np.float32), "conf": np.asarray([.3]),
                  "keep": np.asarray([True]), "people": person} for _ in range(13)]
        chosen = [None] * 12 + [again[12]["balls"][0]]
        apply_zoom(again, {12: confirmed}, 10, chosen)
        self.assertEqual(len(again[12]["balls"]), 1)

    def test_zoom_candidates_fill_missed_frames(self):
        frames = self.frames([(100 + 5 * i, 100) for i in range(20)])
        for index in range(6, 14):  # tam karede top 0.8 sn kaçmış (doldurma sınırı 0.5 sn)
            frames[index].update(balls=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0),
                                 keep=np.zeros(0, dtype=bool))
        frames[3]["pitch"] = np.asarray([[.5, .5]])
        self.assertTrue(all(select_ball(frames, 10)[i] is None for i in range(7, 13)))
        found = {i: (np.asarray([[97 + 5 * i, 97, 103 + 5 * i, 103]]), np.asarray([.3]), np.asarray([True]), None)
                 for i in range(6, 14)}
        found[3] = (np.asarray([[600, 600, 606, 606]]), np.asarray([.2]), np.asarray([False]), np.asarray([[2., 2.]]))
        add_candidates(frames, found)
        self.assertEqual(len(frames[3]["balls"]), 2)  # eski aday başta kalır
        self.assertEqual(frames[3]["pitch"].tolist(), [[.5, .5], [2., 2.]])
        boxes = select_ball(frames, 10)
        self.assertTrue(all(b is not None for b in boxes))
        self.assertAlmostEqual(float((boxes[9][0] + boxes[9][2]) / 2), 145, places=3)


class CalibrationConsistencyTests(unittest.TestCase):
    def keypoints(self, xy):
        class Keypoints:
            def __len__(self):
                return 1
        result = Keypoints()
        result.xy, result.conf = Mock(), Mock()
        result.xy.cpu.return_value.numpy.return_value = np.asarray(xy, dtype=np.float32)[None]
        result.conf.cpu.return_value.numpy.return_value = np.ones((1, 32), dtype=np.float32)
        return Mock(keypoints=result)

    def test_mirrored_solution_is_rejected_then_accepted_if_it_persists(self):
        xy = (VERTICES * (800, 500) * .8 + (50, 40)).astype(np.float32)
        mirrored = xy.copy()
        mirrored[:, 0] = 800 - mirrored[:, 0]  # sol/sağ karışması
        model = Mock()
        model.predict.side_effect = [[self.keypoints(xy)]] + [[self.keypoints(mirrored)]] * 6
        calibration = FieldCalibration(cv2, 10)  # 0.5 sn = 5 kare red
        frame = np.zeros((500, 800, 3), dtype=np.uint8)
        first = calibration.update(model, frame, {})[0]
        self.assertIsNotNone(first)
        second = calibration.update(model, frame, {})[0]
        self.assertTrue(second is None or deviation(cv2, second, first) < 3)  # ayna çözüm alınmadı
        results = [calibration.update(model, frame, {})[0] for _ in range(5)]
        self.assertIsNotNone(results[-1])
        self.assertGreater(deviation(cv2, results[-1], first), 10)  # kalıcıysa kabul edildi


if __name__ == "__main__":
    unittest.main()
