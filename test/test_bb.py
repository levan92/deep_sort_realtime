import os
import unittest
import time
from datetime import datetime

try:
    import torch

    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "is_available"):
        GPU = torch.accelerator.is_available()
    else:
        GPU = torch.cuda.is_available() or (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    GPU = GPU and not os.environ.get("USE_CPU")
    TORCH_INSTALLED = True
except ModuleNotFoundError:
    GPU = False
    TORCH_INSTALLED = False


class TestModule(unittest.TestCase):
    def test_hbb(self):

        from deep_sort_realtime.deepsort_tracker import DeepSort

        import numpy as np

        today = datetime.now().date()
        if TORCH_INSTALLED:
            embedder = "mobilenet"
            embeds = None
        else:
            embedder = None

        tracker = DeepSort(
            max_age=30,
            nn_budget=100,
            nms_max_overlap=1.0,
            embedder=embedder,
            today=today,
            embedder_gpu=GPU,
        )

        tic = time.perf_counter()
        print()
        print("FRAME1")
        frame1 = np.ones((1080, 1920, 3), dtype=np.uint8) * 255
        detections1 = [
            ([0, 0, 50, 50], 0.5, "person"),
            ([50, 50, 50, 50], 0.5, "person"),
        ]

        if embedder is None:
            embeds = [np.array([0.1, 0.1, 0.1, 0.1]), np.array([-1.0, 1.0, 0.5, -0.5])]

        tracks = tracker.update_tracks(
            detections1, frame=frame1, today=datetime.now().date(), embeds=embeds
        )

        for track in tracks:
            print(track.track_id)
            print(track.to_tlwh())

        print()
        print("FRAME2")
        # assume new frame
        frame2 = frame1
        detections2 = [
            ([10, 10, 60, 60], 0.8, "person"),
            ([60, 50, 50, 50], 0.7, "person"),
        ]

        if embedder is None:
            embeds = [np.array([0.1, 0.1, 0.1, 0.1]), np.array([-1.1, 1.0, 0.5, -0.5])]

        masks = [
            np.random.randint(0, 1, size=frame2.shape[:2], dtype=bool),
            np.random.randint(0, 1, size=frame2.shape[:2], dtype=bool),
        ]

        tracks = tracker.update_tracks(
            detections2, frame=frame2, today=datetime.now().date(), embeds=embeds, instance_masks=masks,
        )

        for track in tracks:
            print(track.track_id)
            print(track.to_tlwh())
            assert track.get_instance_mask() is not None
            print(track.get_instance_mask().shape)

        print()
        print("FRAME3")
        # assume new frame
        frame3 = frame1
        detections3 = [
            ([20, 20, 70, 70], 0.8, "person"),
            ([70, 50, 50, 50], 0.7, "person"),
        ]
        if embedder is None:
            embeds = [np.array([0.1, 0.1, 0.1, 0.1]), np.array([-1.1, 1.0, 0.5, -0.5])]

        tracks = tracker.update_tracks(
            detections3, frame=frame3, today=datetime.now().date(), embeds=embeds
        )
        for track in tracks:
            print(track.track_id)
            print(track.to_tlwh())

        print()
        print("FRAME4")
        # assume new frame
        frame4 = frame1
        detections4 = [([10, 10, 60, 60], 0.8, "person")]

        if embedder is None:
            embeds = [np.array([0.1, 0.1, 0.1, 0.1])]

        tracks = tracker.update_tracks(detections4, frame=frame4, embeds=embeds)
        for track in tracks:
            print(track.track_id)
            print(track.to_tlwh())

        toc = time.perf_counter()
        print(f"Avrg Duration per update: {(toc-tic)/4}")
        return True

    def test_obb(self):

        from deep_sort_realtime.deepsort_tracker import DeepSort

        import numpy as np

        if TORCH_INSTALLED:
            embedder = "mobilenet"
            embeds = None
        else:
            embedder = None
            embeds = [np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.1, 0.1, 0.1])]

        tracker = DeepSort(
            max_age=30,
            nn_budget=100,
            nms_max_overlap=1.0,
            embedder=embedder,
            polygon=True,
            embedder_gpu=GPU,
        )

        tic = time.perf_counter()

        print()
        print("FRAME1")
        frame1 = np.ones((1080, 1920, 3), dtype=np.uint8) * 255
        detections1 = [
            [[0, 0, 10, 0, 10, 10, 0, 10], [20, 20, 30, 20, 30, 30, 20, 30]],
            [0, 1],
            [0.5, 0.5],
        ]
        tracks = tracker.update_tracks(detections1, frame=frame1, embeds=embeds)

        correct_ans = [
            np.array([0.0, 0.0, 11.0, 11.0]),
            np.array([20.0, 20.0, 11.0, 11.0]),
        ]
        for track, ans in zip(tracks, correct_ans):
            print(track.track_id)
            ltwh = track.to_ltwh()
            print(ltwh)
            np.testing.assert_allclose(ltwh, ans)

        print()
        print("FRAME2")
        # assume new frame
        frame2 = frame1
        detections2 = [
            [[0, 0, 10, 0, 15, 10, 0, 15], [25, 20, 30, 20, 30, 30, 25, 30]],
            [0, 1],
            [0.5, 0.6],
        ]
        tracks = tracker.update_tracks(detections2, frame=frame2, embeds=embeds)

        correct_ans = [
            np.array([0.0, 0.0, 15.33884298, 15.33884298]),
            np.array([22.21844112, 20.0, 10.90196074, 11.0]),
        ]
        for track, ans in zip(tracks, correct_ans):
            print(track.track_id)
            ltwh = track.to_ltwh()
            print(ltwh)
            np.testing.assert_allclose(ltwh, ans)

        print()
        print("FRAME3")
        # assume new frame
        frame3 = frame1
        detections3 = [
            [[0, 0, 10, 0, 15, 10, 10, 15], [20, 20, 30, 20, 30, 30, 25, 30]],
            [0, 3],
            [0.5, 0.6],
        ]
        tracks = tracker.update_tracks(detections3, frame=frame3, embeds=embeds)

        correct_ans = [
            np.array([0.0, 0.0, 16.12303476, 16.12303476]),
            np.array([20.63971341, 20.0, 10.90477995, 11.0]),
        ]
        for track, ans in zip(tracks, correct_ans):
            print(track.track_id)
            ltwh = track.to_ltwh()
            print(ltwh)
            np.testing.assert_allclose(ltwh, ans)

        print()
        print("FRAME4")
        # assume new frame
        frame4 = frame1
        detections4 = [
            [
                [0.0, 5.0, 15.0, 5.0, 15.0, 10.0, 10.0, 25.0],
                [20.0, 20.0, 30.0, 20.0, 30.0, 30.0, 25.0, 30.0],
            ],
            [3, 3],
            [0.9, 0.6],
        ]
        tracks = tracker.update_tracks(detections4, frame=frame4, embeds=embeds)

        correct_ltwh_ans = [
            np.array([-1.65656289, 3.48914218, 19.63792898, 19.81394538]),
            np.array([20.10337142, 20.0, 10.90833262, 11.0]),
        ]
        correct_orig_ltwh_ans = [[0.0, 5.0, 16.0, 21.0], [20.0, 20.0, 11.0, 11.0]]
        correct_poly_ans = detections4[0]

        for track, ltwh_ans, orig_ltwh_ans, poly_ans in zip(
            tracks, correct_ltwh_ans, correct_orig_ltwh_ans, correct_poly_ans
        ):
            print(track.track_id)

            ltwh = track.to_ltwh()
            print(ltwh)
            np.testing.assert_allclose(ltwh, ltwh_ans)

            orig_ltwh = track.to_ltwh(orig=True)
            print(orig_ltwh)
            np.testing.assert_allclose(orig_ltwh, orig_ltwh_ans)

            poly = track.get_det_supplementary()
            print(poly)
            np.testing.assert_allclose(poly, poly_ans)

        toc = time.perf_counter()
        print(f"Avrg Duration per update: {(toc-tic)/4}")

        return True

    def test_zero_size_box_filtering_preserves_alignment(self):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        import numpy as np

        detections = [
            ([0, 50, 0, 60], 0.9, "zero_w"),
            ([100, 100, 40, 80], 0.9, "person"),
            ([200, 100, 50, 0], 0.9, "zero_h"),
            ([300, 100, 80, 40], 0.9, "car"),
            ([400, 100, -10, 40], 0.9, "neg_w"),
        ]
        embeds = [
            np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
        ]
        others = [
            "data of zero_w",
            "data of person",
            "data of zero_h",
            "data of car",
            "data of neg_w",
        ]
        masks = [np.full((4, 4), i) for i in range(5)]

        tracker = DeepSort(embedder=None)
        tracks = tracker.update_tracks(
            detections, embeds=embeds, others=others, instance_masks=masks
        )

        self.assertEqual(len(tracks), 2)
        tracks_by_class = {t.get_det_class(): t for t in tracks}
        self.assertEqual(set(tracks_by_class.keys()), {"person", "car"})

        np.testing.assert_allclose(tracks_by_class["person"].get_feature(), embeds[1])
        self.assertEqual(tracks_by_class["person"].get_det_supplementary(), "data of person")
        self.assertEqual(tracks_by_class["person"].get_instance_mask()[0, 0], 1)

        np.testing.assert_allclose(tracks_by_class["car"].get_feature(), embeds[3])
        self.assertEqual(tracks_by_class["car"].get_det_supplementary(), "data of car")
        self.assertEqual(tracks_by_class["car"].get_instance_mask()[0, 0], 3)

    def test_zero_size_box_filtering_with_embedder_and_masks(self):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        import numpy as np

        class DummyEmbedder:
            def __init__(self):
                self.received_crops = []

            def predict(self, crops):
                self.received_crops = crops
                return [np.array([float(c.mean()), 1.0]) for c in crops]

        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        mask_zero_box = np.zeros((100, 100), dtype=bool)
        mask_valid_box = np.ones((100, 100), dtype=bool)

        detections = [
            ([0, 10, 0, 20], 0.9, "edge"),
            ([10, 10, 20, 20], 0.9, "person"),
        ]
        others = ["edge_meta", "person_meta"]

        tracker = DeepSort(embedder=None)
        dummy_embedder = DummyEmbedder()
        tracker.embedder = dummy_embedder

        tracks = tracker.update_tracks(
            detections,
            frame=frame,
            others=others,
            instance_masks=[mask_zero_box, mask_valid_box],
        )

        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(dummy_embedder.received_crops), 1)
        # If mask_valid_box (all True) was used, all crop pixels stay 200 (not background fill)
        np.testing.assert_array_equal(dummy_embedder.received_crops[0], np.full((20, 20, 3), 200, dtype=np.uint8))
        self.assertEqual(tracks[0].get_det_class(), "person")
        self.assertEqual(tracks[0].get_det_supplementary(), "person_meta")
        self.assertIs(tracks[0].get_instance_mask(), mask_valid_box)

    def test_zero_size_box_filtering_non_iterable_others_and_all_filtered(self):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        import numpy as np

        tracker = DeepSort(embedder=None)
        detections = [
            ([0, 50, 0, 60], 0.9, "edge"),
            ([100, 100, 40, 80], 0.9, "person"),
        ]
        embeds = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        tracks = tracker.update_tracks(detections, embeds=embeds, others=42)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].get_det_class(), "person")
        np.testing.assert_allclose(tracks[0].get_feature(), embeds[1])
        self.assertEqual(tracks[0].get_det_supplementary(), 42)

        # When every detection is filtered out, embedder.predict should not be called
        class FailEmbedder:
            def predict(self, crops):
                raise AssertionError("embedder.predict should not be called for empty detections")

        tracker_all_zero = DeepSort(embedder=None)
        tracker_all_zero.embedder = FailEmbedder()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        tracks_empty = tracker_all_zero.update_tracks(
            [([0, 0, 0, 50], 0.9, "edge"), ([10, 10, 20, 0], 0.8, "edge2")],
            frame=frame,
            others=["a", "b"],
            instance_masks=[np.zeros((100, 100), dtype=bool)] * 2,
        )
        self.assertEqual(tracks_empty, [])


if __name__ == "__main__":
    unittest.main()
