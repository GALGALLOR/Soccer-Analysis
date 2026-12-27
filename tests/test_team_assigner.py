import unittest
from unittest.mock import patch

import numpy as np

from team_assigner.team_assigner import TeamAssigner


RED = (30, 35, 210)
WHITE = (220, 220, 220)
GRASS = (40, 130, 40)


def scene(colors, height=140):
    frame = np.full((height + 40, len(colors) * 50 + 20, 3), GRASS, dtype=np.uint8)
    detections = {}
    for player_id, color in enumerate(colors):
        x, y = 20 + 50 * player_id, 10
        frame[y:y + height, x:x + 30] = color
        detections[player_id] = {'bbox': [x, y, x + 30, y + height]}
    return frame, detections


class TeamAssignerTests(unittest.TestCase):
    def test_invalid_and_outside_boxes_are_skipped(self):
        assigner = TeamAssigner()
        frame, _ = scene([RED])
        for box in ([0, 0, 0, 50], [30, 40, 20, 50], [0, 0, 4, 5],
                    [-100, -100, -20, -20], [999, 999, 1100, 1200],
                    [0, float('nan'), 30, 60], [0, 0, float('inf'), 80],
                    [1, 2, 3], None):
            with self.subTest(box=box):
                self.assertIsNone(assigner.get_player_color(frame, box))

    def test_partially_visible_box_is_clamped(self):
        frame = np.full((100, 100, 3), RED, dtype=np.uint8)
        color = TeamAssigner().get_player_color(frame, [-10, -10, 40, 100])
        np.testing.assert_array_equal(color, RED)

    def test_small_player_uses_torso_without_head(self):
        frame, detections = scene([RED], height=28)
        frame[10:15, 20:50] = WHITE
        np.testing.assert_array_equal(
            TeamAssigner().get_player_color(frame, detections[0]['bbox']), RED)

    def test_corner_ties_and_shirt_corners_do_not_change_color(self):
        frame, detections = scene([RED])
        # Old upper-body crop had a 2-2 grass/shirt corner vote.
        frame[30, 20] = GRASS
        frame[79, 49] = GRASS
        np.testing.assert_array_equal(
            TeamAssigner().get_player_color(frame, detections[0]['bbox']), RED)

    def test_green_kit_is_not_blindly_removed(self):
        green_kit = (15, 65, 15)
        frame, detections = scene([green_kit])
        np.testing.assert_array_equal(
            TeamAssigner().get_player_color(frame, detections[0]['bbox']), green_kit)

    def test_kit_indistinguishable_from_grass_is_unknown(self):
        frame, detections = scene([GRASS])
        self.assertIsNone(TeamAssigner().get_player_color(frame, detections[0]['bbox']))

    def test_mixed_torso_is_unknown(self):
        frame, detections = scene([RED])
        frame[:, 35:44] = WHITE
        self.assertIsNone(TeamAssigner().get_player_color(frame, detections[0]['bbox']))

    def test_assignment_expires_per_player_at_interval(self):
        assigner = TeamAssigner(team_colors=[RED, WHITE])
        red, detections = scene([RED])
        white, _ = scene([WHITE])
        box = detections[0]['bbox']
        self.assertEqual(assigner.get_player_team(red, box, 7, 10), 1)
        self.assertEqual(assigner.get_player_team(white, box, 7, 129), 1)
        self.assertEqual(assigner.get_player_team(white, box, 7, 130), 2)
        self.assertEqual(assigner.last_assigned_frame[7], 130)

    def test_invalid_expired_observation_does_not_renew_old_label(self):
        assigner = TeamAssigner(team_colors=[RED, WHITE])
        frame, detections = scene([RED])
        self.assertEqual(assigner.get_player_team(frame, detections[0]['bbox'], 0, 0), 1)
        self.assertIsNone(assigner.get_player_team(frame, [0, 0, 0, 0], 0, 120))
        self.assertNotIn(0, assigner.last_assigned_frame)
        self.assertNotIn(0, assigner.player_team_dict)

    def test_initialization_waits_for_multiple_frames_and_both_groups(self):
        assigner = TeamAssigner(sample_every=1)
        frame, detections = scene([RED] * 3 + [WHITE] * 3)
        self.assertFalse(assigner.assign_team_color(frame, detections, 0))
        self.assertIsNone(assigner.get_player_team(frame, detections[0]['bbox'], 0, 0))
        self.assertTrue(assigner.assign_team_color(frame, detections, 1))
        red_id = assigner.get_player_team(frame, detections[0]['bbox'], 0, 1)
        white_id = assigner.get_player_team(frame, detections[3]['bbox'], 3, 1)
        self.assertIn(red_id, (1, 2))
        self.assertEqual({red_id, white_id}, {1, 2})

    def test_single_team_and_single_outlier_cannot_initialize(self):
        for colors in ([RED] * 6, [RED] * 5 + [WHITE]):
            with self.subTest(colors=colors):
                assigner = TeamAssigner(sample_every=1)
                frame, detections = scene(colors)
                assigner.assign_team_color(frame, detections, 0)
                self.assertFalse(assigner.assign_team_color(frame, detections, 1))
                self.assertEqual(assigner.team_colors, {})

    def test_two_tracks_repeated_many_times_cannot_fake_six_players(self):
        assigner = TeamAssigner(sample_every=1)
        frame, detections = scene([RED, WHITE])
        for t in range(20):
            self.assertFalse(assigner.assign_team_color(frame, detections, t))
        self.assertEqual(assigner.team_colors, {})

    def test_evidence_can_arrive_on_different_frames(self):
        assigner = TeamAssigner(sample_every=1)
        frame, detections = scene([RED] * 3 + [WHITE] * 3)
        red = {i: detections[i] for i in range(3)}
        white = {i: detections[i] for i in range(3, 6)}
        assigner.assign_team_color(frame, red, 0)
        assigner.assign_team_color(frame, red, 1)
        assigner.assign_team_color(frame, white, 2)
        self.assertTrue(assigner.assign_team_color(frame, white, 3))

    def test_expired_evidence_is_removed(self):
        assigner = TeamAssigner(sample_every=1, observation_window=2)
        frame, detections = scene([RED] * 3 + [WHITE] * 3)
        assigner.assign_team_color(frame, detections, 0)
        self.assertFalse(assigner.assign_team_color(frame, detections, 10))
        self.assertEqual(assigner.team_colors, {})

    def test_refit_preserves_ids_even_when_cluster_order_reverses(self):
        assigner = TeamAssigner(team_reassign_every=2, sample_every=1)
        frame, detections = scene([RED] * 3 + [WHITE] * 3)
        assigner.assign_team_color(frame, detections, 0)
        self.assertTrue(assigner.assign_team_color(frame, detections, 1))
        before = dict(assigner.team_colors)
        red_id = assigner.get_player_team(frame, detections[0]['bbox'], 0, 1)
        old_centers = assigner._centers.copy()
        with patch('team_assigner.team_assigner.KMeans') as factory:
            model = factory.return_value
            model.cluster_centers_ = old_centers[::-1]
            # Labels correspond to the deliberately reversed centers.
            red_label = 2 - red_id
            model.fit_predict.return_value = np.array([red_label] * 3 + [1 - red_label] * 3)
            self.assertTrue(assigner.assign_team_color(frame, detections, 3))
        np.testing.assert_allclose(assigner._centers, old_centers)
        self.assertEqual(assigner.team_colors, before)
        self.assertEqual(assigner.get_player_team(frame, detections[0]['bbox'], 0, 3), red_id)

    def test_rejected_refit_keeps_existing_model(self):
        assigner = TeamAssigner(team_reassign_every=2, sample_every=1, observation_window=2)
        frame, detections = scene([RED] * 3 + [WHITE] * 3)
        assigner.assign_team_color(frame, detections, 0)
        assigner.assign_team_color(frame, detections, 1)
        before = dict(assigner.team_colors)
        single_team, _ = scene([RED] * 6)
        assigner.assign_team_color(single_team, detections, 10)
        self.assertFalse(assigner.assign_team_color(single_team, detections, 11))
        self.assertEqual(assigner.team_colors, before)


if __name__ == '__main__':
    unittest.main()
