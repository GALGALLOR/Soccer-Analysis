import sys

sys.path.append('../')

from utils import get_center_of_bbox, get_bbox_width, measure_distance

class PlayerBallAssigner:
    def __init__(self):
        self.max_distance = 50

    def assign_ball_to_players(self, ball_bbox, player_bboxes):
        ball_center = get_center_of_bbox(ball_bbox)

        min_distance = float('inf')

        assigned_player = -1

        for player_id, player_bbox in player_bboxes.items():
            player_center = player_bbox['bbox']
            distance_left = measure_distance((ball_center[0], ball_center[1]), (player_center[0], player_center[1]))
            distance_right = measure_distance((ball_center[0], ball_center[1]), (player_center[0], player_center[1]))
            distance = min(distance_left, distance_right)

            if distance <= self.max_distance:
                if distance < min_distance:
                    min_distance = distance
                    assigned_player = player_id

        return assigned_player