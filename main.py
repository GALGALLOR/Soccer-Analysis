import cv2

from player_ball_assigner import PlayerBallAssigner
from team_assigner.team_assigner import TeamAssigner
from trackers import Tracker
from utils import read_video, save_video


def annotated_frames(frames, tracker, tracks):
    team_assigner = TeamAssigner(team_reassign_every=72)
    ball_assigner = PlayerBallAssigner()
    current_team = None
    counts = {1: 0, 2: 0}

    aligned = zip(frames, tracks['player'], tracks['ball'], tracks['referee'], strict=True)
    for frame_num, (frame, players, ball, referees) in enumerate(aligned):
        team_assigner.assign_team_color(frame, players, frame_num)
        for player_id, player in players.items():
            team = team_assigner.get_player_team(frame, player['bbox'], player_id, frame_num)
            player['team_id'] = team
            player['team_color'] = team_assigner.team_colors.get(team, (160, 160, 160))

        if ball:
            assigned = ball_assigner.assign_ball_to_players(ball[1]['bbox'], players)
            if assigned != -1:
                players[assigned]['has_ball'] = True
                current_team = players[assigned]['team_id']
        if current_team in counts:
            counts[current_team] += 1

        yield tracker.draw_annotations(frame, players, ball, referees, counts)


def main():
    video_path = "input_videos/KnoxvUWEC.mp4"
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0:
            raise OSError(f"Cannot read video metadata for {video_path}")
    finally:
        cap.release()

    # Keep tracks across frames for interpolation, then decode again for rendering.
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(
        read_video(video_path), read_from_stub=True,
        stub_path='stubs/KnoxvUWEC_track_stubs_high_cfd.pkl',
    )
    if frame_count > 0 and any(len(items) != frame_count for items in tracks.values()):
        raise ValueError("Track count differs from video length. Check the input and regenerate the cache.")
    tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])
    frames = annotated_frames(read_video(video_path), tracker, tracks)
    save_video(frames, "output_videos/KnoxvUWEC.mp4", fps=fps)


if __name__ == "__main__":
    main()
