import argparse
from itertools import islice

import cv2
from tqdm import tqdm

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
    vid = "monmouth"
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true",
                        help="Process the first three seconds using separate output and cache files")
    args = parser.parse_args()
    video_path = f"input_videos/{vid}.mp4"
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0:
            raise OSError(f"Cannot read video metadata for {video_path}")
    finally:
        cap.release()

    limit = None
    suffix = "_full_output"
    if args.preview:
        limit = max(1, round(3 * fps))
        frame_count = min(frame_count, limit) if frame_count > 0 else limit
        suffix = "_preview"

    def source_frames():
        return islice(read_video(video_path), limit)

    # Keep tracks across frames for interpolation, then decode again for rendering.
    print(f"Loading model for {video_path} ({frame_count:,} frames)...", flush=True)
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(
        source_frames(), read_from_stub=True,
        stub_path=f'stubs/{vid}_track_stubs_high_cfd{suffix}.pkl',
        frame_count=frame_count,
    )
    if frame_count > 0 and any(len(items) != frame_count for items in tracks.values()):
        raise ValueError("Track count differs from video length. Check the input and regenerate the cache.")
    tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])
    frames = annotated_frames(source_frames(), tracker, tracks)
    output_path = f"output_videos/{vid}{suffix}.mp4"
    with tqdm(frames, total=len(tracks['player']), desc="Rendering MP4", unit="frame") as progress:
        save_video(progress, output_path, fps=fps)
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
