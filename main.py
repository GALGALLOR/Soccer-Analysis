import cv2

from team_assigner.team_assigner import TeamAssigner
from trackers import Tracker
from utils import read_video, save_video

def main():
    #video_frames = read_video("input_videos/vid1.mp4")
    video_frames = read_video("input_videos/KnoxMens soccer clip2.mp4")
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path='stubs/track_stubs.pkl')

    #Assign player teams
    team_assigner = TeamAssigner(team_reassign_every=500)
    

    for frame_num,player_detections in enumerate(tracks['player']):
        if frame_num % team_assigner.team_reassign_every == 0 and player_detections:
            team_assigner.assign_team_color(
                video_frames[frame_num],
                player_detections,
            )
            team_assigner.player_team_dict.clear()

        for player_id,player_detection in player_detections.items():
            bbox = player_detection['bbox']
            player_team_id = team_assigner.get_player_team(video_frames[frame_num],bbox,player_id)
            tracks['player'][frame_num][player_id]['team_id'] = player_team_id
            tracks['player'][frame_num][player_id]['team_color'] = team_assigner.team_colors[player_team_id]

    #draw annotations on video frames
    output_video_frames = tracker.draw_annotations(video_frames, tracks)
    save_video(output_video_frames, "output_videos/KnoxMens soccer clip2.mp4")

if __name__ == "__main__":
    main()

  
 