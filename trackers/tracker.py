from itertools import islice
from tqdm import tqdm
import cv2
from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import sys
sys.path.append('../')
from utils import get_center_of_bbox, get_bbox_width
import pandas as pd


class Tracker:
    def __init__(self,model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
    def interpolate_ball_positions(self,ball_positions):
        ball_position = [x.get(1,{}).get('bbox',[]) for x in ball_positions]
        if not any(ball_position):
            return ball_positions
        df = pd.DataFrame(ball_position, columns=['x1', 'y1', 'x2', 'y2'])

        # Interpolate missing values using linear interpolation
        df_interpolated = df.interpolate(method='linear', limit_direction='both')
        df_interpolated = df_interpolated.bfill()

        ball_positions_interpolated = [{1:{'bbox':x}} for x in df_interpolated.to_numpy().tolist()]
        return ball_positions_interpolated

    def detect_frame(self, frames, batch_size=8):
        frames = iter(frames)
        while batch := list(islice(frames, batch_size)):
            yield from self.model.predict(batch, conf=0.5, verbose=False)

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None, frame_count=None):

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            print(f"Loading cached tracks from {stub_path}", flush=True)
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frame(frames)
        tracks = {
            'player': [],
            'referee': [],
            'ball': []
        }
        progress = tqdm(detections, total=frame_count or None, desc="Detecting and tracking",
                        unit="frame", miniters=1, mininterval=1)
        for frame_num, detection in enumerate(progress):
            cls_name = detection.names
            cls_names_inv = {v:k for k,v in cls_name.items()}

            #convert detection to supervision format
            detections_supervision = sv.Detections.from_ultralytics(detection)

            #Convert GoalKeeper to Player object
            #print(cls_name)
            for obj_id,cls_id in enumerate(detections_supervision.class_id):
                if cls_name[cls_id] == 'goalkeeper':
                    detections_supervision.class_id[obj_id] = cls_names_inv['player']

            #Track the objects in the frame
            detection_with_tracks = self.tracker.update_with_detections(detections_supervision)

            tracks["player"].append({})
            tracks["referee"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                track_id = frame_detection[4]
                cls_id = frame_detection[3]
                bbox = frame_detection[0].tolist()  # Convert to list for easier handling

                if cls_id == cls_names_inv['player']:
                    tracks["player"][frame_num][track_id] = {"bbox": bbox}
                if cls_id == cls_names_inv['referee']:
                    tracks["referee"][frame_num][track_id] = {"bbox": bbox}
            for frame_detection in detection_with_tracks:
                cls_id = frame_detection[3]
                bbox = frame_detection[0].tolist()  # Convert to list for easier handling

                if cls_id == cls_names_inv['ball']:
                    tracks["ball"][frame_num][1] = {"bbox": bbox}
        if stub_path:
            print(f"Saving tracks to {stub_path}", flush=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)
        return tracks
    
    def draw_ellipse(self,frame,bbox,color,track_id=None):
        y2 = int(bbox[3])
        x_center, y_center = get_center_of_bbox(bbox)
        bbox_width = get_bbox_width(bbox)

        cv2.ellipse(
            frame, 
            center = (x_center, y2), 
            axes = (int(bbox_width), int(bbox_width*.35)), 
            angle = 0, 
            startAngle = -45, 
            endAngle =235, 
            color = color, 
            thickness = 2,
            lineType = cv2.LINE_4)
        #Draw rectangle on the ellipse
        rect_width = 40
        rect_height = 20
        x1_rect = x_center - rect_width // 2
        y1_rect = (y2 - rect_height // 2)+15
        x2_rect = x1_rect + rect_width
        y2_rect = (y2 + rect_height // 2)+15


        if track_id is not None:
            x1_text = x1_rect + 12
            if track_id >99:
                x1_text -=10
            cv2.rectangle(frame, (x1_rect, y1_rect), (x2_rect, y2_rect), color, cv2.FILLED)
            cv2.putText(frame, str(track_id), (x1_text, y1_rect + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame
    def draw_triangle(self,frame,bbox,color):
        y = int(bbox[1])
        x,_ = get_center_of_bbox(bbox)

        triangle_points = np.array([[x, y], [x - 10, y - 20], [x + 10, y - 20]])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 1)
        return frame
    def draw_rectangle(self, frame, counts, color=(255, 255, 255)):
        bbox = (1350,850,1900,970)
        x1, y1, x2, y2 = map(int, bbox)
        overlay = frame.copy()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        alpha = 0.4  # Transparency factor
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        total = counts[1] + counts[2]
        for team in (1, 2):
            share = f'{counts[team] / total:.2%}' if total else '--'
            cv2.putText(frame, f'Team {team} Possession: {share}',
                        (x1 + 10, y1 + 50 * team), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 0), 3)
        return frame

    def draw_annotations(self, frame, player_dict, ball_dict, referee_dict, counts):
        #Draw players
        for track_id,player in player_dict.items():
            color = player.get('team_color', (255, 0, 0))  # Default to blue if team color is not assigned
            frame = self.draw_ellipse(frame,player['bbox'],color,track_id)

            if player.get('has_ball', False):
                frame = self.draw_triangle(frame,player['bbox'],(0, 0, 255))

        #Draw referees
        for track_id,referee in referee_dict.items():
            frame = self.draw_ellipse(frame,referee['bbox'],(0, 255, 255))

        #Draw balls
        for track_id,ball in ball_dict.items():
            frame = self.draw_triangle(frame,ball['bbox'],(0, 255, 0))

        return self.draw_rectangle(frame, counts)
