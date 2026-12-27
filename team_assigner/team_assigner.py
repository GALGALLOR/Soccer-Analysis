"""Conservative jersey-color assignment with stable team IDs.

Public colors are OpenCV BGR; distances use CIE Lab. Ambiguous observations
return None. Automatic initialization requires evidence from multiple tracks.
"""
from collections import deque

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self, team_reassign_every=120, *, sample_every=12,
                 observation_window=600, min_players=6, min_team_players=2,
                 min_team_fraction=0.2, min_separation=25.0,
                 max_color_distance=40.0, assignment_margin=10.0,
                 team_colors=None):
        if min(team_reassign_every, sample_every, observation_window) < 1:
            raise ValueError("Frame intervals must be positive")
        if min_team_players < 2 or min_players < 2 * min_team_players:
            raise ValueError("Require at least two distinct players per team")
        if not 0 < min_team_fraction <= 0.5:
            raise ValueError("min_team_fraction must be in (0, 0.5]")
        self.team_reassign_every = team_reassign_every
        self.sample_every = sample_every
        self.observation_window = observation_window
        self.min_players = min_players
        self.min_team_players = min_team_players
        self.min_team_fraction = min_team_fraction
        self.min_separation = min_separation
        self.max_color_distance = max_color_distance
        self.assignment_margin = assignment_margin
        self.team_colors = {}
        self.player_team_dict = {}
        self.last_assigned_frame = {}
        self._observations = {}
        self._centers = None
        self._last_sample_frame = None
        self._last_fit_frame = None
        self._fixed_colors = team_colors is not None
        if team_colors is not None:
            colors = np.asarray(team_colors, dtype=np.float32)
            if (colors.shape != (2, 3) or not np.isfinite(colors).all()
                    or np.any(colors < 0) or np.any(colors > 255)):
                raise ValueError("team_colors must contain two finite BGR colors in [0, 255]")
            self._set_centers(self._to_lab(colors))

    @staticmethod
    def _to_lab(colors):
        colors = np.asarray(colors, dtype=np.float32)
        return cv2.cvtColor(colors.reshape(1, -1, 3) / 255.0,
                            cv2.COLOR_BGR2LAB).reshape(-1, 3)

    def _set_centers(self, centers):
        self._centers = np.asarray(centers, dtype=np.float32)
        bgr = cv2.cvtColor(self._centers.reshape(1, 2, 3),
                           cv2.COLOR_LAB2BGR).reshape(2, 3) * 255.0
        self.team_colors = {
            i + 1: tuple(float(v) for v in np.clip(color, 0, 255))
            for i, color in enumerate(bgr)
        }

    def get_player_color(self, frame, bbox):
        """Use the central torso at every scale, with no corner voting.

        Side strips outside the box provide background evidence only when both
        agree. Indistinguishable foreground and background yield no observation.
        """
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return None
        try:
            box = np.asarray(bbox, dtype=float)
        except (TypeError, ValueError):
            return None
        if box.shape != (4,) or not np.isfinite(box).all():
            return None
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        if width < 6 or height < 16:
            return None
        image_h, image_w = frame.shape[:2]
        # Derive torso from original box before clamping, so partial players
        # do not move the head into the torso band.
        left = int(np.clip(np.floor(x1 + 0.2 * width), 0, image_w))
        right = int(np.clip(np.ceil(x2 - 0.2 * width), 0, image_w))
        top = int(np.clip(np.floor(y1 + 0.2 * height), 0, image_h))
        bottom = int(np.clip(np.ceil(y1 + 0.5 * height), 0, image_h))
        if right - left < 3 or bottom - top < 4:
            return None
        pixels = frame[top:bottom, left:right].reshape(-1, 3)
        lab = self._to_lab(pixels)
        # No hard-coded green mask: distinguishable green shirts remain usable.
        strip = max(2, int(width * 0.15))
        contexts = []
        for start, end in ((x1 - strip, x1), (x2, x2 + strip)):
            start = int(np.clip(np.floor(start), 0, image_w))
            end = int(np.clip(np.ceil(end), 0, image_w))
            if end > start:
                side = self._to_lab(frame[top:bottom, start:end].reshape(-1, 3))
                center = np.median(side, axis=0)
                if np.percentile(np.linalg.norm(side - center, axis=1), 80) < 10:
                    contexts.append(center)
        if len(contexts) == 2 and np.linalg.norm(contexts[0] - contexts[1]) < 10:
            background = np.mean(contexts, axis=0)
            foreground = np.linalg.norm(lab - background, axis=1) >= 12
            if foreground.sum() < max(12, int(np.ceil(0.3 * len(pixels)))):
                return None
            pixels, lab = pixels[foreground], lab[foreground]
        # Median tolerates small logos; reject a strongly mixed torso.
        color = np.median(pixels, axis=0)
        distance = np.linalg.norm(lab - self._to_lab([color])[0], axis=1)
        if np.mean(distance < 25) < 0.6:
            return None
        return color

    def assign_team_color(self, frame, player_detection, frame_num):
        """Collect evidence each frame; sample and refit on separate clocks.

        One median per distinct track prevents frequently visible players from
        dominating. Rejected fits preserve the previous model and identities.
        Returns True only when a new fit is accepted.
        """
        if self._fixed_colors:
            return False
        cutoff = frame_num - self.observation_window
        for player_id in list(self._observations):
            history = self._observations[player_id]
            while history and history[0][0] < cutoff:
                history.popleft()
            if not history:
                del self._observations[player_id]
        if (self._last_sample_frame is not None
                and frame_num - self._last_sample_frame < self.sample_every):
            return False
        self._last_sample_frame = frame_num
        for player_id, detection in player_detection.items():
            color = self.get_player_color(frame, detection['bbox'])
            if color is not None:
                history = self._observations.setdefault(player_id, deque(maxlen=5))
                history.append((frame_num, self._to_lab([color])[0]))
        if (self._last_fit_frame is not None
                and frame_num - self._last_fit_frame < self.team_reassign_every):
            return False
        colors = np.array([
            np.median([color for _, color in history], axis=0)
            for history in self._observations.values() if len(history) >= 2
        ])
        if len(colors) < self.min_players:
            return False
        self._last_fit_frame = frame_num
        if np.max(np.linalg.norm(colors - colors[0], axis=1)) < self.min_separation:
            return False
        model = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=0)
        labels = model.fit_predict(colors)
        centers = model.cluster_centers_
        counts = np.bincount(labels, minlength=2)
        if (counts.min() < self.min_team_players
                or counts.min() / counts.sum() < self.min_team_fraction):
            return False
        spread = max(np.sqrt(np.mean(np.sum(
            (colors[labels == k] - centers[k]) ** 2, axis=1))) for k in (0, 1))
        separation = np.linalg.norm(centers[0] - centers[1])
        if separation < max(self.min_separation, 2 * spread):
            return False
        if self._centers is not None:
            direct = np.sum((centers - self._centers) ** 2)
            swapped = np.sum((centers[::-1] - self._centers) ** 2)
            if swapped < direct:
                centers = centers[::-1]
            if np.any(np.linalg.norm(centers - self._centers, axis=1)
                      > self.max_color_distance):
                return False
        self._set_centers(centers)
        return True

    def get_player_team(self, frame, bbox, player_id, frame_num):
        """Refresh a player's assignment after its own frame-based expiry."""
        if player_id in self.player_team_dict:
            age = frame_num - self.last_assigned_frame[player_id]
            if 0 <= age < self.team_reassign_every:
                return self.player_team_dict[player_id]
        self.player_team_dict.pop(player_id, None)
        self.last_assigned_frame.pop(player_id, None)
        if self._centers is None:
            return None
        color = self.get_player_color(frame, bbox)
        if color is None:
            return None
        distances = np.linalg.norm(self._centers - self._to_lab([color])[0], axis=1)
        best = int(np.argmin(distances))
        if (distances[best] > self.max_color_distance
                or abs(distances[0] - distances[1]) < self.assignment_margin):
            return None
        team_id = best + 1
        self.player_team_dict[player_id] = team_id
        self.last_assigned_frame[player_id] = frame_num
        return team_id
