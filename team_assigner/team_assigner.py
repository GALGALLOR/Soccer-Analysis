
from sklearn.cluster import KMeans
class TeamAssigner:
    def __init__(self,team_reassign_every=120):
        self.team_colors = {}
        self.player_team_dict = {}
        self.team_reassign_every = team_reassign_every  # Reassign teams every specified frames

    def get_clustering_model(self, image):
        #Reshape the image to a 2D array of pixels
        pixels = image.reshape(-1, 3)

        #Use KMeans clustering to find the dominant colors
        kmeans_model = KMeans(n_clusters=2,init='k-means++', n_init=1)
        kmeans_model.fit(pixels)

        return kmeans_model

    def get_player_color(self,frame,bbox):
        x1,y1,x2,y2=bbox
        cropped_image = frame[int(y1):int(y2), int(x1):int(x2)]
        if cropped_image.shape[0]//2 >15:
            top_half = cropped_image[15:cropped_image.shape[0]//2, :]
        else:
            top_half = cropped_image[0:cropped_image.shape[0]//2, :]

        #Get clustering_model
        kmeans_model = self.get_clustering_model(top_half)

        #get labels and cluster centers for each pixel
        labels = kmeans_model.labels_

        #reshape the labels to match the shape of the cropped image
        labels_reshaped = labels.reshape(top_half.shape[0], top_half.shape[1])

        #get players cluster
        corner_clusters = [labels_reshaped[0,0],labels_reshaped[0,-1],labels_reshaped[-1,0],labels_reshaped[-1,-1]]
        non_player_cluster = max(set(corner_clusters), key=corner_clusters.count)
        player_cluster = 1-non_player_cluster

        player_color = kmeans_model.cluster_centers_[player_cluster]

        return player_color
    def assign_team_color(self,frame,player_detection):
        player_colors = []
        for _,player_detections in player_detection.items():
            bbox = player_detections['bbox']
            player_color = self.get_player_color(frame,bbox)
            player_colors.append(player_color)

        kmeans_model = KMeans(n_clusters=2,init='k-means++', n_init=1)
        kmeans_model.fit(player_colors)

        self.kmeans_model = kmeans_model

        self.team_colors[1] = kmeans_model.cluster_centers_[0]
        self.team_colors[2] = kmeans_model.cluster_centers_[1]

    def get_player_team(self,frame,bbox,player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        player_color = self.get_player_color(frame,bbox)
        player_team_id = self.kmeans_model.predict(player_color.reshape(1,-1))[0]
        player_team_id += 1  # Adjusting to match team IDs (1 and 2)
        self.player_team_dict[player_id] = player_team_id
        
        return player_team_id

    