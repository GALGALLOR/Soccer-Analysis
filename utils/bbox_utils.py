def get_center_of_bbox(bbox):
    """
    Calculate the center coordinates of a bounding box.

    Args:
        bbox (list or tuple): A list or tuple containing the bounding box coordinates in the format [x1, y1, x2, y2].

    Returns:
        tuple: A tuple containing the center coordinates (center_x, center_y).
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return int(center_x), int(center_y)

def get_bbox_width(bbox):
    """
    Calculate the width of a bounding box.

    Args:
        bbox (list or tuple): A list or tuple containing the bounding box coordinates in the format [x1, y1, x2, y2].

    Returns:
        int: The width of the bounding box.
    """
    x1, _, x2, _ = bbox
    return int(x2 - x1)
def measure_distance(point1, point2):
    """
    Calculate the Euclidean distance between two points.

    Args:
        point1 (tuple): A tuple containing the coordinates of the first point (x1, y1).
        point2 (tuple): A tuple containing the coordinates of the second point (x2, y2).

    Returns:
        float: The Euclidean distance between the two points.
    """
    x1, y1 = point1
    x2, y2 = point2
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5