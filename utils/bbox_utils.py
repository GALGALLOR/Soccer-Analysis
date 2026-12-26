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