"""Point-in-bbox scoring (the eval + rejection-sampling metric)."""

def point_in_bbox(pred_xy, gt_xyxy):
    """True iff pred_xy [x, y] falls inside gt_xyxy [x1, y1, x2, y2]."""
    if pred_xy is None or gt_xyxy is None:
        return False
    x, y = float(pred_xy[0]), float(pred_xy[1])
    return (gt_xyxy[0] <= x <= gt_xyxy[2]) and (gt_xyxy[1] <= y <= gt_xyxy[3])
