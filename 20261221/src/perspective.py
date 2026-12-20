"""Perspective correction for cropped 2:1 Japanese plates (BGR)."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preview_stages(image):
    """Only prepare comparison images for the selected plate."""
    gray = grayscale(image)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return gray, enhanced


def find_corners(image):
    """Return TL, TR, BR, BL in crop coordinates, or None."""
    h, w = image.shape[:2]
    if min(h, w) < 24:
        return None
    gray = cv2.GaussianBlur(grayscale(image), (5, 5), 0)
    edges = cv2.Canny(gray, 45, 135)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, best_area = None, 0.42 * w * h
    for layer in (edges, mask, cv2.bitwise_not(mask)):
        contours, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < best_area:
                continue
            quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            if not 0.88 < cv2.contourArea(quad) / area < 1.12:
                continue
            points = quad.reshape(4, 2).astype(np.float32)
            if np.any(points <= 0) or np.any(points >= [w-1, h-1]):
                continue
            left, right = np.split(points[np.argsort(points[:, 0])], 2)
            tl, bl = left[np.argsort(left[:, 1])]
            tr, br = right[np.argsort(right[:, 1])]
            q = np.array([tl, tr, br, bl])
            sides = np.roll(q, -1, axis=0) - q
            lengths = np.linalg.norm(sides, axis=1)
            if lengths.min() < 12 or not 1.1 < lengths[::2].sum()/lengths[1::2].sum() < 3.3:
                continue
            unit = sides / lengths[:, None]
            if np.max(np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))) > 0.8:
                continue
            best, best_area = q, area
    return best


def rectify(image, corners):
    target = np.float32([[0, 0], [659, 0], [659, 329], [0, 329]])
    matrix = cv2.getPerspectiveTransform(np.float32(corners), target)
    return cv2.warpPerspective(image, matrix, (660, 330), flags=cv2.INTER_CUBIC)


def intersections(crop, box):
    x0,y0,x1,y1=box
    w,h=x1-x0,y1-y0
    if min(w,h)<12: return None
    gray = grayscale(crop)
    segments=cv2.createLineSegmentDetector().detect(gray)[0]
    best={}
    if segments is None: return
    for x,y,u,v in segments.reshape(-1,4):
        dx,dy=u-x,v-y
        mx,my=(x+u)/2,(y+v)/2
        # Directed edges for a light plate against a darker surround.
        if abs(dy)<.42*abs(dx) and x0<=mx<=x1:
            side='top' if dx<0 else 'bottom'
            gap=abs(my-(y0 if dx<0 else y1))/h
            length=abs(dx)/w
        elif abs(dx)<.42*abs(dy) and y0<=my<=y1:
            side='left' if dy>0 else 'right'
            gap=abs(mx-(x0 if dy>0 else x1))/w
            length=abs(dy)/h
        else: continue
        if gap>.25 or length<.2: continue
        score=length-1.3*gap
        if side not in best or score>best[side][0]:
            best[side]=(score,np.cross([x,y,1.],[u,v,1.]))
    if len(best)<4: return
    corners=[]
    for a,b in [('top','left'),('top','right'),('bottom','right'),('bottom','left')]:
        q=np.cross(best[a][1],best[b][1])
        if abs(q[2])<1e-6: return
        corners.append(q[:2]/q[2])
    pts=np.float32(corners)
    if cv2.isContourConvex(pts) and .45*w*h<cv2.contourArea(pts)<1.6*w*h:
        return pts

def correct_plate(image, bbox, *, details=False):
    # 检测框向外扩展，避免四角被裁掉。找不到可信外框时由调用方使用原图。
    x, y, r, b = bbox
    dx, dy = max(4, (r-x)//10), max(4, (b-y)//10)
    crop = image[max(0, y-dy):b+dy, max(0, x-dx):r+dx]
    corners = find_corners(crop)
    method = "contour"
    if corners is None:
        # 在原图上重新取景，延长四段边缘并求交点。
        left, top = max(0, x-30), max(0, y-30)
        crop = image[top:b+30, left:r+30]
        corners = intersections(crop, (x-left, y-top, r-left, b-top))
        method = "lines"
    result = None if corners is None else rectify(crop, corners)
    if details:
        return result, method if result is not None else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rectify a cropped plate")
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="Output PNG path")
    args = parser.parse_args()
    img = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        parser.error("Cannot read image")
    points = find_corners(img)
    if points is None:
        parser.error("No reliable quadrilateral")
    print(points)
    cv2.imencode(".png", rectify(img, points))[1].tofile(args.output)
