"""Planar object tracking on video using keypoints and homography.

The tracker follows the classic "detect - match - homography" scheme,
re-detecting the object independently on every frame (no temporal model):

1. The first video frame is a close-up of the object. Keypoints and
   descriptors are extracted from it once and stored as the reference model.
   The object boundaries are assumed to coincide with the frame borders,
   so the reference quadrilateral is the whole first frame.
2. On each subsequent frame keypoints/descriptors are detected again and
   matched against the reference (Brute-Force matcher, kNN with k = 2,
   Lowe ratio test).
3. A homography reference -> frame is estimated from the matched pairs with
   RANSAC. If enough inliers support it and the mapped quadrilateral is
   geometrically sane, the object is considered tracked and its projected
   corner positions are returned.

Core module only: no I/O besides reading frames in ``track_video`` and no
rendering. Used by ``main.py`` (single video CLI) and ``evaluate.py``
(batch comparison).
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

# cv2 5.x detector objects have no usable ``normType`` attribute, so the
# descriptor norm is selected from the detector kind explicitly.
_NORMS = {"sift": cv2.NORM_L2, "orb": cv2.NORM_HAMMING}

# A homography fit on very few inliers is almost always degenerate (it can
# reproject its own 4 points with zero error yet collapse the quadrilateral),
# so at least this many inliers are required to accept a detection.
DEFAULT_MIN_INLIERS = 8

# Sanity bounds for the mapped quadrilateral, as fractions of the reference
# area / frame size. Tuned so that every degenerate fit observed on the test
# videos is rejected while genuine detections pass.
MIN_AREA_RATIO = 0.005
MAX_AREA_RATIO = 8.0


@dataclass
class TrackResult:
    """Outcome of locating the reference object on a single frame."""

    tracked: bool
    # Object corners in frame coordinates (float32, shape (4, 2)), ordered
    # top-left, top-right, bottom-right, bottom-left. None when not tracked.
    corners: np.ndarray | None
    good_matches: int
    inliers: int
    # Wall time of ``process()`` in milliseconds (rendering excluded).
    ms: float = 0.0


def _create_detector(kind, nfeatures):
    """Create a keypoint detector of the given kind ("sift" or "orb")."""
    if kind == "sift":
        return cv2.SIFT_create(nfeatures=nfeatures)
    if kind == "orb":
        return cv2.ORB_create(nfeatures=nfeatures)
    raise ValueError(f"Unknown detector kind: {kind!r} (expected 'sift' or 'orb')")


class ObjectTracker:
    """Tracks the object shown on a video's first frame across the video.

    :param detector: "sift" or "orb"
    :param nfeatures: max keypoints per frame
    :param ratio: Lowe ratio-test threshold (good if best < ratio * second)
    :param min_inliers: minimum RANSAC inliers to accept a homography
    :param reproj_thresh: RANSAC reprojection threshold, pixels
    :param usac: use USAC/MAGSAC instead of classic RANSAC (slower, sturdier)
    :param upscale: retry failed frames at Nx zoom, e.g. 2.0 (1.0 = off)
    """

    def __init__(self, detector="sift", nfeatures=4000, ratio=0.8,
                 min_inliers=DEFAULT_MIN_INLIERS, reproj_thresh=4.0,
                 usac=False, upscale=1.0):
        if detector not in _NORMS:
            raise ValueError(f"Unknown detector kind: {detector!r}")
        self.kind = detector
        self.detector = _create_detector(detector, nfeatures)
        self.matcher = cv2.BFMatcher(_NORMS[detector])
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.reproj_thresh = reproj_thresh
        # Enhanced mode switches: USAC/MAGSAC is a more thorough (and slower)
        # robust estimator than classic RANSAC; upscaling retries hard frames
        # at a higher resolution to find small/distant objects.
        self.h_method = cv2.USAC_MAGSAC if usac else cv2.RANSAC
        self.upscale = upscale
        self.ref_kp = []
        self.ref_des = None
        self.ref_corners = None  # (4, 1, 2) float32, same order as TrackResult.corners
        self.ref_area = 0.0

    def set_reference(self, frame_bgr):
        """Build the reference model from the object's close-up frame.

        The whole frame is treated as the object, per the assignment: the
        first video frame is a close-up of the object.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_kp, self.ref_des = self.detector.detectAndCompute(gray, None)
        if self.ref_des is None or len(self.ref_kp) < 4:
            raise ValueError(
                "Reference frame has too few keypoints; use a textured object"
            )
        h, w = gray.shape[:2]
        self.ref_corners = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
        ).reshape(4, 1, 2)
        self.ref_area = float(w * h)
        # Note: the first SIFT call pays a one-off lazy-init cost (~0.6 s);
        # it lands here, in reference detection, not in per-frame timing.
        return len(self.ref_kp)

    def process(self, frame_bgr):
        """Locate the reference object on one frame."""
        start = time.perf_counter()
        result = TrackResult(tracked=False, corners=None, good_matches=0, inliers=0)
        if self.ref_des is None:
            raise RuntimeError("Call set_reference() before process()")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.detector.detectAndCompute(gray, None)
        located = False
        if des is not None and len(kp) >= 2:
            located = self._locate(kp, des, frame_bgr.shape, result)

            # Second chance for small/distant objects: re-detect on an
            # upscaled frame and bring the coordinates back to frame scale.
            if not located and self.upscale > 1.0:
                big = cv2.resize(gray, None, fx=self.upscale, fy=self.upscale,
                                 interpolation=cv2.INTER_CUBIC)
                kp_big, des_big = self.detector.detectAndCompute(big, None)
                if des_big is not None and len(kp_big) >= 2:
                    located = self._locate(kp_big, des_big, frame_bgr.shape,
                                           result, inv_scale=1.0 / self.upscale)

        result.ms = (time.perf_counter() - start) * 1000.0
        return result

    def _locate(self, kp, des, frame_shape, result, inv_scale=1.0):
        """Match descriptors against the reference and fit the homography.

        Keypoint coordinates are multiplied by ``inv_scale`` first, so an
        upscaled detection pass lands in the normal frame coordinate system.
        Returns True and fills ``result`` on a successful, sane fit.
        """
        # kNN over descriptors: query = current frame, train = reference.
        pairs = self.matcher.knnMatch(des, self.ref_des, k=2)
        good = [
            m for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < self.ratio * n.distance
        ]
        # A weak match is exactly what triggers the upscaled retry, so keep
        # whichever of the two passes found more correspondences.
        if len(good) <= result.good_matches:
            return False
        result.good_matches = len(good)

        if len(good) < 4:
            return False
        frame_pts = np.float32(
            [kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) * inv_scale
        ref_pts = np.float32(
            [self.ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        # Direction reference -> frame so the reference corners can be
        # projected into the current frame.
        h_mat, mask = cv2.findHomography(
            ref_pts, frame_pts, self.h_method, self.reproj_thresh
        )
        if h_mat is None:
            return False
        result.inliers = int(mask.sum())
        quad = cv2.perspectiveTransform(self.ref_corners, h_mat).reshape(4, 2)
        if result.inliers >= self.min_inliers and self._quad_is_sane(
            quad, frame_shape
        ):
            result.tracked = True
            result.corners = quad
            return True
        return False

    def _quad_is_sane(self, quad, frame_shape):
        """Reject degenerate homographies by three geometry checks.

        A homography fit on 4 near-collinear points can reproject its own
        points perfectly yet produce a collapsed or far-off quadrilateral.
        """
        h, w = frame_shape[:2]
        # 1) Convexity: cross products of consecutive edges share the sign.
        edges = np.roll(quad, -1, axis=0) - quad
        nxt = np.roll(edges, -1, axis=0)
        cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
        if not (np.all(cross > 0) or np.all(cross < 0)):
            return False
        # 2) Area bounds (shoelace formula).
        x, y = quad[:, 0], quad[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if not (MIN_AREA_RATIO * self.ref_area <= area <= MAX_AREA_RATIO * self.ref_area):
            return False
        # 3) Corners within roughly one frame size of the frame center.
        if np.any(np.abs(x - w / 2) > w) or np.any(np.abs(y - h / 2) > h):
            return False
        return True


def track_video(video_path, tracker=None, **tracker_kwargs):
    """Yield ``(frame_index, frame_bgr, TrackResult)`` for a whole video.

    Frame 0 is consumed here: per the assignment it is the close-up of the
    object, so it becomes the reference model. It is yielded with a synthetic
    TrackResult whose quadrilateral covers the whole frame. Frames 1..N are
    yielded with real tracking results, until ``read()`` fails (the frame
    count reported by video metadata is not trusted).

    :param video_path: path to the input video
    :param tracker: optional pre-configured ObjectTracker
    :param tracker_kwargs: passed to ObjectTracker when ``tracker`` is None
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    if tracker is None:
        tracker = ObjectTracker(**tracker_kwargs)
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"No frames could be read from {video_path}")
        ref_keypoints = tracker.set_reference(frame)
        yield (
            0,
            frame,
            TrackResult(
                tracked=True,
                corners=tracker.ref_corners.reshape(4, 2).copy(),
                good_matches=ref_keypoints,
                inliers=ref_keypoints,
            ),
        )
        index = 1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield index, frame, tracker.process(frame)
            index += 1
    finally:
        cap.release()
