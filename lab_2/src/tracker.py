"""Трекинг планарного объекта на видео по ключевым точкам и гомографии.

Трекер построен по классической схеме «детект — сопоставить — гомография»:
объект заново обнаруживается на каждом кадре и сверяется с эталоном,
извлечённым из первого кадра:

1. Первый кадр видео — крупный план объекта. SIFT извлекает из него
   ключевые точки и дескрипторы — это референсная модель. Границы объекта
   считаются равными границам кадра (контракт задания), поэтому
   референсный четырёхугольник — весь первый кадр.
2. На каждом следующем кадре точки ищутся заново и сопоставляются с
   референсом (Brute-Force, kNN при k = 2, критерий Лоу), по парам строится
   гомография референс → кадр, её инлайеры и геометрические проверки
   решают, найден объект или кадр объявляется LOST.
3. Опционально: слабые кадры повторяются на увеличении ×2, а если
   ре-детекция не сработала вовсе — точки прошлого кадра переносятся
   оптическим потоком Лукаса–Канаде.

Только ядро: помимо чтения кадров в ``track_video`` — никакого I/O и
никакого рендера. Используется ``main.py`` (CLI одного видео) и
``evaluate.py`` (батч-сравнение конфигураций).
"""

import time
from dataclasses import dataclass

import cv2
import numpy as np

# Гомография, подогнанная на малом числе инлайеров, почти всегда вырождена
# (она может репроецировать свои же 4 точки с нулевой ошибкой, но дать
# схлопнутый четырёхугольник), поэтому для принятия детекции требуется
# хотя бы столько инлайеров.
DEFAULT_MIN_INLIERS = 8

# Минимум совпадений, при котором имеет смысл подгонять гомографию.
MIN_GOOD_MATCHES = 4

# Границы правдоподобия четырёхугольника — доли площади референса / размера
# кадра. Подобраны так, чтобы все вырожденные подгонки, встреченные на
# тестовых видео, отбрасывались, а настоящие детекции проходили.
MIN_AREA_RATIO = 0.005
MAX_AREA_RATIO = 8.0

# Параметры потока Лукаса–Канаде и фильтра forward-backward.
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
LK_FB_MAX_ERR = 2.0  # px: насколько обратный поток может не дойти до старта


@dataclass
class TrackResult:
    """Результат локации референсного объекта на одном кадре."""

    tracked: bool
    # Углы объекта в координатах кадра (float32, форма (4, 2)), порядок:
    # левый-верхний, правый-верхний, правый-нижний, левый-нижний.
    # None, если объект не найден.
    corners: np.ndarray | None
    good_matches: int
    inliers: int
    # Время работы ``process()`` в миллисекундах (без рендера).
    ms: float = 0.0
    # True, если детекция перенесена с предыдущего кадра оптическим потоком
    # Лукаса–Канаде, а не получена свежей ре-детекцией.
    via_lk: bool = False


class ObjectTracker:
    """Отслеживает объект с первого кадра видео по всему ролику.

    :param nfeatures: максимум ключевых точек на кадр
    :param ratio: порог критерия Лоу (совпадение верно, если
        best < ratio * second)
    :param min_inliers: минимум инлайеров RANSAC для принятия гомографии
    :param reproj_thresh: порог репроекции RANSAC, пиксели
    :param usac: использовать USAC/MAGSAC вместо классического RANSAC
        (медленнее, устойчивее)
    :param upscale: повторять неудачные кадры на увеличении Nx, напр. 2.0
        (1.0 = выключено)
    :param lk_fallback: переносить детекцию через неудачные кадры
        оптическим потоком Лукаса–Канаде вместо объявления LOST
    """

    def __init__(self, nfeatures=4000, ratio=0.8,
                 min_inliers=DEFAULT_MIN_INLIERS, reproj_thresh=4.0,
                 usac=False, upscale=1.0, lk_fallback=False):
        self.detector = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.reproj_thresh = reproj_thresh
        # Переключатели enhanced-режима: USAC/MAGSAC — более основательный
        # (и более дорогой) робастный оценщик, чем классический RANSAC;
        # апскейл повторяет трудные кадры в большем разрешении, чтобы найти
        # мелкий/далёкий объект.
        self.h_method = cv2.USAC_MAGSAC if usac else cv2.RANSAC
        self.upscale = upscale
        self.lk_fallback = lk_fallback
        # Состояние LK-переноса: (серый прошлый кадр, инлайерные
        # корреспонденции) — пары «индекс точки референса ↔ точка кадра».
        # None после каждого LOST.
        self._lk_state = None
        self.ref_kp = []
        self.ref_des = None
        self.ref_corners = None  # (4, 1, 2) float32, тот же порядок, что в TrackResult.corners
        self.ref_area = 0.0

    def set_reference(self, frame_bgr):
        """Строит референсную модель по крупному плану объекта.

        Весь кадр считается объектом — так требует задание: первый кадр
        видео является крупным планом объекта.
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
        self._lk_state = None
        # Первый вызов SIFT платит разовую цену ленивой инициализации
        # (~0.6 с); она ложится сюда, в детекцию референса, а не в
        # по-кадровый тайминг.
        return len(self.ref_kp)

    def process(self, frame_bgr):
        """Ищет референсный объект на одном кадре."""
        start = time.perf_counter()
        result = TrackResult(tracked=False, corners=None, good_matches=0, inliers=0)
        if self.ref_des is None:
            raise RuntimeError("Call set_reference() before process()")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.detector.detectAndCompute(gray, None)

        located, state = False, None  # инлайерные корреспонденции детекции

        # 1. Ре-детекция: обычный проход, затем повтор на увеличении ×2 —
        #    мелкому/далёкому объекту на исходном разрешении не хватает
        #    текстуры.
        if des is not None and len(kp) >= 2:
            located, state = self._match_and_fit(kp, des, frame_bgr.shape, result)
            if not located and self.upscale > 1.0:
                big = cv2.resize(gray, None, fx=self.upscale, fy=self.upscale,
                                 interpolation=cv2.INTER_CUBIC)
                kp_big, des_big = self.detector.detectAndCompute(big, None)
                if des_big is not None and len(kp_big) >= 2:
                    located, state = self._match_and_fit(
                        kp_big, des_big, frame_bgr.shape, result,
                        inv_scale=1.0 / self.upscale)

        # 2. LK-перенос: когда ре-детекция не сработала, но объект трекался
        #    на предыдущем кадре, переносим его корреспонденции потоком.
        if not located and self.lk_fallback and self._lk_state is not None:
            located, state = self._flow_propagate(gray, frame_bgr.shape, result)
            result.via_lk = located

        # 3. Обновляем состояние переноса: оно нужно только после кадра,
        #    где объект был найден.
        if located:
            self._lk_state = (gray, *state)
        else:
            self._lk_state = None

        result.ms = (time.perf_counter() - start) * 1000.0
        return result

    def _match_and_fit(self, kp, des, frame_shape, result, inv_scale=1.0):
        """Ре-детекция: сопоставление с референсом + гомография.

        Координаты ключевых точек умножаются на ``inv_scale`` — детекция на
        увеличенном кадре попадает в обычную систему координат кадра.

        Возвращает ``(tracked, state)``, где ``state`` — инлайерные
        корреспонденции (индексы референса, точки кадра), либо
        ``(False, None)``.
        """
        pairs = self.matcher.knnMatch(des, self.ref_des, k=2)
        good = []
        for pair in pairs:
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                good.append(pair[0])
        # Слабое совпадение — именно то, что запускает апскейл-повтор,
        # поэтому оставляем тот из двух проходов, который нашёл больше
        # корреспонденций.
        if len(good) <= result.good_matches:
            return False, None
        result.good_matches = len(good)
        if len(good) < MIN_GOOD_MATCHES:
            return False, None

        frame_pts = np.float32(
            [kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) * inv_scale
        ref_pts = np.float32(
            [self.ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        quad, mask = self._fit_homography(ref_pts, frame_pts, frame_shape, result)
        if quad is None:
            return False, None

        result.tracked = True
        result.corners = quad
        inliers = mask.reshape(-1).astype(bool)
        ref_idx = np.array([m.trainIdx for m in good])[inliers]
        return True, (ref_idx, frame_pts.reshape(-1, 2)[inliers])

    def _flow_propagate(self, gray, frame_shape, result):
        """Переносит корреспонденции прошлого кадра через неудачный кадр.

        Точки перемещаются потоком Лукаса–Канаде и фильтруются проверкой
        forward-backward, затем гомография заново строится к точкам
        РЕФЕРЕНСА, которым они соответствуют (а не к прошлому кадру) — это
        ограничивает дрейф.
        """
        gray_prev, ref_idx_prev, pts_prev = self._lk_state
        prev_pts = pts_prev.reshape(-1, 1, 2)

        fwd, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            gray_prev, gray, prev_pts, None,
            winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA)
        moved = st_fwd.reshape(-1).astype(bool)
        if moved.sum() < MIN_GOOD_MATCHES:
            return False, None
        pts_fwd = fwd.reshape(-1, 2)[moved]
        ref_idx = ref_idx_prev[moved]

        # Forward-backward: обратный поток должен вернуть точку на прежнее
        # место с точностью LK_FB_MAX_ERR.
        bwd, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, gray_prev, pts_fwd.reshape(-1, 1, 2), None,
            winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA)
        came_back = st_bwd.reshape(-1).astype(bool) & (
            np.linalg.norm(bwd.reshape(-1, 2) - pts_prev, axis=1) < LK_FB_MAX_ERR)
        if came_back.sum() < MIN_GOOD_MATCHES:
            return False, None
        pts_fwd = pts_fwd[came_back]
        ref_idx = ref_idx[came_back]
        result.good_matches = int(came_back.sum())

        ref_pts = np.float32(
            [self.ref_kp[i].pt for i in ref_idx]).reshape(-1, 1, 2)
        quad, mask = self._fit_homography(
            ref_pts, pts_fwd.reshape(-1, 1, 2), frame_shape, result)
        if quad is None:
            return False, None

        result.tracked = True
        result.corners = quad
        inliers = mask.reshape(-1).astype(bool)
        return True, (ref_idx[inliers], pts_fwd[inliers])

    def _fit_homography(self, ref_pts, frame_pts, frame_shape, result):
        """Строит гомографию референс → кадр и проецирует углы референса.

        Заливает ``result.inliers``. Возвращает ``(quad, mask)`` или
        ``(None, None)``, если подгонка не удалась, инлайеров меньше
        ``min_inliers`` или квадр не прошёл геометрические проверки.
        """
        h_mat, mask = cv2.findHomography(
            ref_pts, frame_pts, self.h_method, self.reproj_thresh)
        if h_mat is None:
            return None, None
        result.inliers = int(mask.sum())
        quad = cv2.perspectiveTransform(self.ref_corners, h_mat).reshape(4, 2)
        if result.inliers < self.min_inliers or not self._quad_is_sane(quad, frame_shape):
            return None, None
        return quad, mask

    def _quad_is_sane(self, quad, frame_shape):
        """Отсекает вырожденные гомографии тремя геометрическими проверками.

        Подгонка по 4 почти коллинеарным точкам может идеально
        репроецировать свои же точки, но дать схлопнутый или улетевший
        четырёхугольник.
        """
        h, w = frame_shape[:2]
        # 1) Выпуклость: векторные произведения соседних рёбер одного знака.
        edges = np.roll(quad, -1, axis=0) - quad
        nxt = np.roll(edges, -1, axis=0)
        cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
        if not (np.all(cross > 0) or np.all(cross < 0)):
            return False
        # 2) Границы площади (формула шнурования).
        x, y = quad[:, 0], quad[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if not (MIN_AREA_RATIO * self.ref_area <= area <= MAX_AREA_RATIO * self.ref_area):
            return False
        # 3) Углы не дальше ~размера кадра от центра кадра.
        if np.any(np.abs(x - w / 2) > w) or np.any(np.abs(y - h / 2) > h):
            return False
        return True


def track_video(video_path, tracker=None, **tracker_kwargs):
    """Генерирует ``(номер_кадра, кадр, TrackResult)`` для всего видео.

    Кадр 0 расходуется здесь: по заданию это крупный план объекта, поэтому
    он становится референсной моделью. Он выдаётся с синтетическим
    TrackResult, четырёхугольник которого покрывает весь кадр. Кадры 1..N
    выдаются с настоящими результатами трекинга, пока ``read()`` не
    потерпит неудачу (числу кадров из метаданных видео доверять нельзя).

    :param video_path: путь к входному видео
    :param tracker: опционально, уже настроенный ObjectTracker
    :param tracker_kwargs: передаются в ObjectTracker, если ``tracker`` is None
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
