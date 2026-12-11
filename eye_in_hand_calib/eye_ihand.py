from collections import Counter

import cv2
import numpy as np


PATTERN_SIZE = (7, 10)
SQUARE_LENGTH_M = 0.020
CORNER_THRESHOLD = 25


class EyeInHandCalibration:
    """输入标定板图像与机械臂 TCP 位姿，求解眼在手上手眼变换。"""

    # 初始化标定参数并构建标定板坐标与标记字典。
    def __init__(self, camera_matrix, distortion):
        self.camera_matrix = np.array(camera_matrix, dtype=np.float64)
        self.distortion = np.array(distortion, dtype=np.float64)
        self.samples = []

        columns, rows = PATTERN_SIZE
        self.board_points = np.zeros((rows, columns, 3), dtype=np.float32)
        self.board_points[:, :, :2] = np.mgrid[:columns, :rows].T * SQUARE_LENGTH_M

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.marker_cells = {}
        marker_id = ((columns + 1) // 2) * (rows + 1) - 1
        for row in range(rows + 1):
            for column in range(row % 2, columns + 1, 2):
                marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 8, borderBits=2)
                bits = np.rot90(marker[2:6, 2:6], 2)
                self.marker_cells[bits.tobytes()] = (row, column)
                marker_id -= 1

    # 检测局部棋盘并匹配整板角点坐标。
    def detect_corners(self, gray):
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(
            gray, (3, 3), cv2.CALIB_CB_LARGER | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            return None, None

        grid = corners.reshape(*meta.shape, 2)
        best_votes = 0
        best_match = None, None
        for layout in (grid, grid[:, ::-1]):
            for turns in range(4):
                ordered = np.rot90(layout, turns)
                rows, columns = ordered.shape[:2]
                for (top, left), votes in self.grid_origins(gray, ordered).items():
                    if votes > best_votes:
                        board = self.board_points[top:top + rows, left:left + columns]
                        best_match = (
                            np.ascontiguousarray(board.reshape(-1, 3)),
                            np.ascontiguousarray(ordered.reshape(-1, 2)),
                        )
                        best_votes = votes
        return best_match

    # 用可见标记的编码定位局部网格。
    def grid_origins(self, gray, grid):
        rows, columns = grid.shape[:2]
        votes = Counter()
        if columns > PATTERN_SIZE[0] or rows > PATTERN_SIZE[1]:
            return votes

        width, height = 8 * (columns - 1), 8 * (rows - 1)
        quad = np.float32([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
        rectified_quad = np.float32([
            [-0.5, -0.5], [width - 0.5, -0.5],
            [width - 0.5, height - 0.5], [-0.5, height - 0.5],
        ])
        transform = cv2.getPerspectiveTransform(quad, rectified_quad)
        rectified = cv2.warpPerspective(gray, transform, (width, height))

        for row in range(rows - 1):
            for column in range(columns - 1):
                y, x = 8 * row + 2, 8 * column + 2
                _, bits = cv2.threshold(
                    rectified[y:y + 4, x:x + 4], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
                )
                marker_cell = self.marker_cells.get(bits.tobytes())
                if marker_cell is not None:
                    marker_row, marker_column = marker_cell
                    top, left = marker_row - row - 1, marker_column - column - 1
                    if 0 <= top <= PATTERN_SIZE[1] - rows and 0 <= left <= PATTERN_SIZE[0] - columns:
                        votes[top, left] += 1
        return votes

    # 计算标定板位姿和像素重投影 RMS。
    def measure_board(self, board_points, corners):
        solved, rvec, tvec = cv2.solvePnP(
            board_points, corners, self.camera_matrix, self.distortion
        )
        if not solved:
            return None

        projected, _ = cv2.projectPoints(
            board_points, rvec, tvec, self.camera_matrix, self.distortion
        )
        residual = projected.reshape(-1, 2) - corners
        rms_px = np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
        return {
            "board_to_camera_rvec_rad": rvec.ravel().tolist(),
            "board_to_camera_tvec_m": tvec.ravel().tolist(),
            "reprojection_rms_px": float(rms_px),
        }

    # 提取单帧图像与机械臂位姿并记录有效标定样本。
    def add_sample(self, image, tcp_pose):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        board_points, corners = self.detect_corners(gray)
        if corners is None or len(corners) <= CORNER_THRESHOLD:
            return None

        measurement = self.measure_board(board_points, corners)
        if measurement is None:
            return None

        sample = {
            "tcp_pose_m_rad": list(tcp_pose),
            "corner_count": len(corners),
            **measurement,
        }
        self.samples.append(sample)
        return sample

    # 根据已记录样本求解相机到 TCP 的手眼变换。
    def solve(self):
        tcp_poses = [sample["tcp_pose_m_rad"] for sample in self.samples]
        rotation, translation = cv2.calibrateHandEye(
            [cv2.Rodrigues(np.array(pose[3:], dtype=np.float64))[0] for pose in tcp_poses],
            [np.array(pose[:3], dtype=np.float64) for pose in tcp_poses],
            [np.array(sample["board_to_camera_rvec_rad"], dtype=np.float64) for sample in self.samples],
            [np.array(sample["board_to_camera_tvec_m"], dtype=np.float64) for sample in self.samples],
            method=cv2.CALIB_HAND_EYE_PARK,
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation.ravel()
        return {
            "method": "PARK",
            "T_tcp_from_camera": transform.tolist(),
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.distortion.tolist(),
            "pattern_size": PATTERN_SIZE,
            "square_length_m": SQUARE_LENGTH_M,
            "samples": self.samples,
        }

    # 输入图像与机械臂位姿序列，输出眼在手上手眼标定结果。
    def calibrate(self, images, tcp_poses):
        self.samples = []
        for image, tcp_pose in zip(images, tcp_poses):
            self.add_sample(image, tcp_pose)
        return self.solve()
