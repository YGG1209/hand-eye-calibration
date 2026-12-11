import cv2
import numpy as np
import pyzed.sl as sl


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CAMERA_FPS = 15


class ZedMini:
    """打开 ZED Mini 相机，提供手眼标定所需的图像与相机内参。"""

    # 初始化并打开相机。
    def __init__(self, side="right"):
        self.side = side
        self.view = sl.VIEW.RIGHT if side == "right" else sl.VIEW.LEFT
        self.image_mat = sl.Mat()
        self.zed = sl.Camera()
        params = sl.InitParameters(
            camera_resolution=sl.RESOLUTION.HD720,
            camera_fps=CAMERA_FPS,
            depth_mode=sl.DEPTH_MODE.NONE,
        )
        self.zed.open(params)

    # 获取缩放后图像对应的相机内参矩阵与畸变系数。
    def get_intrinsics(self):
        config = self.zed.get_camera_information().camera_configuration
        calib = config.calibration_parameters
        cam = calib.right_cam if self.side == "right" else calib.left_cam

        sx = IMAGE_WIDTH / config.resolution.width
        sy = IMAGE_HEIGHT / config.resolution.height
        fx = float(cam.fx) * sx
        fy = float(cam.fy) * sy
        cx = (float(cam.cx) + 0.5) * sx - 0.5
        cy = (float(cam.cy) + 0.5) * sy - 0.5

        camera_matrix = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        distortion = np.zeros(5, dtype=np.float64)
        return camera_matrix, distortion

    # 采集一帧去畸变后的 BGR 图像。
    def get_image(self):
        self.zed.grab()
        self.zed.retrieve_image(self.image_mat, self.view)
        bgr = cv2.cvtColor(self.image_mat.get_data(), cv2.COLOR_BGRA2BGR)
        return cv2.resize(bgr, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)

    # 关闭相机释放资源。
    def close(self):
        self.zed.close()
