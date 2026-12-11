import json
import select
import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from camera.zed_mini import ZedMini
from eye_in_hand_calib.eye_ihand import CORNER_THRESHOLD, EyeInHandCalibration
from robotic_arm import ur5_control


SAMPLE_COUNT = 40
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


class UR5ZedMiniCalibration:
    """基于 UR5 拖拽示教与 ZED Mini 相机执行眼在手上手眼标定。"""

    # 连接相机与机械臂，初始化手眼标定器。
    def __init__(self):
        self.camera = ZedMini()
        camera_matrix, distortion = self.camera.get_intrinsics()
        self.calibrator = EyeInHandCalibration(camera_matrix, distortion)
        self.robot = ur5_control.connect()

    # 采集单帧图像刷新状态，并在触发时记录标定样本。
    def process_frame(self, capture):
        image = self.camera.get_image()
        tcp_pose = ur5_control.pose(self.robot) if capture else None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        board_points, corners = self.calibrator.detect_corners(gray)
        measurement = self.calibrator.measure_board(board_points, corners) if corners is not None else None

        count = 0 if corners is None else len(corners)
        error = "--" if measurement is None else f"{measurement['reprojection_rms_px']:.3f} px"
        status = ""
        if capture:
            if count <= CORNER_THRESHOLD:
                status = f" | 需超过 {CORNER_THRESHOLD} 个角点"
            elif self.calibrator.add_sample(gray, tcp_pose) is not None:
                status = " | 已采集"
            else:
                status = " | 本帧未采集"
        print(
            f"\r有效角点 {count} | 重投影 RMS {error} | "
            f"样本 {len(self.calibrator.samples)}/{SAMPLE_COUNT}{status}\033[K",
            end="\n" if capture else "",
            flush=True,
        )

    # 求解手眼变换并将标定结果保存为 JSON 文件。
    def save_calibration(self):
        result = self.calibrator.solve()
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = OUTPUT_DIR / f"hand_eye_{timestamp}.json"
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"标定结果已保存到 {output_path}")

    # 退出拖拽模式，关闭机械臂连接与相机。
    def close(self):
        ur5_control.end_teach_mode(self.robot)
        ur5_control.disconnect(self.robot)
        self.camera.close()

    # 开启拖拽示教，回车采集样本并在采满后计算保存。
    def run(self):
        ur5_control.teach_mode(self.robot)
        print(
            f"拖动 UR5 并停稳后按回车采集，共需 {SAMPLE_COUNT} 组，"
            f"每组需超过 {CORNER_THRESHOLD} 个角点。按 q 再回车退出。"
        )

        while len(self.calibrator.samples) < SAMPLE_COUNT:
            capture = False
            if select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline()
                if not command or command.strip().lower() == "q":
                    break
                if not command.strip():
                    capture = True
            self.process_frame(capture)

        self.close()
        print()
        if len(self.calibrator.samples) == SAMPLE_COUNT:
            self.save_calibration()


# 启动手眼标定主流程。
def main():
    calibration = UR5ZedMiniCalibration()
    calibration.run()


if __name__ == "__main__":
    main()
