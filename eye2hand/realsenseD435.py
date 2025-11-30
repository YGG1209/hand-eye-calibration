#!/usr/bin/env python

import pyrealsense2 as rs
import numpy as np

class Camera(object):
    def __init__(self, width=1280, height=720, fps=30):
        self.im_width = width
        self.im_height = height
        self.fps = fps
        self.pipeline = None
        self.scale = None
        self.intrinsics = None
        self.distortion = None
        self.connect()

    def connect(self):
        # 创建一个pipeline
        self.pipeline = rs.pipeline()
        # 创建一个config
        config = rs.config()

        # 配置深度和颜色流
        # 注意：检查你的相机是否支持这个组合
        config.enable_stream(rs.stream.depth, self.im_width, self.im_height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.im_width, self.im_height, rs.format.bgr8, self.fps)

        # 启动数据流
        profile = self.pipeline.start(config)
        # 获取深度传感器的深度比例因子
        depth_sensor = profile.get_device().first_depth_sensor()
        self.scale = depth_sensor.get_depth_scale()

        # 获取内参
        align_to = rs.stream.color
        self.align = rs.align(align_to)
        
        # 等待几帧让相机稳定
        for _ in range(10):
            self.pipeline.wait_for_frames()

        # 获取对齐后的帧的内参
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        intr = color_frame.get_profile().as_video_stream_profile().get_intrinsics()
        
        # 将内参转换为一个numpy数组或你需要的格式
        self.intrinsics = np.array([
            [intr.fx, 0, intr.ppx],
            [0, intr.fy, intr.ppy],
            [0, 0, 1]
        ])
        
        self.distortion = np.asanyarray(intr.coeffs)
        print("RealSense D435相机初始化成功！")
        print(f"分辨率: {self.im_width}x{self.im_height}, 帧率: {self.fps}")
        print(f"相机内参 (Fx, Fy, Cx, Cy): {intr.fx:.2f}, {intr.fy:.2f}, {intr.ppx:.2f}, {intr.ppy:.2f}")
        print(f"畸变系数 (Distortion Coefficients): {intr.coeffs}")
    def get_data(self):
        # 等待一对连贯的帧：深度和颜色
        frames = self.pipeline.wait_for_frames()

        # 对齐深度帧到颜色帧
        aligned_frames = self.align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            print("错误：无法获取帧数据")
            return None, None

        # 将图像转换为numpy数组
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        return color_image, depth_image

    def stop(self):
        # 停止数据流
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense相机已停止。")

