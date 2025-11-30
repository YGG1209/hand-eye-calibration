#!/usr/bin/env python

import numpy as np
import time
import cv2
from UR_Robot import UR_Robot
from roboticstoolbox import models

tcp_host_ip = '192.168.0.198'
tcp_port = 30003
POSE_DEG = [ 
    [-31.52, -85.17, -120.18, -89.55, 0, 113.48],
    [-15.11, -85.17, -120.18, -89.55, 0, 76.44],
    [0.31, -85.17, -120.18, -89.55, 0, 140.71],
    [-29.51, -104.66, -90.35, -89.55, 0, 95.01],
    [-39.87, -104.66, -90.35, -89.55, 0, 79.7],
    [-39.7, -127.68, -50.84, -89.55, 18.24, 79.7],
    [-46.22, -127.68, -50.84, -89.55, 6.69, 70.56],
    [-24.91, -127.68, -50.84, -89.55, 6.69, 61.84],
    [-20.29, -127.68, -50.84, -89.55, 6.69, 108.5],
    [-41.7, -129.55, -77.06, -89.55, 1.22, 100.89],
    [-48.02, -138.14, -51.57, -89.55, 1.21, 115.43],
    [-58.3, -138.14, -51.57, -89.55, 1.21, 105.16],
    [-40.41, -138.14, -51.57, -89.55, 1.21, 75.32],
    [-13.5, -106.79, -88.97, -89.55, 1.22, 105.93],
    [-37.08, -136.86, -46.92, -89.55, 1.22, 78.43],
    [-28.19, -136.84, -46.92, -89.55, 1.22, 114.68],
    [-44.97, -136.85, -46.92, -89.55, 1.22, 105.70]
]
POSE_RAD = np.deg2rad(POSE_DEG)


CHESSBOARD_SIZE = (8, 6) # 内部角点数量 (宽, 高)
SQUARE_SIZE = 0.025      # 每个方格的边长 (米)

# TCP 定义：棋盘格坐标系原点(第一个角点)相对于机器人法兰盘(如果在示教器上定义了TCP那就是TCP相对于原点)的变换
# 这个定义非常重要，需要精确测量
T_tool_target = np.array([
    [1, 0, 0, 0.0],    # X平移
    [0, 1, 0, 0.0],    # Y平移
    [0, 0, 1, 0.23],   # Z平移
    [0, 0, 0, 1]
])


ur5 = models.DH.UR5()
# 生成棋盘格所有角点的理想3D坐标
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE

# 准备空列表存储所有点
all_measured_pts = []
all_observed_pts = []
all_observed_pix = [] # 这个也一并保存，用于后续优化

# 连接机器人
print('连接机器人')
robot = UR_Robot(tcp_host_ip, tcp_port)
robot.joint_acc = 1.4
robot.joint_vel = 1.05

# 循环采集数据
print('开始采集数据')
num_poses = len(POSE_RAD)
for i, joint_angles in enumerate(POSE_RAD):
    
    robot.move_j(joint_angles)
    time.sleep(2.0)
    
    T_base_tool = ur5.fkine(joint_angles).A # .A 将SE3对象转为numpy数组
    
    # 计算出当前棋盘格坐标系在机器人基座下的位姿 
    T_base_target = T_base_tool @ T_tool_target
    
    camera_color_img, camera_depth_img = robot.get_camera_data()
    gray_data = cv2.cvtColor(camera_color_img, cv2.COLOR_RGB2GRAY)
    
    # 棋盘格尺寸使用变量
    checkerboard_found, corners = cv2.findChessboardCorners(gray_data, CHESSBOARD_SIZE, None)
    
    if checkerboard_found:
        refine_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray_data, corners, (11,11), (-1,-1), refine_criteria)

        # 循环处理所有角点
        temp_measured_pts = []
        temp_observed_pts = []
        temp_observed_pix = []
        
        for corner_idx in range(len(corners_refined)):
            # 计算观测点
            corner_pix_2d = np.round(corners_refined[corner_idx, 0, :]).astype(int)
            depth = camera_depth_img[corner_pix_2d[1], corner_pix_2d[0]]
            
            if depth == 0: continue # 深度为0的点无效，跳过
            
            cam_intr = robot.cam_intrinsics
            x_cam = (corner_pix_2d[0] - cam_intr[0][2]) * depth / cam_intr[0][0]
            y_cam = (corner_pix_2d[1] - cam_intr[1][2]) * depth / cam_intr[1][1]
            temp_observed_pts.append([x_cam, y_cam, depth])
            temp_observed_pix.append(corner_pix_2d)

            # 计算测量点 (measured_pts) 
            # 获取该角点在棋盘格坐标系下的理想坐标
            p_target = np.append(objp[corner_idx], 1) # 转为齐次坐标 [x,y,z,1]
            # 将其变换到机器人基座坐标系下
            p_base_homogeneous = T_base_target @ p_target
            temp_measured_pts.append(p_base_homogeneous[:3])
            
        # 如果这个姿态下成功采集到了有效的点，就加入总列表
        if len(temp_measured_pts) > 0:
            all_measured_pts.extend(temp_measured_pts)
            all_observed_pts.extend(temp_observed_pts)
            all_observed_pix.extend(temp_observed_pix)
        else:
            print("没有采集到有效数据")

        # 可视化
        vis = cv2.drawChessboardCorners(cv2.cvtColor(camera_color_img, cv2.COLOR_RGB2BGR), CHESSBOARD_SIZE, corners_refined, True)
        cv2.imshow('window', vis)
        cv2.waitKey(50)

# 保存数据到文件
if len(all_measured_pts) > 10: # 设置一个合理的阈值
    np.savez(
        '/home/g/ygg/grasp_ws/src/graspnet_ur5/eye2hand/calibration_save/hand_eye_data.npz', # 新的文件名以作区分
        measured_pts=np.asarray(all_measured_pts),
        observed_pts=np.asarray(all_observed_pts),
        observed_pix=np.asarray(all_observed_pix),
        cam_intrinsics=robot.cam_intrinsics
    )
    print("成功收集数据")
else:
    print("采集的数据不够")

cv2.destroyAllWindows()

