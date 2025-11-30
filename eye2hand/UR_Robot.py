#coding=utf8
import socket
import struct
import time
import numpy as np
from realsenseD435 import Camera 

class UR_Robot:
    def __init__(self, tcp_host_ip, tcp_port, is_use_camera=True):
        self.tcp_host_ip = tcp_host_ip
        self.tcp_port = tcp_port
        self.is_use_camera = is_use_camera

        # 关节运动的默认速度和加速度
        self.joint_acc = 1.4  # 关节加速度
        self.joint_vel = 1.05 # 关节速度

        # 用于阻塞调用的关节位置容差（单位：弧度）
        self.joint_tolerance = 0.01

        self.cam_intrinsics = None # 初始化相机内参为空
        if self.is_use_camera:
            # 从RealSense相机获取RGB-D数据
            self.camera = Camera(width=1280, height=720) # 根据实际情况调整分辨率
            self.cam_intrinsics = self.camera.intrinsics  # 获取相机内参矩阵

    def move_j(self, joint_configuration, k_acc=0.5, k_vel=0.5, t=0, r=0):
        self.tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp_socket.connect((self.tcp_host_ip, self.tcp_port))

        # 构建并发送movej指令
        tcp_command = "movej([%f" % joint_configuration[0]
        for joint_idx in range(1, 6):
            tcp_command += ",%f" % joint_configuration[joint_idx]
        tcp_command += "],a=%f,v=%f,t=%f,r=%f)\n" % (k_acc * self.joint_acc, k_vel * self.joint_vel, t, r)
        self.tcp_socket.send(str.encode(tcp_command))

        # 等待机器人到达目标位置
        state_data = self.tcp_socket.recv(1500)
        actual_joint_positions = self.parse_tcp_state_data(state_data, 'joint_data')
        # 循环检查当前关节位置是否在目标位置的容差范围内
        while not all([np.abs(actual_joint_positions[j] - joint_configuration[j]) < self.joint_tolerance for j in range(6)]):
            state_data = self.tcp_socket.recv(1500)
            if not state_data:
                break
            actual_joint_positions = self.parse_tcp_state_data(state_data, 'joint_data')
            time.sleep(0.01)

        self.tcp_socket.close()
        return True

    def parse_tcp_state_data(self, data, subpackage):
        # 定义数据包结构
        dic = {'MessageSize': 'i', 'Time': 'd', 'q target': '6d', 'qd target': '6d', 'qdd target': '6d',
               'I target': '6d', 'M target': '6d', 'q actual': '6d', 'qd actual': '6d', 'I actual': '6d',
               'I control': '6d', 'Tool vector actual': '6d', 'TCP speed actual': '6d', 'TCP force': '6d',
               'Tool vector target': '6d', 'TCP speed target': '6d', 'Digital input bits': 'd',
               'Motor temperatures': '6d', 'Controller Timer': 'd', 'Test value': 'd', 'Robot Mode': 'd',
               'Joint Modes': '6d', 'Safety Mode': 'd', 'empty1': '6d', 'Tool Accelerometer values': '3d',
               'empty2': '6d', 'Speed scaling': 'd', 'Linear momentum norm': 'd', 'SoftwareOnly': 'd',
               'softwareOnly2': 'd', 'V main': 'd', 'V robot': 'd', 'I robot': 'd', 'V actual': '6d',
               'Digital outputs': 'd', 'Program state': 'd', 'Elbow position': 'd', 'Elbow velocity': '3d'}

        # 逐个解包
        for key in dic:
            fmtsize = struct.calcsize(dic[key])
            data1, data = data[0:fmtsize], data[fmtsize:]
            fmt = "!" + dic[key]
            dic[key] = struct.unpack(fmt, data1)

        if subpackage == 'joint_data':  # 获取关节数据
            return np.array(dic["q actual"])
        elif subpackage == 'cartesian_info': # 获取笛卡尔坐标数据
            return np.array(dic["Tool vector actual"])
        return None

    def get_camera_data(self):
        color_img, depth_img = self.camera.get_data()
        return color_img, depth_img
    
