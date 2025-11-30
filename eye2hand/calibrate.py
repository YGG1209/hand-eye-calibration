#!/usr/bin/env python

import numpy as np
from scipy import optimize

class Calibrator:
    def __init__(self):
        data_file_path = "/home/g/ygg/grasp_ws/src/graspnet_ur5/eye2hand/calibration_save/hand_eye_data.npz"
        # 从文件加载所有需要的数据
        data = np.load(data_file_path)
        print("成功加载数据")
        self.measured_pts = data['measured_pts']
        self.observed_pts = data['observed_pts']
        self.observed_pix = data['observed_pix']
        self.cam_intrinsics = data['cam_intrinsics']
        self.world2camera = np.eye(4)

    #  定义核心算法
    def get_rigid_transform(self, A, B):
        assert len(A) == len(B)
        N = A.shape[0]
        centroid_A = np.mean(A, axis=0)
        centroid_B = np.mean(B, axis=0)
        AA = A - np.tile(centroid_A, (N, 1))
        BB = B - np.tile(centroid_B, (N, 1))
        H = np.dot(np.transpose(AA), BB)
        U, S, Vt = np.linalg.svd(H)
        R = np.dot(Vt.T, U.T)
        if np.linalg.det(R) < 0:
           Vt[2,:] *= -1
           R = np.dot(Vt.T, U.T)
        t = np.dot(-R, centroid_A.T) + centroid_B.T
        return R, t

    def get_rigid_transform_error(self, z_scale):
        # 根据新的z_scale重新计算观测点3D坐标
        observed_z = self.observed_pts[:, 2:] * z_scale
        observed_x = (self.observed_pix[:, [0]] - self.cam_intrinsics[0][2]) * observed_z / self.cam_intrinsics[0][0]
        observed_y = (self.observed_pix[:, [1]] - self.cam_intrinsics[1][2]) * observed_z / self.cam_intrinsics[1][1]
        new_observed_pts = np.concatenate((observed_x, observed_y, observed_z), axis=1)

        # 估算刚体变换
        R, t = self.get_rigid_transform(self.measured_pts, new_observed_pts)
        t = t.reshape(3, 1)
        self.world2camera = np.concatenate(
            (np.concatenate((R, t), axis=1), np.array([[0, 0, 0, 1]])), axis=0
        )
        
        # 计算RMSE（均方根误差）误差
        registered_pts = np.dot(R, self.measured_pts.T) + t
        error = registered_pts.T - new_observed_pts
        error = np.sum(error**2)
        rmse = np.sqrt(error / self.measured_pts.shape[0])
        return rmse

    # 执行标定流程
    def run_calibration(self):
        z_scale_init = 1.0
        optim_result = optimize.minimize(self.get_rigid_transform_error, z_scale_init, method='Nelder-Mead')
        camera_depth_offset = optim_result.x[0]

        # 使用优化后的结果，计算最终的变换矩阵
        final_rmse = self.get_rigid_transform_error(camera_depth_offset)
        print(f"计算得到的RMSE: {final_rmse:.6f}")
        
        # world2camera 是 T_cam_base
        T_cam_base = self.world2camera
        T_base_cam = np.linalg.inv(T_cam_base)
        
        print("\n相机相对于机器人基座的变换矩阵 (T_base_cam):")
        print(T_base_cam)
        
        # 4. 保存结果
        np.savetxt('/home/g/ygg/grasp_ws/src/graspnet_ur5/eye2hand/calibration_save/T_base_cam.txt', T_base_cam, delimiter=' ')
        np.save('/home/g/ygg/grasp_ws/src/graspnet_ur5/eye2hand/calibration_save/T_base_cam.npy', T_base_cam)
        print("Done.")
if __name__ == "__main__":
    calibrator = Calibrator()
    calibrator.run_calibration()