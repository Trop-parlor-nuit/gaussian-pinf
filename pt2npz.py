import torch
import numpy as np

# 载入 pt 文件
pt_file_path = './output/fb5945ba-e/opacity_pred_100.pt'
tensor = torch.load(pt_file_path)

# 检查数据形状
print(tensor.shape)

# 将张量转换为 numpy 数组
numpy_array = tensor.squeeze().cpu().numpy()  # 如果有单一维度 (例如，160x320x160x1) 使用 squeeze 去除

# 保存为 npz 文件
npz_file_path = './output/fb5945ba-e/opacity_pred_100.npz'
np.savez(npz_file_path, arr_0=numpy_array)

print(f"文件已保存为 {npz_file_path}")