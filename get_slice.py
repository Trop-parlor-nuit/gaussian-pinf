import os
import torch
import matplotlib.pyplot as plt

# ----------------------
# 读取你的烟雾 Tensor
# ----------------------
path = "./output/a41d42e5-9/opacity_pred_100.pt"#"./sample_save/grid_tensor_0.pt"#"grid_tensor_uncond.pt"
vol = torch.load(path)              # (160, 320, 160, 1)
#vol = vol.squeeze(-1)               # (160, 320, 160)

print("Volume shape:", vol.shape)

# ----------------------
# 保存目录
# ----------------------
save_dir = "./smoke_slices_uncond"
os.makedirs(save_dir, exist_ok=True)

# ----------------------
# 选择切片
# ----------------------
z_slices = [20, 40, 80, 120]
y_slices = [50, 150, 250]
x_slices = [30, 80, 120]

# ----------------------
# 保存函数（无显示）
# ----------------------
def save_slice(img, filename):
    plt.figure(figsize=(5, 4))
    plt.imshow(img, cmap="inferno")
    plt.colorbar()
    plt.axis("off")
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()  # 不显示、不占用GUI


# ----------------------
# 保存 Z 方向切片
# ----------------------
for z in z_slices:
    save_slice(vol[z, :, :], f"{save_dir}/z_{z}.png")

# ----------------------
# 保存 Y 方向切片
# ----------------------
for y in y_slices:
    save_slice(vol[:, y, :], f"{save_dir}/y_{y}.png")

# ----------------------
# 保存 X 方向切片
# ----------------------
for x in x_slices:
    save_slice(vol[:, :, x], f"{save_dir}/x_{x}.png")

print(f"Saved slice images to: {save_dir}")
