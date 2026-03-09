import os
import subprocess

# 设定参数范围
start_idx = 185
end_idx = 190

# 循环运行命令
for i in range(start_idx, end_idx + 1):
    # 设置命令中的参数
    command = f"python train_opacity_vis_dense_compute_grad_scale.py --id {i} --iterations 200 -s /data/data0/lnm/pinf_new/pinf_smoke/data/Test/ --eval --densify_from_iter 100000000 --densify_until_iter 0 --aniso_loss_weight 2.0 --opacity_loss_weight 5.0 --opacity_loss_volume /data/data0/lnm/cloudy_project/cloudy_project/examples/density/density_{i:04d}.pt --opacity_loss_sigma 0.1 --opacity_loss_batch_size 8192000 --opacity_loss_chunk_size 8 --port {i+4000}"
    
    # 输出当前运行的命令
    print(f"Running command: {command}")
    
    # 执行命令
    subprocess.run(command, shell=True, check=True)

    print(f"Command for grid_tensor_gt_{i}.pt executed successfully.\n")