import cv2
import os

def create_video_from_images(image_paths, output_video_name, fps=3):
    images = []
    
    # 读取所有图片，按顺序拼接
    for image_path in image_paths:
        if os.path.exists(image_path):
            img = cv2.imread(image_path)
            images.append(img)
        else:
            print(f"文件 {image_path} 不存在，跳过。")
            return
    
    # 获取图片的尺寸（假设所有图片尺寸相同）
    height, width, _ = images[0].shape
    
    # 设置视频编解码器和输出视频文件
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # 编码格式可以根据需要更改（例如 "XVID", "MJPG" 等）
    out = cv2.VideoWriter(output_video_name, fourcc, fps, (width, height))  # 帧率设置为3
    
    # 将所有图片写入视频
    for image in images:
        out.write(image)
    
    # 释放视频写入对象
    out.release()
    print(f"视频已保存到 {output_video_name}")

def process_folders(base_folder):
    # 子文件夹名列表（按顺序排列）
    subfolders = [
        "3840e7b7-a", "dd961bd9-7", "5def80f5-5", "541aedd6-a", "ab0efb52-6",
        "24417e10-a", "ebf5df73-0", "ff7ce445-7", "cff8d97b-4", "32c1c2b9-f",
        "6f3e9c00-9", "e80c7be7-a", "69dceb73-4", "a9267f27-4", "3ae57ed4-f",
        "520d04de-a", "59c8b3ff-9", "2a162847-2", "6b4f2a6c-a", "9f1dbdff-7"
    ]
    
    # 生成9个视频
    for i in range(9):
        image_paths = []
        
        # 为每个视频收集9个文件夹的相同编号图片
        for folder_name in subfolders:
            image_path = os.path.join(base_folder, folder_name, "test", "ours_100", "renders", f"{str(i).zfill(5)}.png")
            image_paths.append(image_path)
        
        # 输出视频文件名
        output_video_name = f"video_{i+1}.mp4"
        
        # 创建视频
        create_video_from_images(image_paths, output_video_name, fps=3)

# 设置输入的文件夹路径（例如output文件夹）
base_folder = "output"

# 执行文件夹处理
process_folders(base_folder)