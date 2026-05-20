"""
创建demo图片文件的脚本
使用PIL创建简单的彩色图片作为测试数据
"""
import os
from PIL import Image, ImageDraw, ImageFont

def create_demo_images():
    """
    创建demo图片，每个帖子对应一张图片
    """
    images_dir = os.path.join(os.path.dirname(__file__), 'data', 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    # 定义10种不同的颜色用于区分不同帖子
    colors = [
        (255, 100, 100),   # 红色
        (100, 255, 100),   # 绿色
        (100, 100, 255),   # 蓝色
        (255, 255, 100),   # 黄色
        (255, 100, 255),   # 紫色
        (100, 255, 255),   # 青色
        (255, 150, 100),   # 橙色
        (150, 100, 255),   # 深紫色
        (100, 255, 150),   # 浅绿色
        (255, 100, 150),   # 粉红色
    ]
    
    # 创建10张图片
    for i in range(1, 11):
        # 创建200x200的图片
        img = Image.new('RGB', (200, 200), color=colors[i-1])
        
        # 在图片上绘制帖子ID
        draw = ImageDraw.Draw(img)
        try:
            # 尝试使用系统字体
            font = ImageFont.truetype('arial.ttf', 40)
        except:
            # 如果找不到字体，使用默认字体
            font = ImageFont.load_default()
        
        text = f'Post {i}'
        # 计算文字位置使其居中（使用textbbox替代textsize）
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (200 - text_width) // 2
        y = (200 - text_height) // 2
        
        draw.text((x, y), text, fill=(255, 255, 255), font=font)
        
        # 保存图片
        img_path = os.path.join(images_dir, f'{i}.jpg')
        img.save(img_path)
        print(f"已创建图片: {img_path}")

if __name__ == '__main__':
    create_demo_images()
