"""
图像搜索模块

提供基于CLIP模型的图像搜索功能

主要功能：
- 加载CLIP预训练模型
- 构建和持久化FAISS索引
- 执行图像相似度搜索
"""

import os
import numpy as np
import faiss
import clip
import torch
from PIL import Image
from db_utils import get_all_image_paths, save_embedding_cache, load_embedding_cache, save_index, load_index

# 全局变量：图像搜索模型和FAISS索引
image_model = None
image_preprocess = None
image_index = None
image_ids = None
device = None

def init_image_search(use_cache: bool = True):
    """
    初始化图像搜索系统
    
    加载CLIP模型并从本地图片文件建立FAISS索引
    优先从缓存加载索引，不存在则重建并保存
    
    参数: use_cache - 是否使用缓存的embedding和索引
    """
    global image_model, image_preprocess, image_index, image_ids, device
    
    # 确定设备（优先使用GPU）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载CLIP模型
    print("正在加载CLIP模型...")
    image_model, image_preprocess = clip.load("ViT-B/32", device=device)
    
    # 尝试加载FAISS索引
    if use_cache:
        image_index = load_index('image.index')
        if image_index is not None:
            # 加载对应的ID列表
            cached_embeddings, cached_ids = load_embedding_cache('image')
            if cached_ids is not None:
                image_ids = cached_ids
                print(f"图像搜索索引已从缓存加载，包含 {len(image_ids)} 张图片")
                return
    
    # 尝试加载embedding缓存
    if use_cache:
        cached_embeddings, cached_ids = load_embedding_cache('image')
        if cached_embeddings is not None:
            print("使用缓存的图像embedding...")
            image_ids = cached_ids
            # 重建FAISS索引
            dimension = cached_embeddings.shape[1]
            image_index = faiss.IndexFlatL2(dimension)
            image_index.add(cached_embeddings)
            # 保存索引到文件
            save_index(image_index, 'image.index')
            print(f"图像搜索索引已建立，包含 {len(image_ids)} 张图片")
            return
    
    # 如果没有缓存，从本地文件重新生成embedding
    print("正在生成图像embedding...")
    image_paths = get_all_image_paths()
    
    if not image_paths:
        print("警告：未找到任何图片文件")
        image_ids = []
        image_index = faiss.IndexFlatL2(512)  # CLIP ViT-B/32输出维度为512
        return
    
    image_ids = []
    embeddings = []
    
    for post_id, image_path in image_paths:
        try:
            # 加载并预处理图片
            image = Image.open(image_path).convert("RGB")
            image_input = image_preprocess(image).unsqueeze(0).to(device)
            
            # 生成embedding
            with torch.no_grad():
                embedding = image_model.encode_image(image_input)
            
            # 转换为numpy数组并归一化
            embedding_np = embedding.cpu().numpy().astype('float32')
            faiss.normalize_L2(embedding_np)
            
            embeddings.append(embedding_np[0])
            image_ids.append(post_id)
            
        except Exception as e:
            print(f"处理图片 {image_path} 时出错: {e}")
    
    if embeddings:
        embeddings = np.array(embeddings)
        # 保存到缓存
        save_embedding_cache('image', embeddings, image_ids)
        
        # 建立FAISS索引
        dimension = embeddings.shape[1]
        image_index = faiss.IndexFlatL2(dimension)
        image_index.add(embeddings)
        
        # 保存索引到文件
        save_index(image_index, 'image.index')
    
    print(f"图像搜索索引已建立，包含 {len(image_ids)} 张图片")

def build_image_index_from_local():
    """
    从本地图片文件构建图像搜索索引（备用函数）
    
    返回: 构建结果信息
    """
    global image_model, image_preprocess, image_index, image_ids, device
    
    if image_model is None:
        # 确定设备（优先使用GPU）
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        # 加载CLIP模型
        print("正在加载CLIP模型...")
        image_model, image_preprocess = clip.load("ViT-B/32", device=device)
    
    # 获取本地图片路径
    image_paths = get_all_image_paths()
    
    if not image_paths:
        return {"success": False, "message": "未找到任何图片文件"}
    
    image_ids = []
    embeddings = []
    success_count = 0
    fail_count = 0
    
    for post_id, image_path in image_paths:
        try:
            # 加载并预处理图片
            image = Image.open(image_path).convert("RGB")
            image_input = image_preprocess(image).unsqueeze(0).to(device)
            
            # 生成embedding
            with torch.no_grad():
                embedding = image_model.encode_image(image_input)
            
            # 转换为numpy数组并归一化
            embedding_np = embedding.cpu().numpy().astype('float32')
            faiss.normalize_L2(embedding_np)
            
            embeddings.append(embedding_np[0])
            image_ids.append(post_id)
            success_count += 1
            
        except Exception as e:
            print(f"处理图片 {image_path} 时出错: {e}")
            fail_count += 1
    
    if embeddings:
        embeddings = np.array(embeddings)
        # 保存到缓存
        save_embedding_cache('image', embeddings, image_ids)
        
        # 建立FAISS索引
        dimension = embeddings.shape[1]
        image_index = faiss.IndexFlatL2(dimension)
        image_index.add(embeddings)
        
        # 保存索引到文件
        save_index(image_index, 'image.index')
    
    result = {
        "success": True,
        "message": f"图像索引构建完成",
        "success_count": success_count,
        "fail_count": fail_count,
        "total_count": len(image_ids)
    }
    print(f"图像搜索索引已从本地文件构建，成功 {success_count} 张，失败 {fail_count} 张")
    return result

def image_search(image_path: str, top_k: int = 5) -> list:
    """
    执行图像搜索
    
    参数:
        image_path - 输入图片的路径（本地文件路径或临时文件路径）
        top_k - 返回前k个结果，默认为5
    
    返回: 图片对应的帖子ID列表，按相似度排序，包含post_id和similarity字段
    """
    if image_model is None or image_index is None:
        raise RuntimeError("图像搜索系统尚未初始化，请先调用 init_image_search()")
    
    try:
        # 加载并预处理输入图片
        image = Image.open(image_path).convert("RGB")
        image_input = image_preprocess(image).unsqueeze(0).to(device)
        
        # 生成查询向量
        with torch.no_grad():
            query_embedding = image_model.encode_image(image_input)
        
        # 转换为numpy数组并归一化
        query_embedding_np = query_embedding.cpu().numpy().astype('float32')
        faiss.normalize_L2(query_embedding_np)
        
        # 在FAISS索引中搜索
        distances, indices = image_index.search(query_embedding_np, top_k)
        
        # 获取匹配的帖子ID
        results = []
        for i in range(len(indices[0])):
            if indices[0][i] != -1:  # -1表示没有匹配
                post_id = image_ids[indices[0][i]]
                distance = distances[0][i]
                results.append({
                    'post_id': post_id,
                    'similarity': float(1 - distance / 2)  # 归一化相似度
                })
        
        return results
    
    except Exception as e:
        print(f"图像搜索出错: {e}")
        return []

# 测试函数
if __name__ == '__main__':
    init_image_search()
    # 假设有测试图片
    test_image = os.path.join(os.path.dirname(__file__), 'data', 'images', '1.jpg')
    if os.path.exists(test_image):
        results = image_search(test_image)
        print(f"图像搜索结果:")
        for res in results:
            print(f"  帖子ID: {res['post_id']}, 相似度: {res['similarity']:.4f}")
    else:
        print(f"测试图片不存在: {test_image}")
