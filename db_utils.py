"""
数据库工具模块

提供数据读取、embedding缓存、FAISS索引持久化等功能

主要功能：
- 加载posts.json帖子数据
- 获取帖子详情
- 获取图片文件路径
- 保存和加载embedding缓存（pickle格式）
- 保存和加载FAISS索引
"""

import json
import os
import pickle
import faiss

# 数据目录路径
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
POSTS_FILE = os.path.join(DATA_DIR, 'posts.json')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
CACHE_DIR = os.path.join(os.path.dirname(__file__), 'cache')

# 确保缓存目录存在
os.makedirs(CACHE_DIR, exist_ok=True)

def load_posts() -> list:
    """
    从posts.json文件加载帖子数据
    
    返回: 帖子列表，每个帖子包含id, title, description字段
    """
    try:
        with open(POSTS_FILE, 'r', encoding='utf-8') as f:
            posts = json.load(f)
        return posts
    except FileNotFoundError:
        print(f"错误：未找到文件 {POSTS_FILE}")
        return []
    except json.JSONDecodeError:
        print(f"错误：{POSTS_FILE} 不是有效的JSON文件")
        return []

def get_post_by_id(post_id: int) -> dict or None:
    """
    根据帖子ID获取帖子详情
    
    参数: post_id - 帖子ID
    返回: 帖子字典，如果未找到返回None
    """
    posts = load_posts()
    for post in posts:
        if post['id'] == post_id:
            return post
    return None

def get_all_image_paths() -> list:
    """
    获取所有图片文件路径
    
    返回: 图片路径列表，格式为 [(post_id, image_path), ...]
    """
    image_paths = []
    if not os.path.exists(IMAGES_DIR):
        return image_paths
    
    for filename in os.listdir(IMAGES_DIR):
        # 提取帖子ID（假设文件名格式为 1.jpg, 2.png 等）
        name, ext = os.path.splitext(filename)
        if name.isdigit() and ext.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.webp']:
            post_id = int(name)
            full_path = os.path.join(IMAGES_DIR, filename)
            image_paths.append((post_id, full_path))
    
    return image_paths

def save_embedding_cache(cache_key: str, embeddings, ids: list):
    """
    保存embedding缓存到文件
    
    参数:
        cache_key - 缓存名称标识
        embeddings - 向量数组
        ids - 对应的ID列表
    """
    cache_data = {
        'embeddings': embeddings,
        'ids': ids
    }
    cache_file = os.path.join(CACHE_DIR, f'{cache_key}.pkl')
    with open(cache_file, 'wb') as f:
        pickle.dump(cache_data, f)

def load_embedding_cache(cache_key: str) -> tuple:
    """
    从文件加载embedding缓存
    
    参数: cache_key - 缓存名称标识
    返回: (embeddings, ids) 如果缓存存在，否则返回 (None, None)
    """
    cache_file = os.path.join(CACHE_DIR, f'{cache_key}.pkl')
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
        return cache_data['embeddings'], cache_data['ids']
    return None, None

def save_index(index, filepath: str):
    """
    保存FAISS索引到文件
    
    参数:
        index - FAISS索引对象
        filepath - 保存路径（相对路径，会自动添加cache目录前缀）
    """
    full_path = os.path.join(CACHE_DIR, filepath)
    faiss.write_index(index, full_path)
    print(f"FAISS索引已保存到: {full_path}")

def load_index(filepath: str):
    """
    从文件加载FAISS索引
    
    参数: filepath - 索引文件路径（相对路径，会自动添加cache目录前缀）
    返回: FAISS索引对象，如果文件不存在返回None
    """
    full_path = os.path.join(CACHE_DIR, filepath)
    if os.path.exists(full_path):
        index = faiss.read_index(full_path)
        print(f"FAISS索引已从 {full_path} 加载")
        return index
    return None

def clear_cache():
    """
    清除所有缓存文件
    """
    for filename in os.listdir(CACHE_DIR):
        filepath = os.path.join(CACHE_DIR, filename)
        if os.path.isfile(filepath):
            os.remove(filepath)
    print("缓存已清除")
