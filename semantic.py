"""
语义搜索模块

提供基于sentence-transformers的文本语义搜索功能

主要功能：
- 加载sentence-transformers预训练模型
- 构建和持久化FAISS索引
- 执行语义搜索
"""

import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from db_utils import load_posts, save_embedding_cache, load_embedding_cache, save_index, load_index

# 全局变量：语义搜索模型和FAISS索引
semantic_model = None
semantic_index = None
semantic_ids = None

# 存储帖子数据（从外部传入）
posts_data = []

def init_semantic_search(use_cache: bool = True):
    """
    初始化语义搜索系统（使用本地文件，用于测试）
    
    加载sentence-transformers模型并建立FAISS索引
    优先从缓存加载索引，不存在则重建并保存
    
    参数: use_cache - 是否使用缓存的embedding和索引
    """
    global semantic_model, semantic_index, semantic_ids, posts_data
    
    # 加载预训练模型
    print("正在加载语义搜索模型...")
    semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # 尝试加载FAISS索引
    if use_cache:
        semantic_index = load_index('semantic.index')
        if semantic_index is not None:
            # 加载对应的ID列表
            cached_embeddings, cached_ids = load_embedding_cache('semantic')
            if cached_ids is not None:
                semantic_ids = cached_ids
                print(f"语义搜索索引已从缓存加载，包含 {len(semantic_ids)} 个文档")
                # 同时加载帖子数据
                posts_data = load_posts()
                return
    
    # 尝试加载embedding缓存
    if use_cache:
        cached_embeddings, cached_ids = load_embedding_cache('semantic')
        if cached_embeddings is not None:
            print("使用缓存的文本embedding...")
            semantic_ids = cached_ids
            # 重建FAISS索引
            dimension = cached_embeddings.shape[1]
            semantic_index = faiss.IndexFlatL2(dimension)
            semantic_index.add(cached_embeddings)
            # 保存索引到文件
            save_index(semantic_index, 'semantic.index')
            # 加载帖子数据
            posts_data = load_posts()
            print(f"语义搜索索引已建立，包含 {len(semantic_ids)} 个文档")
            return
    
    # 如果没有缓存，重新生成embedding（使用本地文件）
    print("正在生成文本embedding...")
    posts_data = load_posts()
    
    if not posts_data:
        print("警告：未找到帖子数据，语义搜索索引未建立")
        semantic_ids = []
        semantic_index = None
        return
    
    # 合并标题和描述作为文本内容
    texts = [f"{post['title']} {post['description']}" for post in posts_data]
    semantic_ids = [post['id'] for post in posts_data]
    
    # 生成embedding
    embeddings = semantic_model.encode(texts)
    
    # 保存到缓存
    save_embedding_cache('semantic', embeddings, semantic_ids)
    
    # 建立FAISS索引
    dimension = embeddings.shape[1]
    semantic_index = faiss.IndexFlatL2(dimension)
    semantic_index.add(embeddings)
    
    # 保存索引到文件
    save_index(semantic_index, 'semantic.index')
    
    print(f"语义搜索索引已建立，包含 {len(semantic_ids)} 个文档")

def build_semantic_index(posts: list):
    """
    从传入的数据构建语义搜索索引
    
    参数: posts - 帖子列表，每个帖子包含 id, title, description
    返回: 构建结果信息
    """
    global semantic_model, semantic_index, semantic_ids, posts_data
    
    if semantic_model is None:
        print("正在加载语义搜索模型...")
        semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    if not posts:
        return {"success": False, "message": "帖子数据为空"}
    
    posts_data = posts
    
    # 合并标题和描述作为文本内容
    texts = [f"{post['title']} {post['description']}" for post in posts]
    semantic_ids = [post['id'] for post in posts]
    
    # 生成embedding
    print("正在生成文本embedding...")
    embeddings = semantic_model.encode(texts)
    
    # 保存到缓存
    save_embedding_cache('semantic', embeddings, semantic_ids)
    
    # 建立FAISS索引
    dimension = embeddings.shape[1]
    semantic_index = faiss.IndexFlatL2(dimension)
    semantic_index.add(embeddings)
    
    # 保存索引到文件
    save_index(semantic_index, 'semantic.index')
    
    result = {
        "success": True,
        "message": f"语义索引构建完成",
        "count": len(semantic_ids)
    }
    print(f"语义搜索索引已从传入数据构建，包含 {len(semantic_ids)} 个文档")
    return result

def semantic_search(query: str, top_k: int = 5) -> list:
    """
    执行语义搜索
    
    参数:
        query - 用户查询文本
        top_k - 返回前k个结果，默认为5
    
    返回: 帖子ID列表，按相似度排序，包含post_id和similarity字段
    """
    if semantic_model is None or semantic_index is None:
        raise RuntimeError("语义搜索系统尚未初始化，请先调用 init_semantic_search() 或 build_semantic_index()")
    
    # 生成查询向量
    query_embedding = semantic_model.encode([query])
    
    # 在FAISS索引中搜索
    distances, indices = semantic_index.search(query_embedding, top_k)
    
    # 获取匹配的帖子ID
    results = []
    for i in range(len(indices[0])):
        if indices[0][i] != -1:  # -1表示没有匹配
            post_id = semantic_ids[indices[0][i]]
            distance = distances[0][i]
            results.append({
                'post_id': post_id,
                'similarity': float(1 - distance / 2)  # 归一化相似度（L2距离转相似度）
            })
    
    return results

# 测试函数
if __name__ == '__main__':
    # 使用本地文件测试
    init_semantic_search()
    query = "适合送长辈的健康礼物"
    results = semantic_search(query)
    print(f"搜索结果 '{query}':")
    for res in results:
        print(f"  帖子ID: {res['post_id']}, 相似度: {res['similarity']:.4f}")
