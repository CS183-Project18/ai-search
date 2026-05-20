"""
AI高级搜索系统 - FastAPI主程序

提供语义搜索和图像搜索的RESTful API服务

主要功能：
- POST /build_index - 构建文本索引接口（接收后端传来的数据）
- GET /semantic_search - 语义搜索接口（返回帖子ID列表）
- POST /image_search - 图像搜索接口（返回帖子ID列表）
- GET /health - 健康检查接口

技术栈：
- FastAPI 框架
- sentence-transformers 文本向量模型
- CLIP 图像向量模型
- FAISS 向量检索
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from functools import lru_cache
import os
import tempfile
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(title="AI高级搜索系统", description="支持语义搜索和图像搜索的API服务")

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量：搜索模块（将在startup事件中初始化）
semantic_search_func = None
image_search_func = None
build_semantic_index_func = None

# 允许的图片格式
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp'}
# 最大图片大小（10MB）
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# 数据模型定义
class PostItem(BaseModel):
    """帖子数据模型"""
    id: int = Field(..., description="帖子ID")
    title: str = Field(..., description="帖子标题")
    description: str = Field(..., description="帖子描述")

class BuildIndexRequest(BaseModel):
    """构建索引请求模型"""
    posts: list[PostItem] = Field(..., description="帖子列表")

def success_response(data=None, message: str = "success") -> dict:
    """
    统一成功响应格式
    
    参数:
        data - 返回的数据
        message - 提示信息
    
    返回: {"code": 200, "data": ..., "message": "..."}
    """
    return {
        "code": 200,
        "data": data,
        "message": message
    }

def error_response(code: int, message: str) -> dict:
    """
    统一错误响应格式
    
    参数:
        code - 错误码
        message - 错误描述
    
    返回: {"code": code, "data": null, "message": "..."}
    """
    return {
        "code": code,
        "data": None,
        "message": message
    }

def validate_top_k(top_k: int) -> bool:
    """
    校验top_k参数是否在有效范围内（1-20）
    
    参数: top_k - 返回结果数量
    
    返回: True表示有效，False表示无效
    """
    return 1 <= top_k <= 20

@app.on_event("startup")
async def startup_event():
    """
    服务启动事件：加载模型
    
    在服务启动时一次性加载文本模型和图像模型
    - 文本索引：等待 /build_index 接口传入数据构建
    - 图像索引：从本地 data/images/ 文件夹构建
    """
    global semantic_search_func, image_search_func, build_semantic_index_func
    
    logger.info("服务启动中，开始加载模型...")
    
    # 导入搜索模块
    from semantic import semantic_search, build_semantic_index
    from image_search import image_search, init_image_search
    
    # 将函数引用保存到全局变量
    semantic_search_func = semantic_search
    image_search_func = image_search
    build_semantic_index_func = build_semantic_index
    
    # 初始化图像搜索（从本地文件构建索引）
    logger.info("开始初始化图像搜索（从本地文件构建索引）...")
    try:
        init_image_search()
        logger.info("✅ 图像搜索初始化完成")
    except Exception as e:
        logger.warning(f"⚠️ 图像搜索初始化失败: {str(e)}")
    
    logger.info("✅ 服务就绪，请先调用 /build_index 构建文本索引")

@app.post("/build_index", tags=["索引管理"])
async def api_build_index(request: BuildIndexRequest):
    """
    构建文本索引接口
    
    接收后端传来的帖子数据，构建文本向量索引
    
    请求体:
    {
        "posts": [
            {"id": 1, "title": "帖子标题", "description": "帖子描述"}
        ]
    }
    
    返回: 构建结果
    """
    posts = request.posts
    
    # 参数校验
    if not posts:
        logger.warning(f"[构建索引] 参数校验失败：帖子数据为空")
        return error_response(400, "帖子数据不能为空")
    
    # 转换为字典格式
    posts_dict = [{"id": p.id, "title": p.title, "description": p.description} for p in posts]
    
    logger.info(f"[构建索引] 开始构建文本索引，帖子数量: {len(posts)}")
    
    try:
        # 构建语义索引
        semantic_result = build_semantic_index_func(posts_dict)
        
        if not semantic_result.get("success", False):
            logger.error(f"[构建索引] 语义索引构建失败: {semantic_result.get('message', '未知错误')}")
            return error_response(400, semantic_result.get('message', '构建失败'))
        
        logger.info(f"[构建索引] 完成，成功构建 {semantic_result.get('count', 0)} 条文本索引")
        
        return success_response(semantic_result, "文本索引构建完成")
    
    except Exception as e:
        logger.error(f"[构建索引] 执行失败: {str(e)}")
        return error_response(500, f"构建索引失败: {str(e)}")

# 使用lru_cache装饰的函数，用于实际的缓存
@lru_cache(maxsize=128)
def cached_semantic_search(query: str, top_k: int) -> list:
    """
    带LRU缓存的语义搜索核心函数
    """
    results = semantic_search_func(query, top_k=top_k)
    return results

@app.get("/semantic_search", tags=["语义搜索"])
def api_semantic_search(q: str, top_k: int = 5):
    """
    语义搜索接口
    
    参数:
        q - 用户查询文本（必填）
        top_k - 返回结果数量，范围1-20，默认为5
    
    返回: JSON格式的帖子ID列表，按相似度排序
    """
    # 参数校验
    if not q or not q.strip():
        logger.warning(f"[语义搜索] 参数校验失败：查询字符串为空")
        return error_response(400, "查询参数q不能为空")
    
    if not validate_top_k(top_k):
        logger.warning(f"[语义搜索] 参数校验失败：top_k={top_k} 超出范围")
        return error_response(400, "top_k参数必须在1-20之间")
    
    try:
        # 获取缓存信息
        cache_info_before = cached_semantic_search.cache_info()
        hits_before = cache_info_before.hits
        
        # 执行搜索（使用缓存）
        results = cached_semantic_search(q, top_k)
        
        # 检查是否命中缓存
        cache_info_after = cached_semantic_search.cache_info()
        hits_after = cache_info_after.hits
        is_cached = (hits_after > hits_before)
        
        # 提取帖子ID列表（只返回ID）
        post_ids = [res['post_id'] for res in results]
        
        # 记录日志
        logger.info(f"[语义搜索] 查询:'{q}' → 返回{len(post_ids)}条结果{'(缓存命中)' if is_cached else ''}")
        
        # 返回结果，包含缓存命中标识
        return success_response({
            'query': q,
            'post_ids': post_ids,
            'cached': is_cached
        })
    
    except RuntimeError as e:
        logger.error(f"[语义搜索] 索引未初始化: {str(e)}")
        return error_response(500, "索引未初始化，请先调用 /build_index 构建索引")
    except Exception as e:
        logger.error(f"[语义搜索] 执行失败: {str(e)}")
        return error_response(500, f"搜索失败: {str(e)}")

@app.post("/image_search", tags=["图像搜索"])
async def api_image_search(file: UploadFile = File(...), top_k: int = 5):
    """
    图像搜索接口
    
    参数:
        file - 上传的图片文件（支持jpg、jpeg、png、webp格式，最大10MB）
        top_k - 返回结果数量，范围1-20，默认为5
    
    返回: JSON格式的相似图片对应的帖子ID列表
    """
    # 参数校验
    if not validate_top_k(top_k):
        logger.warning(f"[图像搜索] 参数校验失败：top_k={top_k} 超出范围")
        return error_response(400, "top_k参数必须在1-20之间")
    
    # 验证文件类型
    filename = file.filename
    if not filename:
        logger.warning(f"[图像搜索] 参数校验失败：文件名为空")
        return error_response(400, "请提供有效的图片文件")
    
    file_extension = filename.split('.')[-1].lower() if '.' in filename else ''
    if file_extension not in ALLOWED_EXTENSIONS:
        logger.warning(f"[图像搜索] 参数校验失败：文件格式{file_extension}不支持")
        return error_response(400, f"只支持{', '.join(ALLOWED_EXTENSIONS).upper()}格式的图片")
    
    # 验证文件大小
    content = await file.read()
    file_size = len(content)
    if file_size > MAX_FILE_SIZE:
        logger.warning(f"[图像搜索] 参数校验失败：文件大小{file_size}超过10MB限制")
        return error_response(400, "图片大小不能超过10MB")
    
    try:
        # 将上传的文件保存到临时文件
        with tempfile.NamedTemporaryFile(suffix=f'.{file_extension}', delete=False) as temp_file:
            temp_path = temp_file.name
            temp_file.write(content)
        
        # 执行图像搜索
        results = image_search_func(temp_path, top_k=top_k)
        
        # 清理临时文件
        os.unlink(temp_path)
        
        # 提取帖子ID列表（只返回ID）
        post_ids = [res['post_id'] for res in results]
        
        # 记录日志
        logger.info(f"[图像搜索] 上传文件:{filename}, 大小:{file_size}bytes → 返回{len(post_ids)}条结果")
        
        return success_response({
            'post_ids': post_ids
        })
    
    except RuntimeError as e:
        logger.error(f"[图像搜索] 索引未初始化: {str(e)}")
        return error_response(500, "图像索引未初始化，请检查 data/images/ 文件夹是否有图片")
    except Exception as e:
        logger.error(f"[图像搜索] 执行失败: {str(e)}")
        return error_response(500, f"搜索失败: {str(e)}")

@app.get("/health", tags=["健康检查"])
def health_check():
    """
    健康检查接口
    
    返回服务状态
    """
    return success_response({
        "status": "healthy",
        "service": "AI Search API",
        "timestamp": datetime.now().isoformat()
    })

# ============ 以下是测试用代码（保留但注释掉）============
# @app.get("/init_with_local_data", tags=["测试"])
# def init_with_local_data():
#     """
#     使用本地文件初始化索引（仅供测试用）
#     """
#     from semantic import init_semantic_search
#     from image_search import init_image_search
    
#     logger.info("使用本地文件初始化索引...")
    
#     init_semantic_search()
#     init_image_search()
    
#     logger.info("✅ 使用本地文件初始化完成")
#     return success_response(message="使用本地文件初始化完成")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
