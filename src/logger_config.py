"""
日志配置模块 - 统一管理项目的日志记录

功能描述：
- 提供统一的日志配置
- 支持文件和控制台双重输出
- 支持不同级别的日志记录
- 针对模型生成内容提供专门的记录功能
- 支持日志轮转和文件大小限制

使用方法：
    from logger_config import setup_logger, get_logger
    
    # 设置主日志
    logger = setup_logger("main", "logs/main.log")
    
    # 获取模型生成专用日志
    model_logger = get_logger("model_generation")
"""

import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console_output: bool = True,
    file_output: bool = True,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径，如果为None则使用默认路径
        level: 日志级别
        console_output: 是否输出到控制台
        file_output: 是否输出到文件
        max_file_size: 最大文件大小（字节）
        backup_count: 备份文件数量
    
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    # 创建日志目录
    if log_file and file_output:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
    elif file_output:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        log_file = str(log_dir / f"{name}.log")
    
    # 创建或获取日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台输出
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件输出
    if file_output and log_file:
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    获取已配置的日志记录器
    
    Args:
        name: 日志记录器名称
    
    Returns:
        logging.Logger: 日志记录器
    """
    return logging.getLogger(name)


class ModelGenerationLogger:
    """模型生成内容专用日志记录器"""
    
    def __init__(self, log_dir: str = "logs/model_generation"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 主日志记录器
        self.logger = setup_logger(
            "model_generation",
            str(self.log_dir / "generation.log"),
            level=logging.INFO
        )
        
        # 生成内容专用日志记录器
        self.content_logger = setup_logger(
            "generated_content",
            str(self.log_dir / "content.log"),
            level=logging.INFO,
            console_output=False  # 只记录到文件
        )
        
        # 奖励日志记录器
        self.reward_logger = setup_logger(
            "rewards",
            str(self.log_dir / "rewards.log"),
            level=logging.INFO,
            console_output=False
        )
        
        # 错误日志记录器
        self.error_logger = setup_logger(
            "model_errors",
            str(self.log_dir / "errors.log"),
            level=logging.ERROR,
            console_output=False
        )
    
    def log_generation_request(self, problem_id: str, prompt: str, metadata: dict = None):
        """记录生成请求"""
        self.logger.info(f"生成请求 - Problem ID: {problem_id}")
        
        # 记录详细信息到内容日志
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "generation_request",
            "problem_id": problem_id,
            "prompt_length": len(prompt),
            "metadata": metadata or {}
        }
        self.content_logger.info(json.dumps(log_entry, ensure_ascii=False))
        
        # 可选：记录完整提示词（如果不太大的话）
        if len(prompt) < 5000:
            prompt_file = self.log_dir / f"prompts" / f"{problem_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            with open(prompt_file, 'w', encoding='utf-8') as f:
                f.write(f"Problem ID: {problem_id}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write("=" * 50 + "\n")
                f.write(prompt)
    
    def log_generated_response(self, problem_id: str, response: str, metadata: dict = None):
        """记录生成的响应"""
        self.logger.info(f"生成响应 - Problem ID: {problem_id}, Length: {len(response)}")
        
        # 记录详细信息
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "generation_response",
            "problem_id": problem_id,
            "response_length": len(response),
            "metadata": metadata or {}
        }
        self.content_logger.info(json.dumps(log_entry, ensure_ascii=False))
        
        # 保存完整响应
        response_file = self.log_dir / f"responses" / f"{problem_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        response_file.parent.mkdir(parents=True, exist_ok=True)
        with open(response_file, 'w', encoding='utf-8') as f:
            f.write(f"Problem ID: {problem_id}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write("=" * 50 + "\n")
            f.write(response)
    
    def log_reward_calculation(self, problem_id: str, reward: float, components: dict, metadata: dict = None):
        """记录奖励计算结果"""
        self.reward_logger.info(f"Problem ID: {problem_id}, Total Reward: {reward:.4f}")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "problem_id": problem_id,
            "total_reward": reward,
            "reward_components": components,
            "metadata": metadata or {}
        }
        self.reward_logger.info(json.dumps(log_entry, ensure_ascii=False))
    
    def log_evaluation_result(self, problem_id: str, result: str, details: dict = None):
        """记录评测结果"""
        self.logger.info(f"评测结果 - Problem ID: {problem_id}, Result: {result}")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "evaluation_result",
            "problem_id": problem_id,
            "result": result,
            "details": details or {}
        }
        self.content_logger.info(json.dumps(log_entry, ensure_ascii=False))
    
    def log_error(self, error_type: str, problem_id: str, error_message: str, metadata: dict = None):
        """记录错误"""
        self.error_logger.error(f"{error_type} - Problem ID: {problem_id} - {error_message}")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "problem_id": problem_id,
            "error_message": error_message,
            "metadata": metadata or {}
        }
        self.error_logger.error(json.dumps(log_entry, ensure_ascii=False))
    
    def log_test_case_details(self, problem_id: str, test_details: dict):
        """记录测试用例详细信息"""
        self.logger.info(f"测试用例详情 - Problem ID: {problem_id}, 通过: {test_details.get('passed_tests', 0)}/{test_details.get('total_tests', 0)}")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "test_case_details",
            "problem_id": problem_id,
            "total_tests": test_details.get("total_tests", 0),
            "passed_tests": test_details.get("passed_tests", 0),
            "success_rate": test_details.get("success_rate", 0),
            "test_results": test_details.get("test_results", [])
        }
        self.content_logger.info(json.dumps(log_entry, ensure_ascii=False))
    
    def log_training_step(self, epoch: int, batch_idx: int, stats: dict):
        """记录训练步骤"""
        self.logger.info(f"训练步骤 - Epoch: {epoch}, Batch: {batch_idx}")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": "training_step",
            "epoch": epoch,
            "batch_idx": batch_idx,
            "stats": stats
        }
        self.content_logger.info(json.dumps(log_entry, ensure_ascii=False))


# 预配置的日志记录器实例
def init_project_loggers():
    """初始化项目中所有的日志记录器"""
    
    # 主日志记录器
    main_logger = setup_logger(
        "main",
        "logs/main.log",
        level=logging.INFO
    )
    
    # 训练日志记录器
    training_logger = setup_logger(
        "training",
        "logs/training.log",
        level=logging.INFO
    )
    
    # 判题日志记录器
    judge_logger = setup_logger(
        "judge",
        "logs/judge.log",
        level=logging.INFO
    )
    
    # 数据处理日志记录器
    data_logger = setup_logger(
        "data",
        "logs/data.log",
        level=logging.INFO
    )
    
    # 模型生成专用日志记录器
    model_gen_logger = ModelGenerationLogger()
    
    return {
        "main": main_logger,
        "training": training_logger,
        "judge": judge_logger,
        "data": data_logger,
        "model_generation": model_gen_logger
    }


# 全局日志记录器实例
_loggers = None


def get_project_loggers():
    """获取项目日志记录器（单例模式）"""
    global _loggers
    if _loggers is None:
        _loggers = init_project_loggers()
    return _loggers


def log_model_generation(problem_id: str, prompt: str, response: str, 
                       reward: float = None, components: dict = None, 
                       result: str = None, metadata: dict = None):
    """
    便捷函数：记录完整的模型生成过程
    
    Args:
        problem_id: 问题ID
        prompt: 输入提示
        response: 模型响应
        reward: 奖励值（可选）
        components: 奖励分量（可选）
        result: 评测结果（可选）
        metadata: 额外元数据（可选）
    """
    model_logger = get_project_loggers()["model_generation"]
    
    # 记录请求
    model_logger.log_generation_request(problem_id, prompt, metadata)
    
    # 记录响应
    model_logger.log_generated_response(problem_id, response, metadata)
    
    # 记录奖励（如果有）
    if reward is not None:
        model_logger.log_reward_calculation(problem_id, reward, components or {}, metadata)
    
    # 记录评测结果（如果有）
    if result is not None:
        model_logger.log_evaluation_result(problem_id, result, metadata)


if __name__ == "__main__":
    # 测试日志配置
    print("测试日志配置...")
    
    # 初始化日志记录器
    loggers = init_project_loggers()
    
    # 测试各种日志记录
    loggers["main"].info("主程序启动")
    loggers["training"].info("开始训练模型")
    loggers["judge"].info("开始判题")
    loggers["data"].info("开始处理数据")
    
    # 测试模型生成日志
    model_logger = loggers["model_generation"]
    model_logger.log_generation_request("test_001", "解决这个数学问题", {"difficulty": "easy"})
    model_logger.log_generated_response("test_001", "答案是42", {"model": "qwen2.5-7b"})
    model_logger.log_reward_calculation("test_001", 0.85, {"correctness": 1.0, "time": 0.1, "length": 0.05})
    model_logger.log_evaluation_result("test_001", "Right", {"test_cases_passed": 5})
    
    # 测试便捷函数
    log_model_generation(
        problem_id="test_002",
        prompt="编写一个排序算法",
        response="```cpp\n#include <algorithm>\n// 快速排序实现\n```",
        reward=0.92,
        components={"correctness": 1.0, "time": 0.15, "length": 0.12},
        result="Right"
    )
    
    print("日志测试完成！请检查 logs/ 目录下的日志文件。")