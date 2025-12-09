"""
Code Generator - 编程竞赛解决方案生成器 v2.0

基于SimplePPOTrainer的轻量级PPO训练系统
"""

__version__ = "2.0.0"

# 核心训练模块
from .simple_ppo_trainer import SimplePPOTrainer

# 数据处理模块
from .dataset_loader import HFDataset

# 评测模块
from .problem_judge import (
    problem_judge,
    calculate_reward,
    detailed_judge,
    save_evaluation_result,
)

# 测试数据生成模块
from .data_generator import (
    generate_data,
    generate_input,
    generate_output,
    save_code_to_file,
)

# C++编译模块
from .cpp_compiler import compile_cpp

# 日志模块
from .logger_config import (
    get_project_loggers,
    ModelGenerationLogger,
)

__all__ = [
    # 核心类
    "SimplePPOTrainer",
    "HFDataset",
    "ModelGenerationLogger",
    
    # 判题函数
    "problem_judge",
    "calculate_reward",
    "detailed_judge",
    "save_evaluation_result",
    
    # 数据生成函数
    "generate_data",
    "generate_input",
    "generate_output",
    "save_code_to_file",
    
    # 编译函数
    "compile_cpp",
    
    # 日志函数
    "get_project_loggers",
]
