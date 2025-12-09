#!/usr/bin/env python3
"""
通用PPO训练器启动脚本 - 解决模块导入问题
"""

import os
import sys

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 现在可以正确导入src模块
from src.generic_ppo_trainer import main

if __name__ == "__main__":
    print("开始训练通用PPO模型 - 已修复模块导入路径")
    # 运行训练主函数
    main()
