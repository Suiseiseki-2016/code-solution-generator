#!/usr/bin/env python3
# 自动生成的训练脚本 - 包含命令行参数传入的配置

import os
import sys
import gc
import torch

# 确保当前目录在Python路径中
current_dir = os.path.abspath(os.path.dirname(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
    print(f"已添加 {current_dir} 到Python路径")

# 清理内存
gc.collect()
torch.cuda.empty_cache()

# 检查环境变量
print(f"PYTORCH_ALLOC_CONF = {os.environ.get('PYTORCH_ALLOC_CONF', '未设置')}")
print(f"TORCH_DTYPE = {os.environ.get('TORCH_DTYPE', '未设置')}")

# 配置参数
max_samples = 50
batch_size = 4
num_episodes = 50

print(f"\n训练配置:")
print(f"- 最大样本数: {max_samples}")
print(f"- 批处理大小: {batch_size}")
print(f"- 训练轮数: {num_episodes}\n")

# 选择合适的训练器
if "simple" == "simple":
    from src.simple_ppo_trainer import SimplePPOTrainer
    from src.dataset_loader import HFDataset
    
    # 加载有限样本
    dataset = HFDataset.from_directory(
        directory="./dataset",
        workspace_root="./",
        strict=False,
        max_samples=max_samples
    )
    print(f"加载数据集，包含 {len(dataset)} 个样本")
    
    # 创建训练器
    trainer = SimplePPOTrainer(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        learning_rate=1e-5,
        gradient_accumulation_steps=4
    )
    
    # 开始训练
    stats = trainer.train(dataset, num_episodes=num_episodes, save_dir="./ppo_output")

elif "simple" == "generic":
    from src.generic_ppo_trainer import GenericPPOTrainer
    from src.generic_ppo_trainer import CodeGenerationDataset, CodeGenerationReward
    from src.dataset_loader import HFDataset
    
    # 加载数据集
    base_dataset = HFDataset.from_directory(
        directory="./dataset",
        workspace_root="./", 
        strict=False,
        max_samples=max_samples
    )
    
    # 创建数据集适配器和奖励函数
    dataset = CodeGenerationDataset(base_dataset)
    reward_function = CodeGenerationReward()
    
    # 创建训练器
    trainer = GenericPPOTrainer(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        learning_rate=1e-5,
        gradient_accumulation_steps=4
    )
    
    # 开始训练
    stats = trainer.train(
        dataset=dataset,
        reward_function=reward_function,
        num_episodes=num_episodes,
        batch_size=batch_size,
        save_dir="./generic_ppo_output"
    )
else:
    print(f"错误: 未知的训练器类型 {trainer_type}")
    sys.exit(1)

print("\n训练完成!")
