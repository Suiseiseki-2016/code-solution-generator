#!/bin/bash
# 一键启动训练脚本 - 设置环境变量并启动PPO训练
# 包含内存管理选项以避免OOM错误

echo "===== 一键启动PPO训练 ====="

# 显示使用方法
usage() {
  echo "用法: $0 [simple|generic] [选项]"
  echo "  simple: 启动简单PPO训练器"
  echo "  generic: 启动通用PPO训练器"
  echo "选项:"
  echo "  --samples N   : 限制加载的样本数量 (默认: 50)"
  echo "  --memory SIZE : 设置GPU内存分配配置 (默认: 512MB)"
  echo "  --float32     : 使用float32精度 (默认启用)"
  echo "  --float16     : 使用float16精度 (内存消耗更少但可能有梯度问题)"
  echo "  --batch N     : 设置批处理大小 (默认: 4)"
  echo "  --episodes N  : 设置训练轮数 (默认: 50)"
  echo "  --help        : 显示此帮助信息"
  exit 1
}

# 检查是否需要显示帮助
if [ "$#" -lt 1 ] || [ "$1" == "--help" ]; then
  usage
fi

# 设置默认值
MAX_SAMPLES=50
MEMORY_SIZE=512
USE_FLOAT32=true
BATCH_SIZE=4
EPISODES=50

# 训练器类型
TRAINER_TYPE=$1
shift

# 处理选项参数
while [ "$#" -gt 0 ]; do
  case "$1" in
    --samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --memory)
      MEMORY_SIZE="$2"
      shift 2
      ;;
    --float32)
      USE_FLOAT32=true
      shift
      ;;
    --float16)
      USE_FLOAT32=false
      shift
      ;;
    --batch)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --episodes)
      EPISODES="$2"
      shift 2
      ;;
    *)
      echo "错误: 未知选项 $1"
      usage
      ;;
  esac
done

# 设置环境变量
echo "正在设置训练环境变量..."

# 手动设置环境变量（始终覆盖set_training_env.sh中的默认值）
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:${MEMORY_SIZE}"
if [ "$USE_FLOAT32" = true ]; then
  export TORCH_DTYPE="float32"
  echo "使用float32精度以避免梯度问题"
else
  export TORCH_DTYPE="float16"
  echo "使用float16精度以节省内存（注意: 可能会导致梯度问题）"
fi

# 设置其他环境变量
export CUBLAS_WORKSPACE_CONFIG=":16:8"
export PYTHONHASHSEED=0
export CUDA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=1

# 清理CUDA缓存
echo "正在清理CUDA缓存..."
python3 -c 'import torch; torch.cuda.empty_cache()' 2>/dev/null || echo "清理CUDA缓存失败"

# 显示训练配置信息
echo "训练配置:"
echo "- 训练器类型: ${TRAINER_TYPE}"
echo "- 最大样本数: ${MAX_SAMPLES}"
echo "- 内存配置: ${MEMORY_SIZE}MB"
echo "- 精度: $([ "$USE_FLOAT32" = true ] && echo "float32" || echo "float16")"
echo "- 批处理大小: ${BATCH_SIZE}"
echo "- 训练轮数: ${EPISODES}"

# 创建自定义训练脚本
# 直接在当前目录生成临时脚本，避免路径问题
TEMP_SCRIPT="./train_temp_script.py"
cat > "${TEMP_SCRIPT}" << EOF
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
max_samples = ${MAX_SAMPLES}
batch_size = ${BATCH_SIZE}
num_episodes = ${EPISODES}

print(f"\n训练配置:")
print(f"- 最大样本数: {max_samples}")
print(f"- 批处理大小: {batch_size}")
print(f"- 训练轮数: {num_episodes}\n")

# 选择合适的训练器
if "${TRAINER_TYPE}" == "simple":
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

elif "${TRAINER_TYPE}" == "generic":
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
EOF

chmod +x "${TEMP_SCRIPT}"

# 启动对应的训练器
echo "正在启动 ${TRAINER_TYPE} 训练器..."
# 使用PYTHONPATH确保src目录可以被找到
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 "${TEMP_SCRIPT}"

# 清理临时文件
rm "${TEMP_SCRIPT}"

echo "===== 训练完成 ====="
