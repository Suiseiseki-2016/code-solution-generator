#!/bin/bash
# 设置PyTorch训练环境变量

# 使用新的内存分配配置（替代已弃用的PYTORCH_CUDA_ALLOC_CONF）
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"

# 设置PyTorch默认数据类型为float32，避免FP16梯度问题
export TORCH_DTYPE="float32"

# 设置CUBLAS工作空间配置（有助于减少某些CUDA操作的内存使用）
export CUBLAS_WORKSPACE_CONFIG=":16:8"

# 为了实验的可重现性
export PYTHONHASHSEED=0
export CUDA_LAUNCH_BLOCKING=1

# 减少PyTorch多线程开销
export OMP_NUM_THREADS=1

# 打印当前环境变量设置
echo "PyTorch训练环境变量已设置:"
echo "PYTORCH_ALLOC_CONF = $PYTORCH_ALLOC_CONF"
echo "TORCH_DTYPE = $TORCH_DTYPE"
echo "CUBLAS_WORKSPACE_CONFIG = $CUBLAS_WORKSPACE_CONFIG"

# 如果要使用这个脚本，可以这样执行:
# source ./set_training_env.sh
