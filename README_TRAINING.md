# PPO训练环境设置指南

本文档描述了如何设置和使用改进的PPO训练环境，特别是针对解决"element 0 of tensors does not require grad and does not have a grad_fn"梯度计算错误。

## 环境设置

在服务器上使用以下命令设置训练环境：

```bash
# 使环境变量脚本可执行
chmod +x set_training_env.sh

# 设置环境变量（每次开始新会话时运行）
source ./set_training_env.sh
```

## 环境变量说明

以下环境变量已通过 `set_training_env.sh` 配置：

1. **PYTORCH_ALLOC_CONF**: 内存分配配置，替代已弃用的 PYTORCH_CUDA_ALLOC_CONF
2. **TORCH_DTYPE**: 设置为 "float32"，避免FP16梯度问题
3. **CUBLAS_WORKSPACE_CONFIG**: CUBLAS工作空间配置
4. **PYTHONHASHSEED**: 设置随机种子，确保结果可重复性
5. **CUDA_LAUNCH_BLOCKING**: CUDA启动阻塞设置
6. **OMP_NUM_THREADS**: OpenMP线程数

## 已修复的问题

1. **梯度跟踪错误**：修复了"element 0 of tensors does not require grad and does not have a grad_fn"错误，通过：
   - 正确处理当前模型与参考模型的梯度跟踪
   - 确保梯度在适当的张量上传播

2. **FP16精度问题**：修复了"Attempting to unscale FP16 gradients"错误，通过：
   - 使用环境变量控制模型数据类型
   - 在float32中加载模型而非8位量化
   - 为梯度计算提供更完善的错误处理

3. **代码生成器编译错误**：修复了Random::next(int)函数缺失错误

## 使用方法

### 训练简单PPO模型

```bash
# 激活环境变量
source ./set_training_env.sh

# 使用启动脚本运行简单PPO训练（推荐）
python3 run_trainer.py

# 或者使用模块方式（如果Python路径正确配置）
python3 -m src.simple_ppo_trainer
```

### 训练通用PPO模型

```bash
# 激活环境变量
source ./set_training_env.sh

# 使用启动脚本运行通用PPO训练（推荐）
python3 run_generic_trainer.py

# 或者使用模块方式（如果Python路径正确配置）
python3 -m src.generic_ppo_trainer
```

### 调整训练参数

可以在运行时修改以下环境变量：

```bash
# 指定TORCH_DTYPE为float32（避免梯度问题）
export TORCH_DTYPE="float32"

# 指定内存分配配置
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"

# 运行训练
python3 -m src.simple_ppo_trainer
```

## 排查问题

如果遇到训练问题：

1. 确认环境变量已正确设置：
   ```bash
   echo $TORCH_DTYPE
   echo $PYTORCH_ALLOC_CONF
   ```

2. 检查日志文件：
   ```bash
   tail -f logs/training.log
   ```

3. 清理CUDA缓存：
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

4. 检查Python路径和模块导入：
   ```bash
   python3 -c "import sys; print(sys.path)"
   python3 -c "import torch; print(torch.__version__)"
   ```

## 重要提示

- 训练脚本会自动尝试读取并应用环境变量
- 如果环境变量未设置，会使用默认值
- 使用float32数据类型可以避免大多数梯度问题，但会增加内存使用
- 建议使用提供的启动脚本（run_trainer.py 或 run_generic_trainer.py）以避免模块导入问题

## 模块导入问题解决

如果遇到 `ModuleNotFoundError: No module named 'src'` 错误，有以下几种解决方法：

1. **使用启动脚本（最简单）**：
   ```bash
   python3 run_trainer.py  # 简单PPO训练器
   python3 run_generic_trainer.py  # 通用PPO训练器
   ```
   
2. **设置PYTHONPATH环境变量**：
   ```bash
   export PYTHONPATH=/path/to/your/project:$PYTHONPATH
   ```
   
3. **安装为开发模式包**：
   ```bash
   pip install -e .  # 需要有setup.py文件
   ```

所有这些方法的目的都是确保Python能够找到并导入`src`模块。
