# 训练修复说明

本文档介绍了对PPO训练过程中的两个主要问题的修复：

1. **梯度跟踪问题**: `element 0 of tensors does not require grad and does not have a grad_fn`
2. **CUDA内存不足**: `CUDA out of memory`

## 修复的问题

### 1. 梯度跟踪问题

原始错误信息:
```
训练轮次 4 出错: element 0 of tensors does not require grad and does not have a grad_fn
```

**原因**: 在`compute_log_probs`函数中，当前模型和参考模型的处理方式相同，导致梯度信息丢失。

**修复**:
- 为当前模型保留梯度跟踪，为参考模型使用`torch.no_grad()`
- 确保张量操作正确创建计算图
- 改进了梯度反向传播处理逻辑

### 2. CUDA内存溢出问题

原始错误信息:
```
训练轮次 99 出错: CUDA out of memory. Tried to allocate 2.03 GiB. GPU 0 has a total capacity of 31.36 GiB of which 1.24 GiB is free.
```

**原因**: 长时间训练过程中内存逐渐泄漏，临时张量未及时释放。

**修复**:
- 主动删除不再使用的大型临时张量
- 在关键点强制触发`torch.cuda.empty_cache()`和垃圾收集
- 限制加载的样本数量，以减少内存使用
- 添加了`PYTORCH_ALLOC_CONF`配置，改进内存分配
- 为float32/float16精度选择提供了控制选项

### 3. 其它问题

- 修复了`testlib.h`中缺少`Random::next(int n)`函数的问题
- 改进了错误处理，防止空的rewards数组导致numpy操作失败
- 解决了Python模块导入问题

## 如何使用修复后的训练脚本

我们提供了一个新的`start_training.sh`脚本，可以控制多个训练参数以解决内存问题。

### 基本用法

```bash
# 以float32精度运行简单PPO训练器（完整内存，更安全的梯度）
./start_training.sh simple

# 以float16精度运行简单PPO训练器（节省内存，但可能出现梯度问题）
./start_training.sh simple --float16

# 运行通用PPO训练器
./start_training.sh generic
```

### 内存优化选项

```bash
# 限制加载的样本数量（默认50）
./start_training.sh simple --samples 30

# 设置较小的内存分配块大小（默认512MB）
./start_training.sh simple --memory 256

# 设置较小的批处理大小（默认4）
./start_training.sh simple --batch 2

# 设置较少的训练轮数（默认50）
./start_training.sh simple --episodes 20

# 组合使用多个选项
./start_training.sh simple --float16 --samples 20 --memory 256 --batch 2 --episodes 15
```

### 低内存配置建议

对于容易出现OOM (Out of Memory)错误的环境，推荐使用以下配置:

```bash
./start_training.sh simple --float16 --samples 30 --memory 256 --batch 2 --episodes 20
```

这将:
- 使用float16精度，减少内存使用约50%
- 限制数据集大小
- 使用较小的内存分配块
- 减少批处理大小
- 减少训练轮数

### 高内存配置建议

如果有足够的内存，推荐:

```bash
./start_training.sh simple --float32 --samples 100 --memory 1024 --batch 8 --episodes 100
```

这将获得更好的训练效果，但需要更多内存。

## 技术说明

- 添加了更强的内存管理，主动释放不再需要的大型张量
- 增强了环境变量处理，确保设置了适当的TORCH_DTYPE和PYTORCH_ALLOC_CONF
- 改进了Python路径处理，解决了模块导入问题
- 为compute_log_probs函数增加了详细的错误处理
- 在每次迭代后都会强制执行垃圾收集
