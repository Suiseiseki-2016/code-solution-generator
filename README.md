# 编程竞赛解决方案生成器 (简化版)

基于 **SimplePPOTrainer** 的轻量级PPO训练系统，用于训练大语言模型自动生成编程竞赛解决方案

## 🚀 快速开始

```bash
# 安装依赖
pip install -e .

# 针对不同训练目标使用不同配置
```

## 📁 项目结构

```
code-generator/
│
├── train.py                    # 训练入口
├── test_model.py               # 模型测试脚本
├── inference.py                # 模型推理脚本
│
├── src/                        # 核心源代码
│   ├── simple_ppo_trainer.py   # 核心PPO训练器
│   ├── dataset_loader.py       # 数据集加载器
│   ├── problem_judge.py        # 判题系统
│   ├── cpp_compiler.py         # C++编译器
│   ├── logger_config.py        # 日志配置
│   └── reward_functions/       # 奖励函数
│       ├── __init__.py
│       └── base_reward.py      # 简化的奖励函数
│
├── std_dataset/                # 标准化训练数据集
└── logs/                       # 训练日志（自动生成）
```

## 🎯 功能模块

项目包含三个核心功能模块：

### 1. Part1: 题目+题解生成代码训练

使用包含题目描述和题解思路的输入，训练模型生成代码。

```bash
# 训练命令
python train.py --mode code_with_solution --dataset ./std_dataset --episodes 100
```

### 2. Part2: 题目生成题解训练

仅使用题目描述作为输入，训练模型生成题解思路。

```bash
# 训练命令
python train.py --mode solution --dataset ./std_dataset --episodes 100
```

### 3. Part3: 题目生成代码测试

测试模型直接从题目生成代码的能力。

```bash
# 测试命令
python test_model.py --model-path ppo_output/final_model --num-tests 10
```

## 📊 日志和输出

所有训练和测试日志都保存在 `logs/` 目录下：

- **模型生成的代码**: `logs/model_generation/extracted_code/`
- **评测结果**: `logs/model_generation/evaluation_results/`
- **训练日志**: `logs/training.log`

## 📖 使用指南

### 训练参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--mode` | 训练模式 (code_with_solution/solution/code) | `code_with_solution` |
| `--model` | 预训练模型 | `Qwen/Qwen2.5-7B-Instruct` |
| `--dataset` | 训练数据集 | `./std_dataset` |
| `--episodes` | 训练轮数 | `100` |
| `--lr` | 学习率 | `1e-5` |

### 测试参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model-path` | 模型路径 | `ppo_output/final_model` |
| `--num-tests` | 测试数量 | `10` |
| `--show-code` | 显示生成的代码 | `False` |
