#!/usr/bin/env python3
"""
通用PPO训练器 - 可配置的PPO算法训练框架

功能描述：
- 提供通用、可配置的PPO训练接口
- 支持自定义数据集和奖励函数
- 内存友好的训练流程
- 简化的策略更新
- 支持梯度累积和混合精度训练

主要组件：
- GenericPPOTrainer: 通用核心训练器类
- 可插拔的数据集接口
- 可自定义奖励函数接口
- 策略优化和价值函数更新
- 训练监控和模型保存
"""

import os
import shutil
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import subprocess
import sys
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any, Union
import abc
from datetime import datetime
from pathlib import Path

# 导入自定义模块
from src.logger_config import get_project_loggers

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 导入自定义环境变量检查函数
from src.simple_ppo_trainer import check_and_set_env
# 检查并设置环境变量
check_and_set_env()


class DatasetInterface(abc.ABC):
    """数据集接口 - 定义通用数据集接口"""
    
    @abc.abstractmethod
    def __len__(self) -> int:
        """返回数据集大小"""
        pass
    
    @abc.abstractmethod
    def __getitem__(self, idx) -> Dict[str, Any]:
        """获取数据集中的一个条目"""
        pass
    
    @abc.abstractmethod
    def get_prompt(self, example: Dict[str, Any]) -> str:
        """
        从数据条目生成提示
        
        Args:
            example: 数据条目
        
        Returns:
            str: 生成的提示文本
        """
        pass


class RewardInterface(abc.ABC):
    """奖励函数接口 - 定义通用奖励计算接口"""
    
    @abc.abstractmethod
    def calculate_reward(
        self,
        example: Dict[str, Any],
        response: str,
        **kwargs
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算奖励值
        
        Args:
            example: 数据条目
            response: 模型生成的响应
            **kwargs: 其他参数
            
        Returns:
            Tuple[float, Dict[str, float]]: (总奖励, 奖励分量字典)
        """
        pass


class GenericPPOTrainer:
    """通用PPO训练器"""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        learning_rate: float = 1e-5,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_ratio: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 32,
        device: str = "auto",
        tokenizer_kwargs: Dict[str, Any] = None,
        model_kwargs: Dict[str, Any] = None,
        generation_kwargs: Dict[str, Any] = None,
        log_dir: Optional[str] = None,
        reward_type: Optional[str] = None,
    ):
        """
        初始化通用PPO训练器
        
        Args:
            model_name: 模型名称或路径
            learning_rate: 学习率
            gamma: 折扣因子
            lam: GAE lambda参数
            clip_ratio: PPO裁剪比例
            value_loss_coef: 价值函数损失权重
            entropy_coef: 熵奖励权重
            max_grad_norm: 梯度裁剪阈值
            gradient_accumulation_steps: 梯度累积步数
            device: 设备 ('auto', 'cuda', 'cpu')
            tokenizer_kwargs: 分词器初始化参数
            model_kwargs: 模型初始化参数
            generation_kwargs: 生成配置参数
            log_dir: 日志目录
            reward_type: 奖励函数类型
        """
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # 设备设置
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 设置本地缓存目录
        import os
        current_dir = Path(__file__).parent.parent
        self.cache_dir = str(current_dir / "model_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 默认参数设置
        self.tokenizer_kwargs = tokenizer_kwargs or {
            "trust_remote_code": True,
            "padding_side": "left",
            "cache_dir": self.cache_dir,
        }
        
        self.model_kwargs = model_kwargs or {
            "torch_dtype": torch.float16,
            "device_map": "auto",
            "trust_remote_code": True,
            "load_in_8bit": True,
            "cache_dir": self.cache_dir,
        }
        
        self.generation_kwargs = generation_kwargs or {
            "max_new_tokens": 2048,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
        }
        
        # 移除可能导致冲突的参数
        if "pad_token_id" in self.generation_kwargs:
            del self.generation_kwargs["pad_token_id"]
        
        logger.info(f"使用设备: {self.device}")
        
        # 加载模型和分词器
        self._load_model_and_tokenizer(model_name)
        
        # 初始化优化器
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # 混合精度训练
        self.scaler = GradScaler()
        
        # 获取日志记录器
        self.log_dir = log_dir
        loggers = get_project_loggers()
        self.training_logger = loggers["training"]
        self.model_logger = loggers["model_generation"]
        
        # 训练统计
        self.training_stats = {
            "episode_rewards": [],
            "policy_losses": [],
            "value_losses": [],
            "entropy_losses": [],
        }
        
        # 奖励函数类型
        self.reward_type = reward_type
        
        # 清理缓存
        torch.cuda.empty_cache()
    
    def _load_model_and_tokenizer(self, model_name: str):
        """加载模型和分词器"""
        logger.info(f"加载模型: {model_name}")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            **self.tokenizer_kwargs
        )
        
        # 设置特殊token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 检查环境变量中的数据类型设置
        use_float32 = os.environ.get("TORCH_DTYPE", "").lower() == "float32"
        if use_float32:
            # 如果环境变量指定使用float32，覆盖model_kwargs中的设置
            logger.info("使用float32数据类型加载模型以避免梯度问题")
            self.model_kwargs["torch_dtype"] = torch.float32
            self.model_kwargs["load_in_8bit"] = False
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **self.model_kwargs
        )
        
        # 创建参考模型（用于PPO的ratio计算）
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **self.model_kwargs
        )
        
        # 冻结参考模型参数
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        logger.info(f"模型加载完成，词汇表大小: {len(self.tokenizer)}")
    
    def generate_response(
        self,
        prompts: List[str],
        examples: List[Dict] = None,
        max_new_tokens: Optional[int] = None,
        **generation_overrides
    ) -> List[str]:
        """
        生成模型响应
        
        Args:
            prompts: 提示列表
            examples: 原始数据条目列表（可选）
            max_new_tokens: 最大新生成token数（可选，覆盖默认设置）
            **generation_overrides: 其他生成参数（覆盖默认设置）
        
        Returns:
            List[str]: 生成的响应列表
        """
        self.model.eval()
        responses = []
        
        # 合并生成参数
        generation_config_dict = self.generation_kwargs.copy()
        if max_new_tokens is not None:
            generation_config_dict["max_new_tokens"] = max_new_tokens
        generation_config_dict.update(generation_overrides)
        
        with torch.no_grad():
            for i, prompt in enumerate(prompts):
                # 生成请求ID
                req_id = f"gen_{i}_{hash(prompt) % 10000:04d}"
                if examples is not None and i < len(examples):
                    req_id = examples[i].get('id', req_id)
                
                # 记录生成请求
                self.model_logger.log_generation_request(
                    problem_id=req_id,
                    prompt=prompt,
                    metadata=generation_config_dict
                )
                
                # 编码输入
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024,
                    padding=True
                ).to(self.device)
                
                # 生成配置
                generation_config = GenerationConfig(
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    **generation_config_dict
                )
                
                try:
                    # 生成响应
                    outputs = self.model.generate(
                        **inputs,
                        generation_config=generation_config
                    )
                    
                    # 解码响应（只取新生成的部分）
                    response_tokens = outputs[0][inputs["input_ids"].shape[1]:]
                    response = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
                    
                    # 记录生成的响应
                    self.model_logger.log_generated_response(
                        problem_id=req_id,
                        response=response,
                        metadata={
                            "input_length": inputs["input_ids"].shape[1],
                            "output_length": len(response_tokens),
                            "total_tokens": inputs["input_ids"].shape[1] + len(response_tokens)
                        }
                    )
                    
                except Exception as e:
                    logger.warning(f"生成失败: {str(e)}")
                    response = ""
                    self.model_logger.log_error(
                        error_type="GenerationError",
                        problem_id=req_id,
                        error_message=str(e),
                        metadata={"prompt_length": len(prompt)}
                    )
                
                responses.append(response)
        
        return responses
    
    def compute_log_probs(self, model, prompts: List[str], responses: List[str]) -> torch.Tensor:
        """
        计算对数概率
        
        Args:
            model: 计算概率的模型
            prompts: 提示列表
            responses: 响应列表
            
        Returns:
            torch.Tensor: 对数概率
        """
        model.eval()
        log_probs = []
        
        # For reference model, we don't need gradients
        ctx_manager = torch.no_grad() if model is self.ref_model else torch.enable_grad()
        
        with ctx_manager:
            for prompt, response in zip(prompts, responses):
                # 构建完整文本
                full_text = prompt + response
                
                # 编码
                inputs = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1536,
                    padding=True
                ).to(self.device)
                
                # 获取prompt长度
                prompt_inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024,
                    padding=True
                ).to(self.device)
                prompt_length = prompt_inputs["input_ids"].shape[1]
                
                # 前向传播
                outputs = model(**inputs)
                logits = outputs.logits
                
                # 计算响应部分的log概率
                response_logits = logits[0, prompt_length-1:-1, :]
                response_tokens = inputs["input_ids"][0, prompt_length:]
                
                # 计算log概率
                log_probs_tokens = F.log_softmax(response_logits, dim=-1)
                selected_log_probs = log_probs_tokens.gather(1, response_tokens.unsqueeze(-1)).squeeze(-1)
                
                # Store tensor for current model, but item (float) for ref_model
                if model is self.ref_model:
                    log_probs.append(selected_log_probs.sum().item())
                else:
                    log_probs.append(selected_log_probs.sum())
        
        # Convert to tensor, ensuring requires_grad for current model
        if model is self.ref_model:
            return torch.tensor(log_probs, device=self.device)
        else:
            # Already contains tensor elements with gradients
            return torch.stack(log_probs)
    
    def compute_advantages(self, rewards: List[float], values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算优势函数和回报
        
        Args:
            rewards: 奖励列表
            values: 当前值函数估计
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (优势, 回报)
        """
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        
        # 计算折扣回报
        returns = torch.zeros_like(rewards)
        running_return = 0
        for t in reversed(range(len(rewards))):
            running_return = rewards[t] + self.gamma * running_return
            returns[t] = running_return
        
        # 计算优势函数 (GAE)
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def train_step(
        self,
        prompts: List[str],
        examples: List[Dict],
        reward_function: RewardInterface,
        episode: int = 0
    ) -> Dict[str, float]:
        """
        执行一步PPO训练
        
        Args:
            prompts: 提示列表
            examples: 数据条目列表
            reward_function: 奖励函数接口
            episode: 当前训练轮次
            
        Returns:
            Dict[str, float]: 训练统计信息
        """
        self.model.train()
        
        # 生成响应
        responses = self.generate_response(prompts, examples)
        
        # 计算奖励
        rewards = []
        reward_components_list = []
        results_list = []
        
        for i, (prompt, response, example) in enumerate(zip(prompts, responses, examples)):
            # 生成请求ID
            req_id = example.get('id', f'train_step_{i}_{hash(prompt) % 10000:04d}')
            
            try:
                # 使用传入的奖励函数计算奖励
                reward, components = reward_function.calculate_reward(example, response)
                rewards.append(reward)
                reward_components_list.append(components)
                
                # 推断结果（成功/失败）
                result = "Success" if reward > 0 else "Failure"
                results_list.append(result)
                
                # 记录奖励计算
                self.model_logger.log_reward_calculation(
                    problem_id=req_id,
                    reward=reward,
                    components=components,
                    metadata={
                        "result": result,
                        "response_length": len(response),
                        "training_step": True,
                        "episode": episode
                    }
                )
                
            except Exception as e:
                # 处理奖励计算错误
                self.model_logger.log_error(
                    error_type="RewardCalculationError",
                    problem_id=req_id,
                    error_message=str(e),
                    metadata={
                        "prompt_length": len(prompt),
                        "response_length": len(response),
                        "training_step": True
                    }
                )
                # 给予默认低奖励
                rewards.append(0.0)
                reward_components_list.append({"default": 0.0})
                results_list.append("Error")
        
        # 计算策略和参考模型的log概率
        current_log_probs = self.compute_log_probs(self.model, prompts, responses)
        with torch.no_grad():
            ref_log_probs = self.compute_log_probs(self.ref_model, prompts, responses)
        
        # 计算比率 (ensure we're using tensors with gradient tracking)
        ratio = torch.exp(current_log_probs - ref_log_probs.detach())
        
        # 计算优势函数（简化版，使用奖励作为优势）
        advantages = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO损失计算
        policy_loss = -torch.min(
            ratio * advantages,
            torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        ).mean()
        
        # 熵奖励（促进探索）
        entropy = -(current_log_probs * torch.exp(current_log_probs)).mean()
        entropy_loss = -self.entropy_coef * entropy
        
        # 总损失
        total_loss = policy_loss + entropy_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        
        # 安全地进行梯度计算、裁剪和优化器步骤
        try:
            # 对于FP16模型，直接使用普通的反向传播，避免GradScaler导致的问题
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # 优化器步骤
            self.optimizer.step()
        except Exception as e:
            self.training_logger.warning(f"梯度更新时出错: {e}，尝试使用GradScaler")
            try:
                # 回退到使用GradScaler
                self.optimizer.zero_grad()
                self.scaler.scale(total_loss).backward()
                
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            except Exception as e2:
                self.training_logger.error(f"GradScaler也失败了: {e2}，跳过此次更新")
        
        # 记录统计信息
        stats = {
            "policy_loss": policy_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": total_loss.item(),
            "mean_reward": np.mean(rewards),
            "max_reward": np.max(rewards),
            "min_reward": np.min(rewards),
            "successful_generations": sum(1 for r in results_list if r != "Error"),
            "error_rate": sum(1 for r in results_list if r == "Error") / len(results_list)
        }
        
        # 记录训练步骤日志
        self.training_logger.info(
            f"训练步骤完成 - 平均奖励: {stats['mean_reward']:.4f}, "
            f"策略损失: {stats['policy_loss']:.4f}, "
            f"成功率: {stats['successful_generations']}/{len(results_list)}"
        )
        
        return stats
    
    def train(
        self,
        dataset: DatasetInterface,
        reward_function: RewardInterface,
        num_episodes: int = 100,
        batch_size: int = 8,
        save_dir: str = "./ppo_output"
    ):
        """
        训练模型
        
        Args:
            dataset: 数据集接口
            reward_function: 奖励函数接口
            num_episodes: 训练轮数
            batch_size: 批次大小
            save_dir: 模型保存路径
            
        Returns:
            Dict: 训练统计信息
        """
        self.training_logger.info(f"开始PPO训练，总轮数: {num_episodes}")
        self.training_logger.info(f"数据集大小: {len(dataset)}")
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 训练循环
        for episode in tqdm(range(num_episodes), desc="训练轮次"):
            try:
                # 随机采样批次
                batch_size = min(batch_size, len(dataset))
                indices = np.random.choice(len(dataset), batch_size, replace=False)
                
                batch_examples = [dataset[i] for i in indices]
                batch_prompts = [dataset.get_prompt(example) for example in batch_examples]
                
                # 记录批次信息
                episode_ids = [ex.get('id', f'episode_{episode}_idx_{i}') for i, ex in enumerate(batch_examples)]
                
                # 执行训练步骤
                stats = self.train_step(batch_prompts, batch_examples, reward_function, episode)
                
                # 记录统计信息
                self.training_stats["episode_rewards"].append(stats["mean_reward"])
                self.training_stats["policy_losses"].append(stats["policy_loss"])
                self.training_stats["entropy_losses"].append(stats["entropy_loss"])
                
                # 记录训练轮次统计
                self.model_logger.log_training_step(
                    epoch=episode,
                    batch_idx=0,  # 每个episode只有一个batch
                    stats={
                        "episode": episode,
                        "batch_size": batch_size,
                        "example_ids": episode_ids,
                        **stats
                    }
                )
                
                # 清理GPU内存
                torch.cuda.empty_cache()
                
                # 打印进度
                if episode % 10 == 0:
                    self.training_logger.info(
                        f"Episode {episode}: "
                        f"Reward={stats['mean_reward']:.4f}, "
                        f"Policy Loss={stats['policy_loss']:.4f}, "
                        f"Entropy Loss={stats['entropy_loss']:.4f}, "
                        f"Success Rate={stats['successful_generations']}/{batch_size}"
                    )
                
                # 保存检查点
                if episode % 50 == 0 and episode > 0:
                    checkpoint_path = os.path.join(save_dir, f"checkpoint_episode_{episode}")
                    self.model.save_pretrained(checkpoint_path)
                    self.tokenizer.save_pretrained(checkpoint_path)
                    self.training_logger.info(f"保存检查点: {checkpoint_path}")
                
            except Exception as e:
                self.training_logger.error(f"训练轮次 {episode} 出错: {e}")
                self.model_logger.log_error(
                    error_type="TrainingEpisodeError",
                    problem_id=f"episode_{episode}",
                    error_message=str(e),
                    metadata={"episode": episode, "batch_size": batch_size if 'batch_size' in locals() else "unknown"}
                )
                torch.cuda.empty_cache()
                continue
        
        # 保存最终模型
        final_path = os.path.join(save_dir, "final_model")
        self.model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)
        self.training_logger.info(f"训练完成，模型已保存到: {final_path}")
        
        # 记录训练总结
        final_stats = {
            "total_episodes": num_episodes,
            "final_mean_reward": np.mean(self.training_stats["episode_rewards"][-10:]) if len(self.training_stats["episode_rewards"]) >= 10 else np.mean(self.training_stats["episode_rewards"]),
            "best_reward": np.max(self.training_stats["episode_rewards"]) if self.training_stats["episode_rewards"] else 0,
            "final_policy_loss": self.training_stats["policy_losses"][-1] if self.training_stats["policy_losses"] else 0,
            "model_save_path": final_path
        }
        
        self.training_logger.info(f"训练总结: {final_stats}")
        
        return self.training_stats


# 示例自定义数据集实现
class CodeGenerationDataset(DatasetInterface):
    """代码生成任务的数据集实现"""
    
    def __init__(self, dataset):
        """
        初始化代码生成数据集
        
        Args:
            dataset: 底层数据集对象
        """
        self._dataset = dataset
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self._dataset)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        """获取数据集中的一个条目"""
        return self._dataset[idx]
    
    def get_prompt(self, example: Dict[str, Any]) -> str:
        """
        从数据条目生成提示
        
        Args:
            example: 数据条目
        
        Returns:
            str: 生成的提示文本
        """
        description = example.get('description', '')
        
        # 获取题解信息
        solution_info = ""
        if 'solution' in example and example['solution']:
            solution_text = example['solution'][0] if isinstance(example['solution'], list) else example['solution']
            solution_info = f"\n题解思路：{solution_text}\n\n"
        
        prompt = (
            f"解决以下编程问题并生成C++解决方案：\n\n"
            f"问题：{example.get('title', '未知问题')}\n\n"
            f"描述：{description}\n\n"
            f"输入格式：{example.get('input_spec', '无说明')}\n\n"
            f"输出格式：{example.get('output_spec', '无说明')}\n\n"
            f"{solution_info}"
            f"请根据题解思路生成简洁高效的C++代码：\n"
        )
        return prompt


# 示例自定义奖励函数实现
class CodeGenerationReward(RewardInterface):
    """代码生成任务的奖励函数实现"""
    
    def __init__(self, time_weight: float = 0.3, length_weight: float = 0.1):
        """
        初始化奖励函数
        
        Args:
            time_weight: 运行时间奖励权重
            length_weight: 代码长度奖励权重
        """
        self.time_weight = time_weight
        self.length_weight = length_weight
    
    def calculate_reward(
        self,
        example: Dict[str, Any],
        response: str,
        **kwargs
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算奖励值
        
        Args:
            example: 数据条目
            response: 模型生成的响应
            **kwargs: 其他参数
            
        Returns:
            Tuple[float, Dict[str, float]]: (总奖励, 奖励分量字典)
        """
        # 导入问题评判模块
        from src.problem_judge import calculate_reward as judge_reward
        
        # 使用问题评判模块计算奖励
        reward, components = judge_reward(
            example, 
            response, 
            time_weight=self.time_weight,
            length_weight=self.length_weight
        )
        
        return reward, components


# 示例自定义通用奖励函数实现
class SimpleRewardFunction(RewardInterface):
    """简单通用奖励函数实现，可用于各种任务"""
    
    def __init__(self, 
                 reward_function: Callable[[Dict[str, Any], str], Tuple[float, Dict[str, float]]]):
        """
        初始化奖励函数
        
        Args:
            reward_function: 自定义奖励计算函数
        """
        self.reward_function = reward_function
    
    def calculate_reward(
        self,
        example: Dict[str, Any],
        response: str,
        **kwargs
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算奖励值
        
        Args:
            example: 数据条目
            response: 模型生成的响应
            **kwargs: 其他参数
            
        Returns:
            Tuple[float, Dict[str, float]]: (总奖励, 奖励分量字典)
        """
        return self.reward_function(example, response)


# 示例:如何使用自定义数据集适配器
def create_dataset_adapter(dataset_obj):
    """
    创建数据集适配器
    
    Args:
        dataset_obj: 任何符合条件的数据集对象
        
    Returns:
        DatasetInterface: 适配后的数据集接口
    """
    # 简单适配
    if hasattr(dataset_obj, 'get_hf_dataset'):
        return CodeGenerationDataset(dataset_obj.get_hf_dataset())
    elif hasattr(dataset_obj, '__getitem__') and hasattr(dataset_obj, '__len__'):
        # 对于类字典或列表类数据集对象的适配
        return CodeGenerationDataset(dataset_obj)
    else:
        raise ValueError("无法识别的数据集类型")


# 示例：创建自定义奖励函数实现
def create_reward_function(reward_type="code"):
    """
    创建奖励函数
    
    Args:
        reward_type: 奖励函数类型
        
    Returns:
        RewardInterface: 奖励函数接口实现
    """
    if reward_type == "code":
        return CodeGenerationReward()
    elif reward_type == "simple":
        # 简单示例奖励函数
        def simple_reward_calc(example, response):
            score = min(1.0, len(response) / 500)  # 示例：基于长度的简单奖励
            return score, {"length_score": score}
        
        return SimpleRewardFunction(simple_reward_calc)
    else:
        raise ValueError(f"未知的奖励函数类型: {reward_type}")


# 主程序示例
def main():
    """通用PPO训练器使用示例"""
    # 清理缓存
    torch.cuda.empty_cache()
    
    # 1. 加载数据集
    try:
        from src.dataset_loader import HFDataset
        base_dataset = HFDataset.from_directory(
            directory="./dataset", 
            workspace_root="./",
            strict=False
        )
        # 创建数据集适配器
        dataset = create_dataset_adapter(base_dataset)
        logger.info(f"加载数据集，包含 {len(dataset)} 个样本")
    except Exception as e:
        logger.error(f"加载数据集失败: {e}")
        return
    
    # 2. 创建奖励函数
    reward_function = create_reward_function(reward_type="code")
    
    # 3. 创建训练器
    trainer = GenericPPOTrainer(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        learning_rate=1e-5,
        gradient_accumulation_steps=16,
    )
    
    # 4. 开始训练
    stats = trainer.train(
        dataset=dataset,
        reward_function=reward_function,
        num_episodes=100,
        batch_size=8,
        save_dir="./generic_ppo_output"
    )
    
    # 5. 打印训练统计
    logger.info("训练统计:")
    logger.info(f"平均奖励: {np.mean(stats['episode_rewards']):.4f}")
    logger.info(f"最大奖励: {np.max(stats['episode_rewards']):.4f}")
    logger.info(f"最小奖励: {np.min(stats['episode_rewards']):.4f}")


if __name__ == "__main__":
    main()
