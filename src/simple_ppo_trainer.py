#!/usr/bin/env python3
"""
简化版PPO训练器 - 手动实现PPO算法训练代码生成模型

功能描述：
- 手动实现PPO算法，避免TRL的复杂性
- 内存友好的训练流程
- 简化的奖励计算和策略更新
- 支持梯度累积和混合精度训练

主要组件：
- SimplePPOTrainer: 核心训练器类
- 奖励函数集成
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
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# 导入自定义模块
from src.dataset_loader import HFDataset
from src.problem_judge import calculate_reward
from src.logger_config import get_project_loggers, log_model_generation

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 内存优化设置与环境变量检查
def check_and_set_env():
    """检查并设置必要的环境变量，若未设置则尝试加载环境变量脚本"""
    env_script = os.path.join(os.path.dirname(os.path.dirname(__file__)), "set_training_env.sh")
    
    # 检查PyTorch内存分配设置
    if "PYTORCH_ALLOC_CONF" not in os.environ:
        # 兼容旧版的环境变量
        if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
            logger.info("已设置PYTORCH_ALLOC_CONF环境变量")
    
    # 检查是否需要设置TORCH_DTYPE
    if "TORCH_DTYPE" not in os.environ:
        os.environ["TORCH_DTYPE"] = "float32"
        logger.info("已设置TORCH_DTYPE=float32以避免FP16梯度问题")
    
    # 如果环境变量脚本存在，尝试自动加载
    if os.path.exists(env_script):
        try:
            # 在Linux/Unix环境下尝试加载环境变量
            if sys.platform != "win32":
                logger.info(f"尝试加载环境变量脚本: {env_script}")
                # 执行环境变量脚本并捕获输出
                result = subprocess.run(f"source {env_script} && env", 
                                      shell=True, capture_output=True, text=True, executable="/bin/bash")
                
                for line in result.stdout.splitlines():
                    if "=" in line:
                        var, value = line.split("=", 1)
                        if var not in os.environ:
                            os.environ[var] = value
                
                logger.info("环境变量已从脚本加载")
        except Exception as e:
            logger.warning(f"加载环境变量脚本失败: {e}")
    
    # 清理CUDA缓存
    torch.cuda.empty_cache()

# 检查并设置环境变量
check_and_set_env()


class SimplePPOTrainer:
    """简化版PPO训练器"""
    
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
    ):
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
        current_dir = Path(__file__).parent.parent
        self.cache_dir = str(current_dir / "model_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        logger.info(f"使用设备: {self.device}")
        logger.info(f"模型缓存目录: {self.cache_dir}")
        
        # 加载模型和分词器
        self._load_model_and_tokenizer(model_name)
        
        # 初始化优化器
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # 混合精度训练 (使用新的API)
        self.scaler = GradScaler('cuda')
        
        # 获取日志记录器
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
    
    def _load_model_and_tokenizer(self, model_name: str):
        """加载模型和分词器"""
        logger.info(f"加载模型: {model_name}")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
            cache_dir=self.cache_dir,
        )
        
        # 设置特殊token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 根据环境变量决定是否使用float32
        use_float32 = os.environ.get("TORCH_DTYPE", "").lower() == "float32"
        dtype = torch.float32 if use_float32 else torch.float16
        quantize = not use_float32
        
        if use_float32:
            logger.info("使用float32数据类型加载模型以避免梯度问题")
        else:
            logger.info("使用float16/8bit量化加载模型")
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            load_in_8bit=quantize,  # 根据是否使用float32决定是否量化
            cache_dir=self.cache_dir,
        )
        
        # 创建参考模型（用于PPO的ratio计算）
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            load_in_8bit=quantize,
            cache_dir=self.cache_dir,
        )
        
        # 冻结参考模型参数
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        logger.info(f"模型加载完成，词汇表大小: {len(self.tokenizer)}")
    
    def generate_response(self, prompts: List[str], examples: List[Dict] = None, max_new_tokens: int = 2048) -> List[str]:
        """生成模型响应"""
        self.model.eval()
        responses = []
        
        with torch.no_grad():
            for i, prompt in enumerate(prompts):
                # 生成问题ID
                problem_id = f"gen_{i}_{hash(prompt) % 10000:04d}" if examples is None else examples[i].get('problem_id', f'gen_{i}_{hash(prompt) % 10000:04d}')
                
                # 记录生成请求
                self.model_logger.log_generation_request(
                    problem_id=problem_id,
                    prompt=prompt,
                    metadata={
                        "max_new_tokens": max_new_tokens,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "model": "Qwen2.5-7B-Instruct"
                    }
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
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                # 生成响应
                outputs = self.model.generate(
                    **inputs,
                    generation_config=generation_config
                )
                
                # 解码响应（只取新生成的部分）
                response_tokens = outputs[0][inputs["input_ids"].shape[1]:]
                full_response = self.tokenizer.decode(response_tokens, skip_special_tokens=True)
                
                # 提取代码块
                extracted_code = ""
                if "```cpp" in full_response and "```" in full_response:
                    code_start = full_response.find("```cpp") + 6
                    code_end = full_response.find("```", code_start)
                    if code_end > code_start:
                        extracted_code = full_response[code_start:code_end].strip()
                elif "```" in full_response:
                    code_start = full_response.find("```") + 3
                    code_end = full_response.find("```", code_start)
                    if code_end > code_start:
                        extracted_code = full_response[code_start:code_end].strip()
                
                # 如果提取到代码，使用提取的代码；否则使用完整响应
                response = extracted_code if extracted_code else full_response
                
                # 记录生成的响应（完整响应）
                self.model_logger.log_generated_response(
                    problem_id=problem_id,
                    response=full_response,
                    metadata={
                        "input_length": inputs["input_ids"].shape[1],
                        "output_length": len(response_tokens),
                        "total_tokens": inputs["input_ids"].shape[1] + len(response_tokens),
                        "extracted_code_length": len(extracted_code),
                        "has_code_block": bool(extracted_code)
                    }
                )
                
                # 如果提取到代码，额外记录提取的代码到单独的文件
                if extracted_code:
                    from datetime import datetime
                    from pathlib import Path
                    
                    try:
                        code_log_dir = Path(self.model_logger.log_dir) / "extracted_code"
                        code_log_dir.mkdir(parents=True, exist_ok=True)
                        
                        # 确保问题ID子目录也存在
                        problem_dir = code_log_dir / str(problem_id)
                        problem_dir.mkdir(parents=True, exist_ok=True)
                        
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        code_file = problem_dir / f"J_{timestamp}.cpp"
                        
                        with open(code_file, 'w', encoding='utf-8') as f:
                            f.write(f"// Problem ID: {problem_id}\n")
                            f.write(f"// Generated at: {datetime.now().isoformat()}\n")
                            f.write(f"// Input length: {inputs['input_ids'].shape[1]} tokens\n")
                            f.write(f"// Output length: {len(response_tokens)} tokens\n")
                            f.write("// " + "=" * 50 + "\n")
                            f.write(extracted_code)
                    except Exception as e:
                        logger.warning(f"保存提取代码失败: {e}, Problem ID: {problem_id}")
                
                responses.append(response)
        
        return responses
    
    def compute_log_probs(self, model, prompts: List[str], responses: List[str]) -> torch.Tensor:
        """计算对数概率"""
        model.eval()
        log_probs = []
        
        # For reference model, we don't need gradients
        ctx_manager = torch.no_grad() if model is self.ref_model else torch.enable_grad()
        
        with ctx_manager:
            for prompt, response in zip(prompts, responses):
                # 构建完整文本
                full_text = prompt + response
                
                try:
                    # 编码
                    inputs = self.tokenizer(
                        full_text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=1536,
                        padding=True
                    ).to(self.device)
                    
                    # 获取prompt长度 - 使用更少内存的方法
                    with torch.no_grad():
                        prompt_inputs = self.tokenizer(
                            prompt,
                            return_tensors="pt",
                            truncation=True,
                            max_length=1024,
                            padding=True
                        ).to(self.device)
                        prompt_length = prompt_inputs["input_ids"].shape[1]
                        # 立即释放不需要的张量
                        del prompt_inputs
                        torch.cuda.empty_cache()
                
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
                    
                    # 立即释放大型临时张量
                    del outputs, logits, response_logits, log_probs_tokens, selected_log_probs
                    
                except Exception as e:
                    self.training_logger.warning(f"计算log概率时出错: {e}，使用默认值")
                    # 使用默认值避免训练中断
                    if model is self.ref_model:
                        log_probs.append(0.0)
                    else:
                        log_probs.append(torch.tensor(0.0, device=self.device, requires_grad=True))
                
                # 释放inputs
                del inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
        
        # Convert to tensor, ensuring requires_grad for current model
        if model is self.ref_model:
            return torch.tensor(log_probs, device=self.device)
        else:
            # Already contains tensor elements with gradients
            return torch.stack(log_probs)
    
    def compute_advantages(self, rewards: List[float], values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算优势函数和回报"""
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
    
    def train_step(self, prompts: List[str], examples: List[Dict], episode: int = 0) -> Dict[str, float]:
        """执行一步PPO训练"""
        # 清理内存
        torch.cuda.empty_cache()
        
        self.model.train()
        
        # 生成响应
        responses = self.generate_response(prompts, examples)
        
        # 计算奖励
        rewards = []
        reward_components_list = []
        results_list = []
        
        for i, (prompt, response, example) in enumerate(zip(prompts, responses, examples)):
            # 生成问题ID
            problem_id = example.get('problem_id', f'train_step_{i}_{hash(prompt) % 10000:04d}')
            
            try:
                # 计算奖励和结果
                reward, components = calculate_reward(example, response)
                # 从结果中推断判题结果
                result = "Right" if components["correctness"] > 0 else "Wrong"
                rewards.append(reward)
                reward_components_list.append(components)
                results_list.append(result)
                
                # 获取详细评测结果
                from src.problem_judge import detailed_judge, save_evaluation_result
                detailed_result = detailed_judge(example, response)
                
                # 保存详细评测结果到JSON文件
                if detailed_result:
                    save_evaluation_result(problem_id, detailed_result, response)
                
                # 记录奖励计算
                self.model_logger.log_reward_calculation(
                    problem_id=problem_id,
                    reward=reward,
                    components=components,
                    metadata={
                        "result": result,
                        "response_length": len(response),
                        "training_step": True,
                        "episode": episode,
                        "detailed_evaluation": detailed_result if detailed_result else None
                    }
                )
                
                # 记录评测结果
                self.model_logger.log_evaluation_result(
                    problem_id=problem_id,
                    result=result,
                    details={
                        "reward": reward,
                        "components": components,
                        "response_length": len(response)
                    }
                )
                
            except Exception as e:
                # 处理奖励计算错误
                self.model_logger.log_error(
                    error_type="RewardCalculationError",
                    problem_id=problem_id,
                    error_message=str(e),
                    metadata={
                        "prompt_length": len(prompt),
                        "response_length": len(response),
                        "training_step": True
                    }
                )
                # 给予默认低奖励
                rewards.append(0.0)
                reward_components_list.append({"correctness": 0.0, "time": 0.0, "length": 0.0})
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
        # 对于FP16模型，直接使用普通的反向传播，避免GradScaler导致的问题
        try:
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
    
    def train(self, dataset, num_episodes: int = 100, save_dir: str = "./ppo_output"):
        """训练模型"""
        self.training_logger.info(f"开始PPO训练，总轮数: {num_episodes}")
        self.training_logger.info(f"数据集大小: {len(dataset)}")
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 准备数据
        def preprocess_example(example):
            description = example['description']
            
            # 获取题解信息
            solution_info = ""
            if 'solution' in example and example['solution']:
                solution_text = example['solution'][0] if isinstance(example['solution'], list) else example['solution']
                solution_info = f"\n题解思路：{solution_text}\n\n"
            
            prompt = (
                f"解决以下编程问题并生成C++解决方案：\n\n"
                f"问题：{example['title']}\n\n"
                f"描述：{description}\n\n"
                f"输入格式：{example['input_spec']}\n\n"
                f"输出格式：{example['output_spec']}\n\n"
                f"{solution_info}"
                f"请根据题解思路生成简洁高效的C++代码：\n"
            )
            return prompt
        
        prompts = [preprocess_example(example) for example in dataset]
        
        # 记录训练开始
        self.training_logger.info(f"数据处理完成，生成 {len(prompts)} 个训练提示")
        
        # 训练循环
        for episode in tqdm(range(num_episodes), desc="训练轮次"):
            try:
                # 随机采样批次
                batch_size = min(8, len(prompts))  # 小批次以节省内存
                indices = np.random.choice(len(prompts), batch_size, replace=False)
                
                batch_prompts = [prompts[i] for i in indices]
                batch_examples = [dataset[i] for i in indices]
                
                # 记录批次信息
                episode_problem_ids = [ex.get('problem_id', f'episode_{episode}_idx_{i}') for i, ex in enumerate(batch_examples)]
                
                # 执行训练步骤
                stats = self.train_step(batch_prompts, batch_examples, episode)
                
                # 记录统计信息，避免NaN值
                if not np.isnan(stats["mean_reward"]):
                    self.training_stats["episode_rewards"].append(stats["mean_reward"])
                if not np.isnan(stats["policy_loss"]):
                    self.training_stats["policy_losses"].append(stats["policy_loss"])
                if not np.isnan(stats["entropy_loss"]):
                    self.training_stats["entropy_losses"].append(stats["entropy_loss"])
                
                # 记录训练轮次统计
                self.model_logger.log_training_step(
                    epoch=episode,
                    batch_idx=0,  # 每个episode只有一个batch
                    stats={
                        "episode": episode,
                        "batch_size": batch_size,
                        "problem_ids": episode_problem_ids,
                        **stats
                    }
                )
                
                # 清理GPU内存 - 更加彻底
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    # 强制垃圾收集
                    import gc
                    gc.collect()
                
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
            "final_mean_reward": np.mean(self.training_stats["episode_rewards"][-10:]) if len(self.training_stats["episode_rewards"]) >= 10 else (np.mean(self.training_stats["episode_rewards"]) if self.training_stats["episode_rewards"] else np.float64('nan')),
            "best_reward": np.max(self.training_stats["episode_rewards"]) if self.training_stats["episode_rewards"] else np.float64('nan'),
            "final_policy_loss": self.training_stats["policy_losses"][-1] if self.training_stats["policy_losses"] else 0,
            "model_save_path": final_path
        }
        
        self.training_logger.info(f"训练总结: {final_stats}")
        
        return self.training_stats


def main():
    """主训练函数"""
    # 内存优化
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # 设置内存分配设置
    if "PYTORCH_ALLOC_CONF" not in os.environ and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
        logger.info("已设置PYTORCH_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512")
    
    # 加载数据集
    try:
        dataset = HFDataset.from_directory(
            directory="./dataset",
            workspace_root="./",
            strict=False,
            # 限制样本数量以减少内存使用
            max_samples=50  # 可根据需要调整
        )
        logger.info(f"加载数据集，包含 {len(dataset)} 个样本")
    except Exception as e:
        logger.error(f"加载数据集失败: {e}")
        return
    
    # 创建训练器
    trainer = SimplePPOTrainer(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        learning_rate=1e-5,
        gradient_accumulation_steps=16,
    )
    
    # 开始训练
    stats = trainer.train(dataset, num_episodes=100)
    
    # 打印训练统计
    logger.info("训练统计:")
    
    # 安全处理可能为空的统计数组
    if stats['episode_rewards']:
        logger.info(f"平均奖励: {np.mean(stats['episode_rewards']):.4f}")
        logger.info(f"最大奖励: {np.max(stats['episode_rewards']):.4f}")
        logger.info(f"最小奖励: {np.min(stats['episode_rewards']):.4f}")
    else:
        logger.info("没有有效的奖励数据")


if __name__ == "__main__":
    main()
