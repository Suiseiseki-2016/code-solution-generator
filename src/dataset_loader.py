"""
数据集加载器 - 高效加载和管理大规模编程竞赛数据集

功能描述：
- 提供流式加载JSON数据的功能
- 支持自然排序和模式匹配
- 兼容HuggingFace Datasets格式
- 提供数据查询和搜索功能

主要组件：
- json_files_generator: 流式数据生成器
- HFDataset: 数据集封装类，提供便捷的查询接口
- 支持大数据集的内存友好处理
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import re
from datasets import Dataset, load_dataset, DatasetDict
import os


# 自然排序工具
_NUM_RE = re.compile(r"(\d+)")

def _natural_key(s: str) -> Tuple:
    """自然排序键：按数字块正确排序"""
    parts: List[Any] = []
    last = 0
    for m in _NUM_RE.finditer(s):
        if m.start() > last:
            parts.append(s[last:m.start()])
        parts.append(int(m.group(0)))
        last = m.end()
    if last < len(s):
        parts.append(s[last:])
    return tuple(parts)

def _ensure_str(param: Any, name: str) -> str:
    """确保参数为字符串"""
    if not isinstance(param, str):
        raise TypeError(f"{name} must be a string, got {type(param).__name__}")
    if not param:
        raise ValueError(f"{name} must be a non-empty string")
    return param

def _is_subpath(child: Path, parent: Path) -> bool:
    """检查路径是否为子路径"""
    try:
        child_resolved = child.resolve()
        parent_resolved = parent.resolve()
    except Exception:
        return False
    return parent_resolved in child_resolved.parents or child_resolved == parent_resolved


# 默认文件匹配模式
DEFAULT_PATTERNS: Tuple[str, ...] = (
    "problemset_batch_*.json",
    "enhanced_cleaned_problems.json",
    "final_cleaned_problems.json",
    "processed_solutions_batch_*.json",
    "wenjiajia_batch_*.json",
)

def _load_json_records(path: Path, strict: bool = False) -> List[Dict[str, Any]]:
    """从单个JSON文件加载记录"""
    records = []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        if strict:
            raise
        return records

    def add_item(item: Any) -> None:
        if isinstance(item, dict):
            records.append(item)
        elif strict:
            raise TypeError(f"Non-dict item in {path}: {type(item).__name__}")

    if isinstance(data, list):
        for item in data:
            add_item(item)
    elif isinstance(data, dict):
        # 检查常见的容器键
        for key in ("data", "items", "problems", "entries", "list"):
            if isinstance(data.get(key), list):
                for item in data[key]:
                    add_item(item)
                break
        else:
            add_item(data)
    elif strict:
        raise TypeError(f"Unsupported JSON root in {path}: {type(data).__name__}")

    return records

def json_files_generator(directory: str, patterns: Optional[Sequence[str]] = None, 
                        workspace_root: Optional[str] = None, strict: bool = False,
                        max_samples: Optional[int] = None):
    """
    JSON文件记录生成器，用于流式加载
    
    Args:
        directory: 数据目录
        patterns: 文件匹配模式
        workspace_root: 工作空间根目录
        strict: 严格模式
        max_samples: 最大样本数量，如果提供，则只返回指定数量的记录
    
    Yields:
        Dict[str, Any]: 数据记录
    """
    dir_path = Path(directory)
    
    if workspace_root:
        root = Path(workspace_root)
        if not _is_subpath(dir_path, root):
            raise PermissionError(f"Directory '{dir_path}' is outside workspace root '{root}'")

    patterns = patterns or DEFAULT_PATTERNS
    files = set()
    for pat in patterns:
        files.update(dir_path.glob(pat))
    
    # 自然排序
    sorted_files = sorted(files, key=lambda p: _natural_key(p.name))
    
    count = 0
    for file_path in sorted_files:
        for record in _load_json_records(file_path, strict):
            yield record
            count += 1
            if max_samples is not None and count >= max_samples:
                return


class HFDataset:
    """
    HuggingFace Datasets兼容的数据集封装类
    
    提供便捷的数据查询、搜索和预处理功能
    """
    
    def __init__(self, dataset: Dataset):
        self._dataset = dataset
    
    def __iter__(self):
        return iter(self._dataset)
    
    def __len__(self) -> int:
        return len(self._dataset)
    
    def __getitem__(self, idx):
        """支持下标访问"""
        return self._dataset[idx]
    
    def find_first(self, key: str, value: Any) -> Optional[Dict[str, Any]]:
        """查找第一个匹配的记录"""
        _ensure_str(key, "key")
        for rec in self._dataset:
            if isinstance(rec, dict) and rec.get(key) == value:
                return rec
        return None
    
    def find_all(self, key: str, value: Any) -> List[Dict[str, Any]]:
        """查找所有匹配的记录"""
        _ensure_str(key, "key")
        return [rec for rec in self._dataset if isinstance(rec, dict) and rec.get(key) == value]
    
    def search_text(self, keys: Sequence[str], query: str, case_sensitive: bool = False) -> List[Dict[str, Any]]:
        """
        在指定字段中搜索文本
        
        Args:
            keys: 要搜索的字段名列表
            query: 搜索查询
            case_sensitive: 是否区分大小写
        
        Returns:
            List[Dict[str, Any]]: 匹配的记录列表
        """
        if not isinstance(keys, (list, tuple)) or not keys:
            raise TypeError("keys must be a non-empty sequence of field names")
        q = _ensure_str(query, "query")
        if not case_sensitive:
            q = q.lower()
        
        results = []
        for rec in self._dataset:
            if not isinstance(rec, dict):
                continue
            for k in keys:
                v = rec.get(k)
                if isinstance(v, str):
                    hay = v if case_sensitive else v.lower()
                    if q in hay:
                        results.append(rec)
                        break
        return results
    
    @classmethod
    def from_directory(
        cls,
        directory: str,
        patterns: Optional[Sequence[str]] = None,
        workspace_root: Optional[str] = None,
        strict: bool = False,
        streaming: bool = False,
        max_samples: Optional[int] = None,
    ) -> "HFDataset":
        """
        从目录创建数据集实例
        
        Args:
            directory: 数据目录
            patterns: 文件匹配模式
            workspace_root: 工作空间根目录
            strict: 严格模式
            streaming: 流式模式（适合大数据集）
            max_samples: 最大样本数量，如果提供，则只加载指定数量的记录
        
        Returns:
            HFDataset: 数据集实例
        """
        # 创建数据集
        ds = Dataset.from_generator(
            json_files_generator,
            gen_kwargs={
                "directory": directory,
                "patterns": patterns,
                "workspace_root": workspace_root,
                "strict": strict,
                "max_samples": max_samples
            },
            streaming=streaming
        )
        return cls(ds)
    
    def save_to_disk(self, path: str):
        """保存数据集到磁盘"""
        self._dataset.save_to_disk(path)
    
    @classmethod
    def load_from_disk(cls, path: str) -> "HFDataset":
        """从磁盘加载数据集"""
        return cls(Dataset.load_from_disk(path))
    
    def prepare_for_training(self, tokenizer, max_length=128):
        """
        为训练预处理数据（如分词）
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
        
        Returns:
            self: 返回自身以便链式调用
        """
        def tokenize_function(examples):
            return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=max_length)
        
        self._dataset = self._dataset.map(tokenize_function, batched=True)
        return self
    
    def get_hf_dataset(self) -> Dataset:
        """获取原始HuggingFace Dataset对象"""
        return self._dataset
    
    def push_to_hub(self, repo_id: str, **kwargs):
        """上传数据集到Hugging Face Hub"""
        self._dataset.push_to_hub(repo_id, **kwargs)
    
    def find_by_problem_id(self, problem_id: str) -> Optional[Dict[str, Any]]:
        """根据problem_id查找题目"""
        return self.find_first("problem_id", problem_id)
    
    def find_by_difficulty(self, difficulty: str) -> List[Dict[str, Any]]:
        """根据难度查找题目"""
        return self.find_all("difficulty", difficulty)
    
    def find_with_solution(self) -> List[Dict[str, Any]]:
        """查找有解答的题目"""
        return [rec for rec in self._dataset 
                if isinstance(rec, dict) and rec.get("solution")]
    
    def find_with_code_files(self) -> List[Dict[str, Any]]:
        """查找有代码文件的题目"""
        return [rec for rec in self._dataset 
                if isinstance(rec, dict) and rec.get("code_files")]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        total = len(self._dataset)
        with_solution = len(self.find_with_solution())
        with_code = len(self.find_with_code_files())
        
        # 统计难度分布
        difficulty_counts = {}
        for rec in self._dataset:
            if isinstance(rec, dict):
                diff = rec.get("difficulty", "Unknown")
                difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1
        
        # 统计分类分布
        category_counts = {}
        for rec in self._dataset:
            if isinstance(rec, dict):
                cat = rec.get("category", "Unknown")
                category_counts[cat] = category_counts.get(cat, 0) + 1
        
        return {
            "total_problems": total,
            "with_solution": with_solution,
            "with_code_files": with_code,
            "difficulty_distribution": difficulty_counts,
            "category_distribution": category_counts
        }
    
    def create_training_prompts(self, mode: str = "problem_to_solution") -> List[Dict[str, str]]:
        """
        创建训练提示
        
        Args:
            mode: 训练模式
                - "problem_to_solution": 题目 -> 题解 (推荐，数据完整)
                - "solution_to_code": 题目+题解 -> 代码 (需要外部代码生成器)
                - "problem_to_code": 题目 -> 代码 (需要外部代码生成器)
                - "code_analysis": 题目 -> 代码分析 (分析validator/generator)
        
        Returns:
            List[Dict[str, str]]: 训练样本列表
        """
        prompts = []
        
        for rec in self._dataset:
            if not isinstance(rec, dict):
                continue
                
            problem_id = rec.get("problem_id", "unknown")
            title = rec.get("title", "")
            description = rec.get("description", "")
            input_spec = rec.get("input_spec", "")
            output_spec = rec.get("output_spec", "")
            sample_tests = rec.get("sample_tests", "")
            solution = rec.get("solution", [])
            code_files = rec.get("code_files", {})
            
            # 构建题目描述
            problem_text = f"Problem ID: {problem_id}\n"
            if title:
                problem_text += f"Title: {title}\n"
            if description:
                problem_text += f"Description:\n{description}\n"
            if input_spec:
                problem_text += f"Input Specification:\n{input_spec}\n"
            if output_spec:
                problem_text += f"Output Specification:\n{output_spec}\n"
            if sample_tests:
                problem_text += f"Sample Tests:\n{sample_tests}\n"
            
            if mode == "solution_to_code":
                # 题目 + 题解 -> 代码
                if solution and code_files:
                    solution_text = "\n".join(solution) if isinstance(solution, list) else str(solution)
                    prompt = f"{problem_text}\n\nSolution Approach:\n{solution_text}\n\nPlease write a C++ solution for this problem:"
                    
                    # 尝试找到最接近solution的代码文件作为目标
                    target_code = None
                    target_file_type = None
                    
                    # 优先选择solution文件，然后是main，最后选择generator
                    for file_name in ["solution", "main", "generator"]:
                        if file_name in code_files and code_files[file_name]:
                            file_info = code_files[file_name]
                            if file_info and file_info.get("code"):
                                target_code = file_info["code"]
                                target_file_type = file_info.get("type", file_name)
                                break
                    
                    # 如果找到了目标代码，添加到训练样本
                    if target_code:
                        prompts.append({
                            "prompt": prompt,
                            "target": target_code,
                            "problem_id": problem_id,
                            "mode": mode,
                            "file_type": target_file_type
                        })
            
            elif mode == "problem_to_solution":
                # 题目 -> 题解
                if solution:
                    solution_text = "\n".join(solution) if isinstance(solution, list) else str(solution)
                    prompt = f"{problem_text}\n\nPlease provide a solution approach for this problem:"
                    prompts.append({
                        "prompt": prompt,
                        "target": solution_text,
                        "problem_id": problem_id,
                        "mode": mode
                    })
            
            elif mode == "problem_to_code":
                # 题目 -> 代码
                if code_files:
                    # 尝试找到最接近solution的代码文件作为目标
                    target_code = None
                    target_file_type = None
                    
                    # 优先选择solution文件，然后是main，最后选择generator
                    for file_name in ["solution", "main", "generator"]:
                        if file_name in code_files and code_files[file_name]:
                            file_info = code_files[file_name]
                            if file_info and file_info.get("code"):
                                target_code = file_info["code"]
                                target_file_type = file_info.get("type", file_name)
                                break
                    
                    # 如果找到了目标代码，添加到训练样本
                    if target_code:
                        prompt = f"{problem_text}\n\nPlease write a C++ solution for this problem:"
                        prompts.append({
                            "prompt": prompt,
                            "target": target_code,
                            "problem_id": problem_id,
                            "mode": mode,
                            "file_type": target_file_type
                        })
            
            elif mode == "code_analysis":
                # 题目 -> 代码分析 (分析validator/generator)
                if code_files:
                    # 选择一个代码文件进行分析
                    target_file = None
                    for file_name in ["validator", "generator", "main", "solution"]:
                        if file_name in code_files:
                            target_file = file_name
                            break
                    
                    if target_file:
                        file_info = code_files[target_file]
                        if file_info:  # 确保file_info不为None
                            code = file_info.get("code", "")
                            file_type = file_info.get("type", target_file)
                        
                        prompt = f"{problem_text}\n\nAnalyze the following {file_type} code and explain its purpose and functionality:"
                        
                        prompts.append({
                            "prompt": prompt,
                            "target": code,
                            "problem_id": problem_id,
                            "mode": mode,
                            "file_type": file_type
                        })
        
        return prompts


# 测试代码
if __name__ == "__main__":
    # 示例用法
    workspace = "/root/autodl-tmp/code-generator"
    data_dir = str(Path(workspace) / "dataset")

    # 创建数据集（非流式模式，便于测试）
    ds = HFDataset.from_directory(
        directory=data_dir,
        patterns=["problemset_batch_*.json"],  # 使用新的数据文件
        workspace_root=workspace,
        strict=False,
        streaming=False  # 非流式模式，便于统计
    )

    print(f"数据集创建成功，总记录数: {len(ds)}")
    
    # 获取统计信息
    stats = ds.get_statistics()
    print(f"\n数据集统计:")
    print(f"  总题目数: {stats['total_problems']}")
    print(f"  有解答的题目: {stats['with_solution']}")
    print(f"  有代码文件的题目: {stats['with_code_files']}")
    print(f"  难度分布: {stats['difficulty_distribution']}")
    print(f"  分类分布: {stats['category_distribution']}")
    
    # 测试按problem_id查找
    sample = ds.find_by_problem_id("1/A")
    if sample:
        print(f"\n找到题目 1/A: {sample.get('title', 'No title')}")
    
    # 测试按难度查找
    easy_problems = ds.find_by_difficulty("Easy")
    print(f"\n简单题目数量: {len(easy_problems)}")
    
    # 测试文本搜索
    results = ds.search_text(["title", "description"], "Theatre")
    print(f"搜索'Theatre'找到 {len(results)} 条记录")
    
    # 创建训练提示
    print(f"\n创建训练提示...")
    prompts_problem_to_solution = ds.create_training_prompts("problem_to_solution")
    prompts_code_analysis = ds.create_training_prompts("code_analysis")
    
    print(f"  题目->题解 模式: {len(prompts_problem_to_solution)} 个样本")
    print(f"  代码分析 模式: {len(prompts_code_analysis)} 个样本")
    
    # 显示示例
    if prompts_problem_to_solution:
        example = prompts_problem_to_solution[0]
        print(f"\n示例训练样本 (题目->题解):")
        print(f"  题目ID: {example['problem_id']}")
        print(f"  模式: {example['mode']}")
        print(f"  提示长度: {len(example['prompt'])} 字符")
        print(f"  目标题解长度: {len(example['target'])} 字符")
    
    if prompts_code_analysis:
        example = prompts_code_analysis[0]
        print(f"\n示例训练样本 (代码分析):")
        print(f"  题目ID: {example['problem_id']}")
        print(f"  模式: {example['mode']}")
        print(f"  文件类型: {example.get('file_type', 'Unknown')}")
        print(f"  提示长度: {len(example['prompt'])} 字符")
        print(f"  目标代码长度: {len(example['target'])} 字符")
    
    # 保存数据集（可选）
    # save_path = "processed_dataset"
    # ds.save_to_disk(save_path)
    # print(f"\n数据集已保存到 {save_path}")
