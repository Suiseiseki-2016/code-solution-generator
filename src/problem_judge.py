import os
import json
import tempfile
import subprocess
import time
import shutil
from typing import Dict, Any, List, Optional, Tuple, Literal
from src.cpp_compiler import compile_cpp
from src.data_generator import generate_data, save_code_to_file, generate_output

# 定义判题结果类型
JudgementResult = Literal["Right", "Compile Error", "Wrong"]

def problem_judge(problem_data: Dict[str, Any], usr_code: str) -> JudgementResult:
    """
    判断用户提交的代码是否正确解决了问题
    
    Args:
        problem_data: 问题数据字典
        usr_code: 用户提交的代码
        
    Returns:
        判题结果: "Right", "Compile Error", 或 "Wrong"
    """
    # 创建临时目录用于测试
    with tempfile.TemporaryDirectory() as temp_dir:
        # 生成测试数据和标准答案，同时生成用户代码的输出
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

        generate_data(problem_data, temp_dir)
        generate_data(problem_data, temp_dir, usr_code)
        
        # 获取测试数据目录
        test_data_dir = os.path.join(temp_dir, "test_data")
        if not os.path.exists(test_data_dir):
            print(f"测试数据目录 {test_data_dir} 不存在")
            return "Wrong"
        
        # 查找所有输入文件
        input_files = [f for f in os.listdir(test_data_dir) if f.startswith("input_") and f.endswith(".txt")]
        input_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))  # 按数字顺序排序
        
        if not input_files:
            print("没有找到测试数据文件")
            return "Wrong"
        
        # 比较标准答案和用户输出
        for input_file in input_files:
            input_path = os.path.join(test_data_dir, input_file)
            answer_file = input_file.replace("input_", "answer_")
            output_file = input_file.replace("input_", "output_")
            
            answer_path = os.path.join(test_data_dir, answer_file)
            output_path = os.path.join(test_data_dir, output_file)
            
            if not os.path.exists(answer_path):
                print(f"找不到标准答案文件: {answer_path}")
                continue
                
            if not os.path.exists(output_path):
                print(f"找不到用户输出文件: {output_path}")
                return "Wrong"
            
            try:
                # 比较标准答案和用户输出
                with open(answer_path, 'r') as answer_file, open(output_path, 'r') as user_file:
                    expected_lines = [line.strip() for line in answer_file.readlines()]
                    user_lines = [line.strip() for line in user_file.readlines()]
                    
                    # 移除空行
                    expected_lines = [line for line in expected_lines if line]
                    user_lines = [line for line in user_lines if line]
                    
                    if expected_lines != user_lines:
                        print(f"测试用例 {input_file} 输出不匹配")
                        print(f"期望输出: {expected_lines}")
                        print(f"用户输出: {user_lines}")
                        return "Wrong"
            
            except Exception as e:
                print(f"比较输出时出错: {str(e)}")
                return "Wrong"
        
        # 所有测试用例都通过
        return "Right"

def detailed_judge(example: Dict[str, Any], response: str) -> Dict[str, Any]:
    """
    详细评判生成的代码
    
    Args:
        example: 训练样本数据，包含问题和目标代码
        response: 生成的代码
        
    Returns:
        Dict[str, Any]: 详细评判结果
    """
    # 初始化返回结果
    result = {
        "success": False,
        "compile_success": False,
        "runtime_success": False,
        "test_cases": [],
        "score": 0.0,
        "error": "",
        "details": {}
    }
    
    # 检查响应是否有效
    if not response or len(response.strip()) == 0:
        result["error"] = "生成的代码为空"
        return result
    
    # 提取标准代码和问题数据
    problem_data = example.get("problem_data", {})
    if not problem_data:
        result["error"] = "样本数据中缺少问题数据"
        return result
    
    # 使用problem_judge获取基础判定
    judge_result = problem_judge(problem_data, response)
    
    # 设置基本结果
    result["success"] = (judge_result == "Right")
    result["compile_success"] = (judge_result != "Compile Error")
    result["runtime_success"] = (judge_result == "Right")
    
    # 计算评分 (0.0 - 1.0)
    if judge_result == "Right":
        result["score"] = 1.0
    elif judge_result == "Compile Error":
        result["score"] = 0.0
    else:
        result["score"] = 0.1  # 编译成功但结果不正确
    
    # 添加代码长度评价
    code_length = len(response)
    result["details"]["code_length"] = code_length
    
    # 添加代码质量评价
    quality_score = min(1.0, 500.0 / max(1, code_length)) if code_length > 0 else 0.0
    result["details"]["quality_score"] = quality_score
    
    return result


def save_evaluation_result(problem_id: str, results: Dict[str, Any], response: str = None, filename: str = None) -> str:
    """
    保存评估结果到文件
    
    Args:
        problem_id: 问题ID
        results: 评估结果
        response: 生成的代码响应
        filename: 文件名，如果不提供则自动生成
        
    Returns:
        str: 保存的文件路径
    """
    # 创建输出目录
    output_dir = os.path.join("evaluation_results", problem_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成文件名
    if filename is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_results_{timestamp}.json"
    
    # 构建完整路径
    filepath = os.path.join(output_dir, filename)
    
    # 添加元数据
    results["problem_id"] = problem_id
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    
    if response:
        # 保存响应到单独文件
        response_file = os.path.join(output_dir, f"response_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        with open(response_file, 'w', encoding='utf-8') as f:
            f.write(response)
        results["response_file"] = response_file
    
    # 保存结果
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"评估结果已保存到: {filepath}")
    return filepath


def calculate_reward(
    problem_data: Dict[str, Any],
    usr_code: str,
    time_weight: float = 0.3,
    length_weight: float = 0.1
) -> Tuple[float, Dict[str, float]]:
    """
    计算PPO训练的奖励值
    
    Args:
        problem_data: 问题数据
        usr_code: 生成的代码
        time_weight: 运行时间奖励权重
        length_weight: 代码长度奖励权重
        
    Returns:
        (总奖励, 奖励分量字典)
    """
    # 初始判题
    result = problem_judge(problem_data, usr_code)
    base_reward = 1.0 if result == "Right" else -1.0
    
    # 运行时间测量
    start_time = time.time()
    _ = problem_judge(problem_data, usr_code)  # 二次执行以测量时间
    exec_time = time.time() - start_time
    
    # 代码长度惩罚
    code_length = len(usr_code)
    
    # 标准化奖励分量
    time_norm = max(0, 1 - exec_time / 10)  # 假设10秒为最大合理时间
    length_norm = max(0, 1 - code_length / 5000)  # 假设5000字符为最大合理长度
    
    # 组合奖励
    reward_components = {
        "correctness": base_reward,
        "time": time_weight * time_norm,
        "length": length_weight * length_norm
    }
    total_reward = sum(reward_components.values())
    
    return total_reward, reward_components


if __name__ == "__main__":
    # 示例用法
    problem_data = {
        "problem_id": "1000/E",
        "title": "E. We Need More Bosses",
        "difficulty": "Easy",
        "category": "Algorithm",
        "time_limit": "time limit per test2 seconds",
        "memory_limit": "memory limit per test256 megabytes",
        "input_spec": "InputThe first line contains two integers nn and mm (2≤n≤3⋅1052≤n≤3⋅105, n−1≤m≤3⋅105n−1≤m≤3⋅105) — the number of locations and passages, respectively.Then mm lines follow, each containing two integers xx and yy (1≤x,y≤n1≤x,y≤n, x≠yx≠y) describing the endpoints of one of the passages.It is guaranteed that there is no pair of locations directly connected by two or more passages, and that any location is reachable from any other location.",
        "output_spec": "OutputPrint one integer — the maximum number of bosses your friend can place, considering all possible choices for ss and tt.",
        "sample_tests": "ExamplesInputCopy5 51 22 33 14 15 2OutputCopy2InputCopy4 31 24 33 2OutputCopy3",
        "description": "E. We Need More Bosses\n\ntime limit per test2 seconds\n\ntime limit per test\n\nmemory limit per test256 megabytes\n\nmemory limit per test\n\ninputstandard input\n\noutputstandard output\n\nInputThe first line contains two integers nn and mm (2≤n≤3⋅1052≤n≤3⋅105, n−1≤m≤3⋅105n−1≤m≤3⋅105) — the number of locations and passages, respectively.Then mm lines follow, each containing two integers xx and yy (1≤x,y≤n1≤x,y≤n, x≠yx≠y) describing the endpoints of one of the passages.It is guaranteed that there is no pair of locations directly connected by two or more passages, and that any location is reachable from any other location.\n\nOutputPrint one integer — the maximum number of bosses your friend can place, considering all possible choices for ss and tt.\n\nInputCopy5 51 22 33 14 15 2OutputCopy2InputCopy4 31 24 33 2OutputCopy3\n\nInputCopy5 51 22 33 14 15 2\n\nOutputCopy2\n\nInputCopy4 31 24 33 2\n\nOutputCopy3",
        "code_files": {
            "validator": {
                "code": "using namespace std;\nconst int MAX_N = 300000;\nint parent[MAX_N + 1];\nint find(int u) {\n    if (parent[u] != u)\n        parent[u] = find(parent[u]);\n    return parent[u];\n}\nint main(int argc, char* argv[]) {\n    registerValidation(argc, argv);\n    int n = inf.readInt(2, 300000, \"n\");\n    inf.readSpace();\n    int m = inf.readInt(n - 1, 300000, \"m\");\n    inf.readEoln();\n    for (int i = 1; i <= n; ++i) parent[i] = i;\n    int components = n;\n    set<pair<int, int>> edges;\n    for (int i = 0; i < m; ++i) {\n        int x = inf.readInt(1, n, \"x\");\n        inf.readSpace();\n        int y = inf.readInt(1, n, \"y\");\n        inf.readEoln();\n        ensuref(x != y, \"Self-loops are not allowed: edge %d connects a node to itself\", i + 2);\n        int a = min(x, y);\n        int b = max(x, y);\n        ensuref(edges.count({a, b}) == 0, \"Duplicate edge between %d and %d found at line %d\", a, b, i + 2);\n        edges.insert({a, b});\n        int px = find(x);\n        int py = find(y);\n        if (px != py) {\n            parent[px] = py;\n            components--;\n        }\n    }\n    ensuref(components == 1, \"Graph is not connected. Number of connected components: %d\", components);\n    inf.readEof();\n    return 0;\n}",
                "language": "C++",
                "type": "validator"
            },
            "generator": {
                "code": "using namespace std;\nint main(int argc, char* argv[]) {\n    registerGen(argc, argv, 1);\n    int n = opt<int>(\"n\");\n    int m = opt<int>(\"m\", -1); // Default m = n - 1\n    string type = opt<string>(\"type\", \"random\");\n    if (m == -1)\n        m = n - 1;\n    int max_edges = n * (n - 1) / 2;\n    m = min(m, max_edges); // Maximum possible m\n    m = max(m, n - 1); // Minimum possible m\n    vector<pair<int, int>> edges;\n    if (type == \"chain\") {\n        // Generate a chain\n        for (int i = 1; i < n; ++i) {\n            edges.push_back({i, i + 1});\n        }\n        // Add additional edges if needed\n        set<pair<int,int>> edge_set(edges.begin(), edges.end());\n        while (edges.size() < m) {\n            int u = rnd.next(1, n);\n            int v = rnd.next(1, n);\n            if (u == v) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back(p);\n        }\n    } else if (type == \"star\") {\n        // Generate a star centered at node 1\n        for (int i = 2; i <= n; ++i) {\n            edges.push_back({1, i});\n        }\n        // Add additional edges if needed\n        set<pair<int,int>> edge_set(edges.begin(), edges.end());\n        while (edges.size() < m) {\n            int u = rnd.next(2, n);\n            int v = rnd.next(2, n);\n            if (u == v) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back(p);\n        }\n    } else if (type == \"complete\") {\n        // Generate complete graph\n        if (m < max_edges) {\n            fprintf(stderr, \"Cannot generate complete graph with m = %d edges, max possible is %d\\n\", m, max_edges);\n            return 1;\n        }\n        for (int i = 1; i <= n && edges.size() < m; ++i)\n            for (int j = i + 1; j <= n && edges.size() < m; ++j) {\n                edges.push_back({i, j});\n            }\n    } else if (type == \"cycle\") {\n        // Generate a cycle\n        for (int i = 1; i <= n; ++i) {\n            edges.push_back({i, i % n + 1});\n        }\n        // Add additional edges if needed\n        set<pair<int,int>> edge_set(edges.begin(), edges.end());\n        while (edges.size() < m) {\n            int u = rnd.next(1, n);\n            int v = rnd.next(1, n);\n            if (u == v || abs(u - v) == 1 || abs(u - v) == n - 1) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back(p);\n        }\n    } else if (type == \"random\") {\n        // Generate a random connected graph\n        // First, create a random tree\n        vector<int> nodes(n);\n        for (int i = 0; i < n; ++i)\n            nodes[i] = i + 1;\n        shuffle(nodes.begin(), nodes.end());\n        for (int i = 1; i < n; ++i) {\n            int u = nodes[i];\n            int v = nodes[rnd.next(0, i - 1)];\n            edges.push_back({u, v});\n        }\n        set<pair<int, int>> edge_set;\n        for (auto e : edges)\n            edge_set.insert(minmax(e.first, e.second));\n        while (edges.size() < m) {\n            int u = rnd.next(1, n);\n            int v = rnd.next(1, n);\n            if (u == v) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back({u, v});\n        }\n    } else if (type == \"bridges\") {\n        // Generate graph with many bridges\n        // A simple chain will have n - 1 bridges\n        for (int i = 1; i < n; ++i) {\n            edges.push_back({i, i + 1});\n        }\n        // Add additional edges to reach m\n        set<pair<int,int>> edge_set(edges.begin(), edges.end());\n        while (edges.size() < m) {\n            int u = rnd.next(1, n);\n            int v = rnd.next(1, n);\n            if (abs(u - v) <= 1 || u == v) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back(p);\n        }\n    } else if (type == \"no_bridges\") {\n        // Generate a 2-edge-connected graph (e.g., a cycle)\n        // First, create a cycle\n        for (int i = 1; i <= n; ++i) {\n            edges.push_back({i, i % n + 1});\n        }\n        // Add additional edges if needed\n        set<pair<int,int>> edge_set(edges.begin(), edges.end());\n        while (edges.size() < m) {\n            int u = rnd.next(1, n);\n            int v = rnd.next(1, n);\n            if (u == v || abs(u - v) == 1 || abs(u - v) == n - 1) continue;\n            auto p = minmax(u, v);\n            if (edge_set.count(p)) continue;\n            edge_set.insert(p);\n            edges.push_back(p);\n        }\n    } else {\n        // Default to random connected graph\n        // Similar to \"random\" type\n    }\n    // Output the graph\n    printf(\"%d %d\\n\", n, m);\n    shuffle(edges.begin(), edges.end());\n    for (auto e : edges) {\n        printf(\"%d %d\\n\", e.first, e.second);\n    }\n    return 0;\n}",
                "language": "C++",
                "type": "generator"
            },
            "standard_solution": [
                {
                    "code": "#include <bits/stdc++.h>\nusing namespace std;\nconst int N = 3e5 + 1;\nvector<int> g[N], adj[N];\nstack<int> st;\nint num[N], low[N];\nint vis[N], cnt = 0;\nbool in[N];\nvoid dfs(int u, int p) {\n  num[u] = low[u] = ++cnt;\n  st.push(u);\n  in[u] = 1;\n  for (int v : g[u]) {\n    if (v == p) continue;\n    if (!num[v]) {\n      dfs(v, u);\n      low[u] = min(low[u], low[v]);\n    } else if (in[v])\n      low[u] = min(low[u], num[v]);\n  }\n  if (low[u] == num[u]) {\n    int v;\n    do {\n      v = st.top();\n      st.pop();\n      low[v] = low[u];\n      in[v] = 0;\n    } while (v != u);\n  }\n}\nint n, m, R;\nint h[N];\nvoid calc(int u, int p) {\n  if (h[R] < h[u]) R = u;\n  for (int v : adj[u]) {\n    if (v == p) continue;\n    h[v] = h[u] + 1;\n    calc(v, u);\n  }\n}\nint main() {\n  ios_base::sync_with_stdio(false);\n  cin.tie(0);\n  cin >> n >> m;\n  while (m--) {\n    int x, y;\n    cin >> x >> y;\n    g[x].push_back(y);\n    g[y].push_back(x);\n  }\n  dfs(1, 1);\n  for (int i = 1; i <= n; ++i)\n    for (int u : g[i]) {\n      if (low[u] == low[i]) continue;\n      adj[low[i]].push_back(low[u]);\n    }\n  calc(1, 1);\n  h[R] = 0;\n  calc(R, R);\n  cout << h[R] << endl;\n}\n",
                    "language": "cpp"
                }
            ],
            "generator_cmd": "# Small test cases\n./gen -n 2 -m 1 -type chain\n./gen -n 2 -m 1 -type star\n./gen -n 2 -m 1 -type random\n\n./gen -n 5 -m 4 -type chain\n./gen -n 5 -m 4 -type star\n./gen -n 5 -m 5 -type cycle\n./gen -n 5 -m 5 -type no_bridges\n./gen -n 5 -m 7 -type random\n\n# Medium test cases\n./gen -n 100 -m 99 -type chain\n./gen -n 100 -m 99 -type star\n./gen -n 100 -m 100 -type cycle\n./gen -n 100 -m 99 -type bridges\n./gen -n 100 -m 100 -type no_bridges\n./gen -n 100 -m 200 -type random\n\n# Large test cases\n./gen -n 100000 -m 99999 -type chain\n./gen -n 100000 -m 99999 -type star\n./gen -n 100000 -m 100000 -type cycle\n./gen -n 775 -m 300000 -type complete  # Since n(n-1)/2 >= 300000 when n >= 775\n./gen -n 100000 -m 299999 -type random\n./gen -n 100000 -m 100000 -type no_bridges\n./gen -n 100000 -m 100000 -type bridges\n\n# Max size test cases\n./gen -n 300000 -m 299999 -type chain\n./gen -n 300000 -m 299999 -type star\n./gen -n 775 -m 300000 -type complete\n./gen -n 300000 -m 300000 -type random\n./gen -n 300000 -m 300000 -type bridges\n./gen -n 300000 -m 300000 -type no_bridges\n\n# Additional random test cases\n./gen -n 50000 -m 100000 -type random\n./gen -n 200000 -m 250000 -type random\n./gen -n 10000 -m 10000 -type cycle\n./gen -n 10000 -m 9999 -type bridges\n./gen -n 50000 -m 75000 -type random\n./gen -n 100000 -m 199999 -type random\n./gen -n 300000 -m 299999 -type bridges\n./gen -n 300000 -m 450000 -type random  # Note m adjusted in code to max possible\n\n# Edge cases\n./gen -n 2 -m 1 -type chain\n./gen -n 2 -m 1 -type no_bridges\n./gen -n 2 -m 1 -type random\n\n# Graphs with many bridges\n./gen -n 99999 -m 99998 -type chain\n./gen -n 1000 -m 999 -type chain\n"
        },
        "solution": [
            "The problem requires finding the maximum number of bridges that can be part of a single path in a graph. The solution involves constructing a **bridge tree**, where each node represents a 2-edge-connected component of the original graph, and edges represent bridges. The maximum number of bridges in any path corresponds to the **diameter of the bridge tree**.\n\n**Core Steps:**\n1. **Identify Bridges:** Use Tarjan's algorithm to detect bridges in the graph via a DFS traversal, tracking discovery times and low values to determine edges that disconnect the graph when removed.\n2. **Bridge Tree Construction:** Collapse all 2-edge-connected components into single nodes. For each bridge, connect its endpoints in the bridge tree using a union-find data structure to group components.\n3. **Calculate Diameter:** Perform BFS (or DFS) twice on the bridge tree to find the longest path between any two nodes, which gives the maximum number of bridges in a single path.\n\nThe answer is the diameter of the bridge tree, representing the maximum number of bridges in a path."
        ]
    }

    test_code = "#include bits/stdc++.h>\nusing namespace std;\nconst int N = 3e5 + 1;\nvector<int> g[N], adj[N];\nstack<int> st;\nint num[N], low[N];\nint vis[N], cnt = 0;\nbool in[N];\nvoid dfs(int u, int p) {\n  num[u] = low[u] = ++cnt;\n  st.push(u);\n  in[u] = 1;\n  for (int v : g[u]) {\n    if (v == p) continue;\n    if (!num[v]) {\n      dfs(v, u);\n      low[u] = min(low[u], low[v]);\n    } else if (in[v])\n      low[u] = min(low[u], num[v]);\n  }\n  if (low[u] == num[u]) {\n    int v;\n    do {\n      v = st.top();\n      st.pop();\n      low[v] = low[u];\n      in[v] = 0;\n    } while (v != u);\n  }\n}\nint n, m, R;\nint h[N];\nvoid calc(int u, int p) {\n  if (h[R] < h[u]) R = u;\n  for (int v : adj[u]) {\n    if (v == p) continue;\n    h[v] = h[u] + 1;\n    calc(v, u);\n  }\n}\nint main() {\n  ios_base::sync_with_stdio(false);\n  cin.tie(0);\n  cin >> n >> m;\n  while (m--) {\n    int x, y;\n    cin >> x >> y;\n    g[x].push_back(y);\n    g[y].push_back(x);\n  }\n  dfs(1, 1);\n  for (int i = 1; i <= n; ++i)\n    for (int u : g[i]) {\n      if (low[u] == low[i]) continue;\n      adj[low[i]].push_back(low[u]);\n    }\n  calc(1, 1);\n  h[R] = 0;\n  calc(R, R);\n  cout << h[R] << endl;\n}\n"
    
    # 测试生成测试数据
    test_data_result = problem_judge(problem_data, test_code)
    print(test_data_result)
