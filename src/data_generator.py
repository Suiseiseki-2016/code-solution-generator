import os
import json
import tempfile
import subprocess
import time
import shutil
from typing import Dict, Any, List, Optional, Tuple
from src.cpp_compiler import compile_cpp


def save_code_to_file(code: str, file_path: str) -> None:
    """
    将代码保存到指定文件中
    
    Args:
        code: 要保存的代码内容
        file_path: 目标文件路径
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as file:
        file.write(code)


def generate_input(problem_data: Dict[str, Any], temp_dir: str) -> None:
    generator = problem_data["code_files"]["generator"]
    save_code_to_file(generator["code"], temp_dir + "/gen.cpp")
    compile_cpp(temp_dir + "/gen.cpp", temp_dir + "/gen")
    gen_sh = problem_data["code_files"]["generator_cmd"]
    save_code_to_file(gen_sh, temp_dir + "/gen.sh")
    
    # 创建一个目录来存储测试数据
    test_data_dir = os.path.join(temp_dir, "test_data")
    os.makedirs(test_data_dir, exist_ok=True)
    
    # 读取gen.sh文件中的每一行命令
    with open(os.path.join(temp_dir, "gen.sh"), 'r') as f:
        commands = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    
    # 执行每一行命令并将输出保存到单独的文件中
    for i, cmd in enumerate(commands):
        output_file = os.path.join(test_data_dir, f"input_{i+1}.txt")
        with open(output_file, 'w') as out_file:
            result = subprocess.run(cmd, shell=True, stdout=out_file, stderr=subprocess.PIPE, cwd=temp_dir)
            if result.returncode != 0:
                print(f"命令执行失败: {cmd}")
                print(f"错误信息: {result.stderr.decode('utf-8')}")
    
    print(f"已生成 {len(commands)} 个测试数据文件到 {test_data_dir} 目录")
    
def generate_output(problem_data: Dict[str, Any], temp_dir: str, user_code: str = None) -> None:
    """
    编译并运行解决方案来生成每个测试数据的输出文件
    默认情况下，运行标准解决方案并将结果输出到 answer_.txt 文件
    如果提供了用户代码，则运行用户代码并将结果输出到 output_.txt 文件
    如果处理某个输入文件时出错，则删除该输入文件和对应的输出文件
    
    Args:
        problem_data: 问题数据字典
        temp_dir: 临时目录路径
        user_code: 可选的用户代码，如果提供则运行用户代码而非标准解决方案
    """
    # 确定是运行标准解决方案还是用户代码
    is_standard = user_code is None
    
    if is_standard:
        # 保存标准解决方案代码
        standard_code = problem_data["code_files"]["standard_solution"][0]
        code_path = os.path.join(temp_dir, "std.cpp")
        exe_path = os.path.join(temp_dir, "std")
        save_code_to_file(standard_code["code"], code_path)
        output_prefix = "answer_"  # 标准解决方案输出前缀为 answer_
    else:
        # 保存用户代码
        code_path = os.path.join(temp_dir, "user_solution.cpp")
        exe_path = os.path.join(temp_dir, "user_solution")
        save_code_to_file(user_code, code_path)
        output_prefix = "output_"  # 用户代码输出前缀为 output_
    
    # 编译解决方案
    try:
        compile_result = compile_cpp(code_path, exe_path, include_testlib=False)
        if not compile_result:
            print(f"编译{'标准' if is_standard else '用户'}解决方案失败")
            return
    except Exception as e:
        print(f"编译{'标准' if is_standard else '用户'}解决方案时出错: {str(e)}")
        return
    
    # 获取测试数据目录
    test_data_dir = os.path.join(temp_dir, "test_data")
    if not os.path.exists(test_data_dir):
        print(f"测试数据目录 {test_data_dir} 不存在")
        return
    
    # 创建输出目录
    output_dir = os.path.join(temp_dir, "test_data")
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找所有输入文件
    input_files = [f for f in os.listdir(test_data_dir) if f.startswith("input_") and f.endswith(".txt")]
    input_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))  # 按数字顺序排序
    
    if not input_files:
        print("没有找到测试数据文件")
        return
    
    # 记录成功处理的文件数量
    successful_files = 0
    failed_files = 0
    
    # 为每个输入文件生成对应的输出文件
    for input_file in input_files:
        input_path = os.path.join(test_data_dir, input_file)
        output_file = input_file.replace("input_", output_prefix)
        output_path = os.path.join(output_dir, output_file)
        
        # 运行解决方案，将输入重定向到程序，并将输出保存到文件
        try:
            with open(input_path, 'r') as in_file, open(output_path, 'w') as out_file:
                exe_name = os.path.basename(exe_path)
                result = subprocess.run(
                    [f"./{exe_name}"], 
                    stdin=in_file, 
                    stdout=out_file, 
                    stderr=subprocess.PIPE, 
                    cwd=temp_dir, 
                    timeout=10
                )
                if result.returncode != 0:
                    print(f"处理输入文件 {input_file} 时出错")
                    print(f"错误信息: {result.stderr.decode('utf-8')}")
                    # 删除出错的输入文件和对应的输出文件
                    if is_standard:  # 只有在运行标准解决方案时才删除输入文件
                        os.remove(input_path)
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    failed_files += 1
                else:
                    successful_files += 1
        except subprocess.TimeoutExpired:
            print(f"处理输入文件 {input_file} 时超时")
            # 删除超时的输入文件和对应的输出文件
            if is_standard:  # 只有在运行标准解决方案时才删除输入文件
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
            failed_files += 1
        except Exception as e:
            print(f"处理输入文件 {input_file} 时发生异常: {str(e)}")
            # 删除出错的输入文件和对应的输出文件
            if is_standard:  # 只有在运行标准解决方案时才删除输入文件
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
            failed_files += 1
    
    solution_type = "标准" if is_standard else "用户"
    print(f"已成功为 {successful_files} 个测试数据生成对应的{solution_type}输出文件到 {output_dir} 目录")
    if failed_files > 0:
        print(f"有 {failed_files} 个测试数据处理失败" + ("并已被删除" if is_standard else ""))
    
def generate_data(problem_data: Dict[str, Any], temp_dir: str, user_code: str = None) -> None:
    """
    生成问题的测试数据和输出文件
    
    Args:
        problem_data: 问题数据字典
        temp_dir: 临时目录路径
        user_code: 可选的用户代码，如果提供则会运行用户代码生成 output_.txt 文件
    """
    # 清空临时目录
    os.makedirs(temp_dir, exist_ok=True)
    
    # 生成输入数据
    generate_input(problem_data, temp_dir)
    
    # 生成标准答案输出（answer_.txt）
    generate_output(problem_data, temp_dir)
    
    # 如果提供了用户代码，则生成用户代码的输出（output_.txt）
    if user_code:
        generate_output(problem_data, temp_dir, user_code)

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
    
    # 测试生成测试数据
    output_dir = "./tmp"
    test_data_result = generate_data(problem_data, output_dir)
