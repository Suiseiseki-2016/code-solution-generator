import os
import subprocess
import re
from typing import Optional, List


def add_standard_headers(source_code: str) -> str:
    """
    添加可能缺少的标准头文件
    
    Args:
        source_code: C++ 源代码
        
    Returns:
        str: 添加了标准头文件的源代码
    """
    # 检查是否已经包含所需的标准头文件
    has_numeric = "#include <numeric>" in source_code
    has_algorithm = "#include <algorithm>" in source_code
    has_functional = "#include <functional>" in source_code
    
    # 要添加的头文件列表
    headers_to_add = []
    if not has_numeric and "accumulate" in source_code:
        headers_to_add.append("#include <numeric>")
    if not has_algorithm and any(x in source_code for x in ["sort(", "min(", "max("]):
        headers_to_add.append("#include <algorithm>")
    if not has_functional:
        headers_to_add.append("#include <functional>")
    
    if not headers_to_add:
        return source_code
    
    # 找到合适的位置添加头文件
    # 优先在其他 #include 之后
    lines = source_code.split("\n")
    last_include_idx = -1
    for i, line in enumerate(lines):
        if line.strip().startswith("#include"):
            last_include_idx = i
    
    if last_include_idx >= 0:
        # 在最后一个 #include 之后插入
        for header in headers_to_add:
            last_include_idx += 1
            lines.insert(last_include_idx, header)
    else:
        # 如果没有找到 #include，则在文件开头添加
        for i, header in enumerate(headers_to_add):
            lines.insert(i, header)
    
    return "\n".join(lines)


def compile_cpp(
    source_file: str,
    output_file: str,
    include_testlib: bool = True,
    compiler_path: str = "g++",
) -> bool:
    """
    编译 C++ 源代码文件

    :param source_file: 输入的 C++ 源文件路径
    :param output_file: 输出的可执行文件路径
    :param include_dirs: 额外的头文件目录列表
    :param compiler_path: 编译器路径（默认为 g++）
    :return: 编译是否成功
    """
    if not os.path.exists(source_file):
        print(f"Error: Source file not found: {source_file}")
        return False
        
    # 添加缺少的标准头文件
    try:
        with open(source_file, 'r') as f:
            source_code = f.read()
        
        # 添加可能缺少的标准头文件
        modified_source = add_standard_headers(source_code)
        
        # 如果有修改，写回文件
        if modified_source != source_code:
            with open(source_file, 'w') as f:
                f.write(modified_source)
            print(f"已为 {source_file} 添加必要的标准头文件")
    except Exception as e:
        print(f"处理头文件时出错: {e}")

    # 构建编译命令
    command = [compiler_path, source_file, "-o", output_file]

    sources_dir = os.environ.get("CODE_GENERATOR_SOURCES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sources"))
    command.extend(["-I", sources_dir])
    if include_testlib:
        command.extend(["-include", "testlib.h"])

    # 添加额外参数
    # 如果需要链接 testlib.h，可以手动添加到 include_dirs 参数中

    # 执行编译
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )

        if result.returncode != 0:
            print(f"Compilation failed with error:\n{result.stderr}")
            return False

        print(f"Successfully compiled {source_file} to {output_file}")
        return True

    except Exception as e:
        print(f"Error during compilation: {str(e)}")
        return False


if __name__ == "__main__":
    # 示例用法
    compile_cpp(
        source_file="./tmp/test.cpp",
        output_file="./tmp/test",
        include_dirs=["./sources"],
    )
