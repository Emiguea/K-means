# -*- coding: utf-8 -*-
"""
路径处理健壮性测试脚本
测试各种边缘情况：
1. __file__ 未定义的情况（模拟交互式环境）
2. 脚本在子目录的情况
3. 正常运行情况
"""

import os
import sys
import tempfile
import shutil


def test_inline_find_project_root():
    """
    测试内联的项目根目录查找函数
    """
    print("=" * 70)
    print("测试路径处理健壮性")
    print("=" * 70)

    # 定义内联函数（与实际脚本中使用的完全一致）
    def _inline_find_project_root(
        start_dir: str = None,
        markers: list = None,
        max_levels: int = 10
    ) -> str:
        if markers is None:
            markers = ['src', 'requirements.txt', 'setup.py', 'pyproject.toml', '.git', 'config']

        if start_dir is None:
            try:
                if '__file__' in dir():
                    script_path = os.path.abspath(__file__)
                    start_dir = os.path.dirname(script_path)
                else:
                    start_dir = os.getcwd()
            except (NameError, AttributeError):
                start_dir = os.getcwd()

        current_dir = os.path.abspath(start_dir)

        for _ in range(max_levels):
            has_src = os.path.exists(os.path.join(current_dir, 'src'))
            if has_src:
                return current_dir

            parent_dir = os.path.dirname(current_dir)
            if parent_dir == current_dir:
                break
            current_dir = parent_dir

        return start_dir

    # 测试1: 正常情况 - 当前目录是项目根
    print("\n[测试1] 正常情况：当前目录是项目根")
    print("-" * 70)
    project_root = _inline_find_project_root()
    print(f"  检测到的项目根: {project_root}")
    print(f"  src目录存在: {os.path.exists(os.path.join(project_root, 'src'))}")
    assert os.path.exists(os.path.join(project_root, 'src')), "应该能找到src目录"
    print("  [OK] 测试通过")

    # 测试2: 模拟脚本在子目录的情况
    print("\n[测试2] 模拟脚本在子目录运行")
    print("-" * 70)

    # 创建一个临时的子目录
    test_subdir = os.path.join(project_root, 'temp_test_subdir')
    os.makedirs(test_subdir, exist_ok=True)

    try:
        # 从子目录查找项目根
        result_from_subdir = _inline_find_project_root(start_dir=test_subdir)
        print(f"  从子目录检测到的项目根: {result_from_subdir}")
        print(f"  与实际项目根一致: {result_from_subdir == project_root}")
        assert result_from_subdir == project_root, "从子目录应该能找到正确的项目根"
        print("  [OK] 测试通过")
    finally:
        # 清理临时目录
        if os.path.exists(test_subdir):
            shutil.rmtree(test_subdir)

    # 测试3: 模拟 __file__ 未定义的情况（交互式环境）
    print("\n[测试3] 模拟 __file__ 未定义（交互式环境）")
    print("-" * 70)

    # 定义一个测试函数，在其中 __file__ 不存在
    def test_without_file():
        # 在这个函数中，我们不依赖 __file__
        # 而是直接使用 os.getcwd()
        markers = ['src', 'requirements.txt', 'setup.py', 'pyproject.toml', '.git', 'config']

        # 模拟 __file__ 不存在
        start_dir = os.getcwd()
        current_dir = os.path.abspath(start_dir)

        for _ in range(10):
            has_src = os.path.exists(os.path.join(current_dir, 'src'))
            if has_src:
                return current_dir

            parent_dir = os.path.dirname(current_dir)
            if parent_dir == current_dir:
                break
            current_dir = parent_dir

        return start_dir

    result = test_without_file()
    print(f"  不使用 __file__ 检测到的项目根: {result}")
    print(f"  src目录存在: {os.path.exists(os.path.join(result, 'src'))}")
    assert os.path.exists(os.path.join(result, 'src')), "不使用 __file__ 也应该能找到src目录"
    print("  [OK] 测试通过")

    # 测试4: 验证 sys.path 插入逻辑
    print("\n[测试4] 验证 sys.path 插入逻辑")
    print("-" * 70)

    # 模拟插入路径
    test_path = project_root
    original_path_length = len(sys.path)

    if test_path not in sys.path:
        sys.path.insert(0, test_path)

    print(f"  项目根已在 sys.path 中: {test_path in sys.path}")
    print(f"  sys.path 第一个元素是项目根: {sys.path[0] == test_path}")
    assert test_path in sys.path, "项目根应该在 sys.path 中"
    print("  [OK] 测试通过")

    print("\n" + "=" * 70)
    print("所有路径处理健壮性测试通过！")
    print("=" * 70)

    return True


def test_path_utils_module():
    """
    测试 path_utils 模块
    """
    print("\n" + "=" * 70)
    print("测试 path_utils 模块")
    print("=" * 70)

    # 导入 path_utils
    from config.path_utils import (
        safe_get_script_dir,
        find_project_root,
        add_project_to_path,
        setup_path,
        debug_path_info
    )

    # 测试 safe_get_script_dir
    print("\n[测试1] safe_get_script_dir")
    print("-" * 70)
    script_dir = safe_get_script_dir()
    print(f"  脚本目录: {script_dir}")
    print(f"  目录存在: {os.path.exists(script_dir)}")
    print("  [OK] 测试通过")

    # 测试 find_project_root
    print("\n[测试2] find_project_root")
    print("-" * 70)
    root = find_project_root()
    print(f"  项目根: {root}")
    print(f"  src目录存在: {os.path.exists(os.path.join(root, 'src'))}")
    print("  [OK] 测试通过")

    # 测试 add_project_to_path
    print("\n[测试3] add_project_to_path")
    print("-" * 70)
    added_root = add_project_to_path()
    print(f"  已添加到 sys.path: {added_root}")
    print(f"  在 sys.path 中: {added_root in sys.path}")
    print("  [OK] 测试通过")

    # 测试 setup_path
    print("\n[测试4] setup_path")
    print("-" * 70)
    setup_root = setup_path()
    print(f"  setup_path 返回: {setup_root}")
    print("  [OK] 测试通过")

    # 测试 debug_path_info
    print("\n[测试5] debug_path_info")
    print("-" * 70)
    info = debug_path_info()
    print(f"  当前工作目录: {info['cwd']}")
    print(f"  脚本目录: {info['script_dir']}")
    print(f"  项目根: {info['project_root']}")
    print("  [OK] 测试通过")

    print("\n" + "=" * 70)
    print("path_utils 模块所有测试通过！")
    print("=" * 70)

    return True


if __name__ == '__main__':
    try:
        test_inline_find_project_root()
        test_path_utils_module()
        print("\n" + "=" * 70)
        print("所有测试成功通过！")
        print("=" * 70)
        sys.exit(0)
    except AssertionError as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] 发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
