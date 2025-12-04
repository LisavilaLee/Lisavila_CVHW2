import os
import argparse
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description="从 Hugging Face 镜像下载模型或数据集")
    
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="仓库ID (必需)"
    )
    
    parser.add_argument(
        "--local-dir",
        type=str,
        default="/storages/liweile/CV/",
        help="本地保存目录 (默认: /storages/liweile/CV/)"
    )
    
    parser.add_argument(
        "--repo-type",
        type=str,
        default="model",
        choices=["model", "dataset", "space"],
        help="仓库类型"
    )
    
    parser.add_argument(
        "--allow-patterns",
        type=str,
        default=None,
        help="允许下载的文件模式，支持通配符。未指定时下载整个仓库"
    )
    
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default="https://hf-mirror.com",
        help="Hugging Face 镜像端点 (默认: https://hf-mirror.com)"
    )
    
    args = parser.parse_args()
    
    # 1. 设置环境变量：镜像和高速传输
    os.environ["HF_ENDPOINT"] = args.hf_endpoint
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    
    # 2. 构建 huggingface-cli 命令
    print("正在尝试下载，请稍候...")
    print(f"仓库ID: {args.repo_id}")
    print(f"本地目录: {args.local_dir}")
    print(f"仓库类型: {args.repo_type}")
    if args.allow_patterns:
        print(f"文件模式: {args.allow_patterns}")
    else:
        print("文件模式: 整个仓库")
    print(f"镜像端点: {args.hf_endpoint}")
    print("高速传输: 已启用 (hf_transfer)")
    print()
    
    # 构建命令行参数
    cmd = ["huggingface-cli", "download"]
    
    # 添加仓库类型（如果是 dataset）
    if args.repo_type == "dataset":
        cmd.extend(["--repo-type", "dataset"])
    elif args.repo_type == "space":
        cmd.extend(["--repo-type", "space"])
    
    # 添加仓库ID
    cmd.append(args.repo_id)
    
    # 添加本地目录
    cmd.extend("--local-dir", args.local_dir)
    
    # 如果指定了文件模式，使用 --include 参数
    if args.allow_patterns:
        cmd.extend(["--include", args.allow_patterns])
    
    # 3. 执行下载命令
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=False,  # 显示实时输出
            text=True
        )
        print("\n下载成功！")
    except subprocess.CalledProcessError as e:
        error_msg = f"命令执行失败，退出码: {e.returncode}"
        print(f"\n下载失败: {error_msg}")
        print(f"执行的命令: {' '.join(cmd)}")
        
        # 检查是否是网络错误
        if e.returncode != 0:
            print("\n提示: 可能的问题：")
            print("1. 请确保已安装: pip install -U huggingface_hub hf_transfer")
            print("2. 网络连接是否正常")
            print("3. 镜像地址是否可访问")
            print("4. 仓库ID是否正确")
        
        sys.exit(1)
    except FileNotFoundError:
        print("\n错误: 未找到 huggingface-cli 命令")
        print("请先安装: pip install -U huggingface_hub hf_transfer")
        sys.exit(1)
    except Exception as e:
        error_msg = str(e)
        print(f"\n下载失败: {error_msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()