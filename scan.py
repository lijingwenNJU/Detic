import os

def find_large_files(directory, size_limit_mb=100):
    size_limit_bytes = size_limit_mb * 1024 * 1024
    print(f"🔍 正在扫描目录：{directory}，查找超过 {size_limit_mb}MB 的文件...\n")

    for root, dirs, files in os.walk(directory):
        for file in files:
            filepath = os.path.join(root, file)
            try:
                filesize = os.path.getsize(filepath)
                if filesize > size_limit_bytes:
                    print(f"📁 {filepath} — {filesize / (1024 * 1024):.2f} MB")
            except Exception as e:
                print(f"⚠️ 无法访问文件：{filepath}，错误：{e}")

# 使用当前目录作为扫描起点
if __name__ == "__main__":
    find_large_files(".")

