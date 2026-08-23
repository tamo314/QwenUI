import os
import sys
import time
import requests

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# URL options
URLS = {
    "1": ("https://huggingface.co/mradermacher/Huihui-Qwen3.8-27B-abliterated-i1-GGUF/resolve/main/Huihui-Qwen3.8-27B-abliterated.i1-IQ4_XS.gguf", "Huihui-Qwen3.8-27B-abliterated.i1-IQ4_XS.gguf"),
    "2": ("https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF/resolve/main/Huihui-Qwen3.8-27B-abliterated-Q3_K.gguf", "Huihui-Qwen3.8-27B-abliterated-Q3_K.gguf")
}

def download_with_progress(url, filename):
    dest_path = os.path.join(MODELS_DIR, filename)
    temp_path = dest_path + ".part"
    
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    downloaded = 0
    if os.path.exists(temp_path):
        downloaded = os.path.getsize(temp_path)
        headers["Range"] = f"bytes={downloaded}-"
        print(f"再開します: 既にダウンロード済み = {downloaded / (1024**3):.2f} GB")

    print(f"ダウンロード開始: {filename}")
    print(f"URL: {url}")
    
    response = requests.get(url, headers=headers, stream=True, timeout=30)
    
    if response.status_code == 416: # Range Not Satisfiable
        # Already fully downloaded or invalid
        print("ファイルは既に完全にダウンロードされているか、再開できません。新しく開始します。")
        downloaded = 0
        response = requests.get(url, stream=True, timeout=30)
        mode = "wb"
    elif response.status_code in [200, 206]:
        mode = "ab" if downloaded > 0 and response.status_code == 206 else "wb"
        if mode == "wb":
            downloaded = 0
    else:
        print(f"ダウンロード失敗: ステータスコード {response.status_code}")
        return False

    total_size = int(response.headers.get("content-length", 0)) + downloaded
    total_gb = total_size / (1024**3)
    
    chunk_size = 1024 * 1024 * 8 # 8MB
    start_time = time.time()
    last_print = 0

    with open(temp_path, mode) as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                
                now = time.time()
                if now - last_print > 2: # 2秒おきに進捗表示
                    last_print = now
                    elapsed = now - start_time
                    speed_mb = (downloaded / (1024**2)) / max(elapsed, 0.001)
                    percent = (downloaded / total_size * 100) if total_size > 0 else 0
                    print(f"[{percent:5.1f}%] {downloaded / (1024**3):.2f} / {total_gb:.2f} GB ({speed_mb:.1f} MB/s)")

    if os.path.exists(dest_path):
        os.remove(dest_path)
    os.rename(temp_path, dest_path)
    print(f"\nダウンロード完了！ 保存先: {dest_path}")
    return True

if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) > 1 else "1"
    url, filename = URLS.get(choice, URLS["1"])
    download_with_progress(url, filename)
