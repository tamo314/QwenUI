import os
import sys
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

URL = "https://huggingface.co/mradermacher/Huihui-Qwen3.8-27B-abliterated-i1-GGUF/resolve/main/Huihui-Qwen3.8-27B-abliterated.i1-IQ4_XS.gguf"
FILENAME = "Huihui-Qwen3.8-27B-abliterated.i1-IQ4_XS.gguf"

def download_chunk(cdn_url, start_byte, end_byte, part_filename, progress_dict, thread_id):
    headers = {
        "Range": f"bytes={start_byte}-{end_byte}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }
    r = requests.get(cdn_url, headers=headers, stream=True, timeout=60)
    with open(part_filename, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024 * 2): # 2MB
            if chunk:
                f.write(chunk)
                progress_dict[thread_id] += len(chunk)

def main():
    dest_path = os.path.join(MODELS_DIR, FILENAME)
    print("==================================================", flush=True)
    print("並列マルチスレッド 高速ダウンローダー (8スレッド)", flush=True)
    print(f"対象: {FILENAME}", flush=True)
    print("==================================================", flush=True)

    # 1. リダイレクト先の最終CDN URLとサイズを取得
    r = requests.get(URL, stream=True, headers={"User-Agent": "Mozilla/5.0"})
    final_url = r.url
    total_size = int(r.headers.get("content-length", 0))
    r.close()

    total_gb = total_size / (1024**3)
    print(f"ファイルサイズ: {total_gb:.2f} GB ({total_size:,} bytes)", flush=True)
    print(f"CDN URL取得完了: {final_url[:70]}...", flush=True)

    num_threads = 8
    chunk_size = total_size // num_threads
    
    parts = []
    progress_dict = {i: 0 for i in range(num_threads)}
    futures = []

    start_time = time.time()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        for i in range(num_threads):
            start_byte = i * chunk_size
            end_byte = (i + 1) * chunk_size - 1 if i < num_threads - 1 else total_size - 1
            part_filename = os.path.join(MODELS_DIR, f"temp_{FILENAME}.part{i}")
            parts.append(part_filename)
            futures.append(
                executor.submit(download_chunk, final_url, start_byte, end_byte, part_filename, progress_dict, i)
            )

        while any(not f.done() for f in futures):
            time.sleep(3)
            total_downloaded = sum(progress_dict.values())
            elapsed = time.time() - start_time
            speed_mb = (total_downloaded / (1024**2)) / max(elapsed, 0.001)
            percent = (total_downloaded / total_size * 100) if total_size > 0 else 0
            dl_gb = total_downloaded / (1024**3)
            print(f"[{percent:5.1f}%] {dl_gb:.2f} / {total_gb:.2f} GB ({speed_mb:.1f} MB/s)", flush=True)

    for f in futures:
        f.result()

    print("\nすべての分割パーツのダウンロードが完了しました。結合中...", flush=True)
    with open(dest_path, "wb") as outfile:
        for p in parts:
            with open(p, "rb") as infile:
                while True:
                    data = infile.read(1024 * 1024 * 32) # 32MB buffer
                    if not data:
                        break
                    outfile.write(data)
            os.remove(p)

    print(f"🎉 結合完了！ 保存先: {dest_path}", flush=True)

if __name__ == "__main__":
    main()
