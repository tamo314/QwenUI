import os
import sys
import zipfile
import urllib.request
import json

BIN_DIR = os.path.join(os.path.dirname(__file__), "bin")
os.makedirs(BIN_DIR, exist_ok=True)

def get_latest_release():
    url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read().decode())

def download_and_extract(asset_url, target_dir):
    zip_path = os.path.join(target_dir, "temp.zip")
    print(f"Downloading {asset_url}...")
    req = urllib.request.Request(asset_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(zip_path, "wb") as out_file:
        data = response.read()
        out_file.write(data)
    
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
    os.remove(zip_path)
    print("Done extraction.")

def main():
    print("Fetching latest llama.cpp release info...")
    release = get_latest_release()
    tag_name = release.get("tag_name", "latest")
    print(f"Latest tag: {tag_name}")
    
    assets = release.get("assets", [])
    
    cuda_bin_asset = None
    cudart_asset = None
    
    for a in assets:
        name = a["name"]
        if "bin-win-cuda-13.3-x64.zip" in name and not name.startswith("cudart"):
            cuda_bin_asset = a["browser_download_url"]
        elif "cudart-llama-bin-win-cuda-13.3-x64.zip" in name:
            cudart_asset = a["browser_download_url"]

    if not cuda_bin_asset:
        for a in assets:
            name = a["name"]
            if "bin-win-cuda-12.4-x64.zip" in name and not name.startswith("cudart"):
                cuda_bin_asset = a["browser_download_url"]
            elif "cudart-llama-bin-win-cuda-12.4-x64.zip" in name:
                cudart_asset = a["browser_download_url"]

    print(f"CUDA Bin URL: {cuda_bin_asset}")
    print(f"CUDART URL: {cudart_asset}")
    
    if cuda_bin_asset:
        download_and_extract(cuda_bin_asset, BIN_DIR)
    if cudart_asset:
        download_and_extract(cudart_asset, BIN_DIR)
        
    print(f"llama.cpp binaries successfully installed to {BIN_DIR}")

if __name__ == "__main__":
    main()
