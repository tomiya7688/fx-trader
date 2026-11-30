import os

# テストはCPUで実行し、GPUを使わない。PyTorchを読み込む前に隠す
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
