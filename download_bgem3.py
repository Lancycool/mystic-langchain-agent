# 先设置环境变量，或者确保配置文件已修改
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
 
from transformers import AutoModel, AutoTokenizer
import time
 
start = time.time()
model = AutoModel.from_pretrained("BAAI/bge-m3")
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
end = time.time()
 
print(f"下载耗时: {end - start:.2f}秒")