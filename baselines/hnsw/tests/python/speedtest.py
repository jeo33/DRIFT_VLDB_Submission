import hnswlib
import numpy as np
import os.path
import time
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('-d')
ap.add_argument('-n')
ap.add_argument('-t')
args = ap.parse_args()
dim = int(args.d)
name = args.n
threads=int(args.t)
num_elements = 400000

np.random.seed(1)
data = np.float32(np.random.random((num_elements, dim)))


p = hnswlib.Index(space='l2', dim=dim)


p.init_index(max_elements=num_elements, ef_construction=60, M=16)

p.set_ef(10)

p.set_num_threads(64)
t0=time.time()
p.add_items(data)
construction_time=time.time()-t0

p.set_num_threads(threads)
times=[]
time.sleep(1)
p.set_ef(15)
for _ in range(1):
    for _ in range(3):
        t0=time.time()
        qdata=data[:5000*threads]
        labels, distances = p.knn_query(qdata, k=1)
        tt=time.time()-t0
        times.append(tt)
        recall=np.sum(labels.reshape(-1)==np.arange(len(qdata)))/len(qdata)
        print(f"{tt} seconds, recall= {recall}")    
        
str_out=f"{np.mean(times)}, {np.median(times)}, {np.std(times)}, {construction_time}, {recall}, {name}"
print(str_out)
with open (f"log2_{dim}_t{threads}.txt","a") as f:
    f.write(str_out+"\n")
    f.flush()

