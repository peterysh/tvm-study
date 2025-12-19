import tvm
from tvm import te
from tvm import meta_schedule as ms
import numpy as np
import torch
import time

M, N, K = 1024, 1024, 1024
def matmul_te(M, N, K):
    A = te.placeholder((M,K), name="A", dtype="float16")
    B = te.placeholder((K,N), name="B", dtype="float16")
    
    k = te.reduce_axis((0,K), name="k")
    
    C = te.compute(
        (M, N),
        lambda i, j: te.sum(A[i, k] * B[k, j], axis=k),
        name="C"
    )
    return (A, B, C)

A, B, C = matmul_te(M, N, K)
func = te.create_prim_func([A,B,C])

target = tvm.target.Target("cuda -arch=sm_120 -max_threads_per_block=1024 -max_shared_memory_per_block=49152")

print(f"============== [Start Tuning on RTX 5090] ==============")
print(f"Shape: ({M}, {K}) * ({K}, {N}) | Precision: float16")

# TVM이 다양한 CUDA 커널 전략 시도해보고 가장 빠른 것 찾기
database = ms.tune_tir(
    mod=func,
    target=target,
    max_trials_global=64,
    num_trials_per_iter=32,
    work_dir="./tuning_db"
)

# 최적화된 라이브러리 컴파일
sch = database.query_schedule(mod=tvm.IRModule({"main": func}), target=target, workload_name="main")
rt_mod = tvm.build(sch.mod, target=target)

# 실행 및 검증
dev = tvm.cuda(0)
a_np = np.random.uniform(size=(M,K)).astype("float16")
b_np = np.random.uniform(size=(K,N)).astype("float16")
c_np = np.zeros((M,N)).astype("float16")

a_tvm = tvm.runtime.tensor(a_np, dev)
b_tvm = tvm.runtime.tensor(b_np, dev)
c_tvm = tvm.runtime.tensor(c_np, dev)

# 실행
print("\nRunning optimized kernel...")
rt_mod(a_tvm, b_tvm, c_tvm)
dev.sync() # GPU 동기화

# PyTorch와 성능/결과 비교
print("\n============== [Validation] ==============")
# PyTorch (CuBLAS 사용)
torch_a = torch.from_numpy(a_np).cuda()
torch_b = torch.from_numpy(b_np).cuda()

start = time.time()
torch_c = torch.matmul(torch_a, torch_b)
torch.cuda.synchronize()
torch_time = (time.time() - start) * 1000

# TVM Auto-Tuned
evaluator = rt_mod.time_evaluator(rt_mod.entry_name, dev, number=10)
tvm_time = evaluator(a_tvm, b_tvm, c_tvm).mean * 1000

print(f"PyTorch Time (CuBLAS): {torch_time:.4f} ms")
print(f"TVM MetaSchedule Time: {tvm_time:.4f} ms")

# 결과값 검증
testing_loss = np.abs(c_tvm.numpy() - torch_c.cpu().numpy()).max()
print(f"Max Error: {testing_loss} (Should be small)")

if tvm_time < torch_time:
    print("🎉 TVM이 PyTorch보다 빠르거나 비슷합니다!")
else:
    print("⚠️ 튜닝 횟수(max_trials)를 늘리면 CuBLAS 성능에 더 가까워질 것입니다.")

print("\n============== [Generated CUDA Kernel] ==============")
# TVM이 생성한 최종 CUDA 소스 코드를 출력합니다.
# print(rt_mod.imported_modules[0].get_source())

export_path = "my_kernel.tar"
rt_mod.export_library(export_path)

print(f"Success! Kernel saved to '{export_path}'.")
print("Run the following command in terminal to see the code:")
print(f"tar -xf {export_path} && cat dev.cu")