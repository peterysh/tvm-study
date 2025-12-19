import tvm
from tvm import te
from tvm import meta_schedule as ms

from tvm.tir.tensor_intrin import cuda

# 1. 아까와 똑같은 작업 정의 (GEMM)
M, N, K = 1024, 1024, 1024
A = te.placeholder((M, K), name="A", dtype="float16")
B = te.placeholder((K, N), name="B", dtype="float16")
k = te.reduce_axis((0, K), name="k")
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
func = te.create_prim_func([A, B, C])

# 2. Target 설정 (RTX 4090/5090)
target = tvm.target.Target("nvidia/geforce-rtx-4090")

# 3. 데이터베이스에서 튜닝된 스케줄 가져오기
print("Loading tuning database...")
database = ms.database.JSONDatabase(work_dir="./tuning_db")
sch = database.query_schedule(mod=tvm.IRModule({"main": func}), target=target, workload_name="main")

print("\n============== [TVM Optimized TIR (Pseudo-CUDA)] ==============")

print(sch.mod.script())