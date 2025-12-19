import tvm
from tvm import te
from tvm import tir

# 1. 16x16 행렬 곱셈 정의
A = te.placeholder((16, 16), name="A", dtype="float16")
B = te.placeholder((16, 16), name="B", dtype="float16")
k = te.reduce_axis((0, 16), name="k")
C = te.compute((16, 16), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")

func = te.create_prim_func([A, B, C])
sch = tir.Schedule(func)

# 루프 가져오기
block_c = sch.get_block("C")
i, j, k = sch.get_loops(block_c)

# -------------------------------------------------------
# [상황 1] Decompose 전 (초기화가 루프 안에 갇혀있음)
# -------------------------------------------------------
print("\n🔴 [Before Decompose] T.reads 확인 (C가 있는지 보세요)")
print("-" * 50)
# 출력된 TIR에서 T.reads(...) 부분을 유심히 봐주세요!
print(sch.mod.script()) 


# -------------------------------------------------------
# [상황 2] Decompose 후 (초기화를 밖으로 쫓아냄)
# -------------------------------------------------------
sch.decompose_reduction(block_c, k) # k 루프 밖으로 초기화 분리

print("\n\n🟢 [After Decompose] T.reads 확인 (C가 부활했는지 보세요)")
print("-" * 50)
print(sch.mod.script())