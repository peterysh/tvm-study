import tvm
from tvm import te
from tvm import tir
from tvm.script import tir as T

# ---------------------------------------------------------
# 1. High-Level 정의 (1024x1024 GEMM)
# ---------------------------------------------------------
M, N, K = 1024, 1024, 1024
A = te.placeholder((M, K), name="A", dtype="float16")
B = te.placeholder((K, N), name="B", dtype="float16")
k = te.reduce_axis((0, K), name="k")

# C[i, j] = sum(A[i, k] * B[k, j])
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")

func = te.create_prim_func([A, B, C])
sch = tir.Schedule(func)

print("\n=== [1. Original Loop] ===")
print(sch.mod.script())

# ---------------------------------------------------------
# 2. Tensor Intrinsic 정의 (16x16 GEMM)
# ---------------------------------------------------------
# 이번엔 2차원(16x16) 패턴입니다!

@T.prim_func
def npu_gemm_desc(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16, 16), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16, 16), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    
    with T.block("root"):
        T.reads(C_ptr[0:16, 0:16], A_ptr[0:16, 0:16], B_ptr[0:16, 0:16])
        # T.reads(A_ptr[0:16, 0:16], B_ptr[0:16, 0:16])
        T.writes(C_ptr[0:16, 0:16])
        
        for i, j, k in T.grid(16, 16, 16):
            with T.block("update"):
                vii, vjj, vkk = T.axis.remap("SSR", [i, j, k])
                C_ptr[vii, vjj] = C_ptr[vii, vjj] + A_ptr[vii, vkk] * B_ptr[vkk, vjj]

@T.prim_func
def npu_gemm_impl(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16, 16), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16, 16), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    
    with T.block("root"):
        T.reads(C_ptr[0:16, 0:16], A_ptr[0:16, 0:16], B_ptr[0:16, 0:16])
        T.writes(C_ptr[0:16, 0:16])
        
        # 가상의 NPU 명령어 호출 (16x16 행렬 곱셈)
        T.call_extern("handle", "NPU_GEMM_16x16", A_ptr.data, B_ptr.data, C_ptr.data)

tvm.tir.TensorIntrin.register("npu_gemm", npu_gemm_desc, npu_gemm_impl)

# ---------------------------------------------------------
# 3. 컴파일러 스케줄링 (Mission Area!)
# ---------------------------------------------------------
block_c = sch.get_block("C")

i, j, k = sch.get_loops(block_c)

i_outer, i_inner = sch.split(i, factors=[None, 16])
j_outer, j_inner = sch.split(j, factors=[None, 16])
k_outer, k_inner = sch.split(k, factors=[None, 16])

sch.reorder(i_outer, j_outer, k_outer, i_inner, j_inner, k_inner)

# sch.decompose_reduction(block_c, k_outer)

block_inner = sch.blockize(i_inner)


print("\n=== [2. Transformed Loop (Ready for Tensorize?)] ===")
print(sch.mod.script())

try:
    sch.tensorize(block_inner, "npu_gemm")
    print("\n=== [Success! NPU GEMM Generated] ===")
    print(sch.mod.script())
except Exception as e:
    print(f"\n[Fail] {e}")