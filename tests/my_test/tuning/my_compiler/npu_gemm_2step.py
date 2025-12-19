import tvm
from tvm import te
from tvm import tir
from tvm.script import tir as T

# 1. High-Level 정의 (1024x1024 GEMM)
M, N, K = 1024, 1024, 1024
A = te.placeholder((M, K), name="A", dtype="float16")
B = te.placeholder((K, N), name="B", dtype="float16")
k = te.reduce_axis((0, K), name="k")
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")

func = te.create_prim_func([A, B, C])
sch = tir.Schedule(func)

# ---------------------------------------------------------
# 2. Tensor Intrinsic 정의 (두 가지 패턴!)
# ---------------------------------------------------------

# [패턴 1] 초기화 명령어 (PIM_SET_ZERO)
# C 행렬을 0으로 싹 미는 명령어입니다.
@T.prim_func
def pim_zero_desc(c: T.handle) -> None:
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    with T.block("root"):
        T.reads() # 읽는 거 없음 (0으로 덮어쓰니까)
        T.writes(C_ptr[0:16, 0:16])
        for i, j in T.grid(16, 16):
            C_ptr[i, j] = T.float16(0.0)

@T.prim_func
def pim_zero_impl(c: T.handle) -> None:
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    with T.block("root"):
        T.reads()
        T.writes(C_ptr[0:16, 0:16])
        # 가상의 초기화 어셈블리
        T.call_extern("handle", "PIM_SET_ZERO_16x16", C_ptr.data)

# [패턴 2] 누적 명령어 (PIM_GEMM_ACC)
# C += A * B (순수 누적)
@T.prim_func
def pim_gemm_desc(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16, 16), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16, 16), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    with T.block("root"):
        T.reads(C_ptr[0:16, 0:16], A_ptr[0:16, 0:16], B_ptr[0:16, 0:16])
        T.writes(C_ptr[0:16, 0:16])
        for i, j, k in T.grid(16, 16, 16):
            with T.block("update"):
                vii, vjj, vkk = T.axis.remap("SSR", [i, j, k])
                C_ptr[vii, vjj] = C_ptr[vii, vjj] + A_ptr[vii, vkk] * B_ptr[vkk, vjj]

@T.prim_func
def pim_gemm_impl(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16, 16), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16, 16), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16, 16), "float16", scope="global")
    with T.block("root"):
        T.reads(C_ptr[0:16, 0:16], A_ptr[0:16, 0:16], B_ptr[0:16, 0:16])
        T.writes(C_ptr[0:16, 0:16])
        # 가상의 누적 어셈블리
        T.call_extern("handle", "PIM_GEMM_ACC_16x16", A_ptr.data, B_ptr.data, C_ptr.data)

# 두 명령어 모두 등록
tvm.tir.TensorIntrin.register("pim_zero", pim_zero_desc, pim_zero_impl)
tvm.tir.TensorIntrin.register("pim_gemm", pim_gemm_desc, pim_gemm_impl)

# ---------------------------------------------------------
# 3. 컴파일러 스케줄링 (2-Step Strategy)
# ---------------------------------------------------------
block_c = sch.get_block("C")
i, j, k = sch.get_loops(block_c)

# 1) Split & Reorder (타일링)
i_o, i_i = sch.split(i, factors=[None, 16])
j_o, j_i = sch.split(j, factors=[None, 16])
k_o, k_i = sch.split(k, factors=[None, 16])
sch.reorder(i_o, j_o, k_o, i_i, j_i, k_i)

print("\n=== [Decomposed Structure] ===")
print(sch.mod.script())

# 2) Decompose Reduction (필수!)
# 초기화 블록(Init)과 연산 블록(Update)을 분리합니다.
# init_block은 C=0 하는 부분, update_block은 계산하는 부분입니다.
init_block = sch.decompose_reduction(block_c, k_o)
update_block = sch.get_block("C") # decompose 후 남은 블록을 다시 잡습니다.


# 3) [Step 1] 초기화 블록 텐서화 (PIM_SET_ZERO)
# init_block 안에는 i_i, j_i 루프가 있습니다. 이걸 16x16 블록으로 묶습니다.
# 주의: init_block의 루프를 잡아야 합니다.
init_loops = sch.get_loops(init_block)
# i_o, j_o, i_i, j_i 순서일 텐데, 마지막 2개(i_i)를 잡아서 blockize
init_inner_block = sch.blockize(init_loops[-2]) 
sch.tensorize(init_inner_block, "pim_zero")

# 4) [Step 2] 누적 블록 텐서화 (PIM_GEMM_ACC)
# update_block 안의 i_i, j_i, k_i 루프를 묶습니다.
update_loops = sch.get_loops(update_block)
# k_o, i_i, j_i, k_i 순서일 텐데, i_i(뒤에서 3번째)를 잡아서 blockize
update_inner_block = sch.blockize(update_loops[-3])
sch.tensorize(update_inner_block, "pim_gemm")

print("\n=== [Success! Init & Acc Tensorized] ===")
print(sch.mod.script())