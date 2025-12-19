import tvm
from tvm import te
from tvm import tir
from tvm.script import tir as T

# 1. High-Level 정의
N = 16
A = te.placeholder((N,), name="A", dtype="float16")
B = te.placeholder((N,), name="B", dtype="float16")
C = te.compute((N,), lambda i: A[i] + B[i], name="C")

func = te.create_prim_func([A, B, C])
sch = tir.Schedule(func)

print("\n=== [1. Before Optimization] ===")
print(sch.mod.script())
# ---------------------------------------------------------
# 2. Tensor Intrinsic 정의
# ---------------------------------------------------------


block_c = sch.get_block("C")
loop_i, = sch.get_loops(block_c)

# [수정 1] desc에도 T.reads / T.writes를 반드시 넣어야 합니다!
@T.prim_func
def pim_add_desc(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16,), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16,), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16,), "float16", scope="global")
    
    with T.block("root"):
        # TVM 매처(Matcher)에게 "이 패턴은 A, B를 읽고 C를 쓰는 패턴이야"라고 알려줌
        T.reads(A_ptr[0:16], B_ptr[0:16])
        T.writes(C_ptr[0:16])
        # [핵심] 실제 코드의 구조를 그대로 흉내내야 합니다.
        for i in T.serial(16):
            with T.block("C"):
                v_i = T.axis.spatial(16, i) # 좌표 매핑 추가
                T.reads(A_ptr[v_i], B_ptr[v_i])
                T.writes(C_ptr[v_i])
                C_ptr[v_i] = A_ptr[v_i] + B_ptr[v_i]

# Impl (아까 수정한 것 유지)
@T.prim_func
def pim_add_impl(a: T.handle, b: T.handle, c: T.handle) -> None:
    A_ptr = T.match_buffer(a, (16,), "float16", scope="global")
    B_ptr = T.match_buffer(b, (16,), "float16", scope="global")
    C_ptr = T.match_buffer(c, (16,), "float16", scope="global")
    
    with T.block("main"):
        T.reads(A_ptr[0:16], B_ptr[0:16])
        T.writes(C_ptr[0:16])
        T.call_extern("handle", "PIM_ADD_16", A_ptr.data, B_ptr.data, C_ptr.data)

tvm.tir.TensorIntrin.register("pim_add", pim_add_desc, pim_add_impl)

# ---------------------------------------------------------
# 3. 컴파일러 스케줄링 (여기가 중요!)
# ---------------------------------------------------------

# [수정 2] blockize 추가
# 이유: 원래 코드는 "1번 덧셈을 16번 반복"하는 루프입니다.
# 이걸 "16번 덧셈을 1번 수행"하는 블록(덩어리)으로 묶어줘야 Tensorize가 가능합니다.

print("\n=== [1.5 After Blockize (Grouping)] ===")
block_outer = sch.blockize(loop_i)
print(sch.mod.script())

# 이제 덩어리가 된 블록을 PIM 명령어로 치환
try:
    sch.tensorize(block_outer, "pim_add")
    print("\n=== [2. Success! Generated PIM Assembly] ===")
    print(sch.mod.script())
except Exception as e:
    print("\n[Fail] Tensorization Failed:", e)