import tvm
from tvm import relay
import numpy as np
from tvm.relay.op.contrib.cublas import partition_for_cublas

# =========================================================
# 🚑 [Emergency Patch v2] CUDA 12.x Redefinition Fix
# =========================================================
import tvm.contrib.nvcc

# 원래 함수 저장
_original_compile_cuda = tvm.contrib.nvcc.compile_cuda

# [수정됨] 모든 인자(*args, **kwargs)를 다 받도록 변경하여 호환성 확보
def _patched_compile_cuda(*args, **kwargs):
    # 첫 번째 인자(args[0])가 보통 'code'입니다.
    code = args[0] if len(args) > 0 else kwargs.get("code")
    
    conflict_code = "static inline __attribute__((device)) __attribute__((host)) half htanh(half x) { float tmp_x = __half2float(x); float result = tanhf(tmp_x); return __float2half(result); }"
    
    # 코드 문자열 수정
    if isinstance(code, str) and conflict_code in code:
        print("⚡ [Monkey Patch] Removed conflicting 'htanh' definition for CUDA 12+")
        code = code.replace(conflict_code, "// [Removed by Patch] htanh redefinition fixed")
        
        # 수정된 코드를 다시 인자에 반영
        if len(args) > 0:
            # 튜플은 수정 불가능하므로 리스트로 변환 후 수정
            args = list(args)
            args[0] = code
            args = tuple(args)
        else:
            kwargs["code"] = code

    # 원래 함수 호출 (수정된 인자 전달)
    return _original_compile_cuda(*args, **kwargs)

# 패치 적용
tvm.contrib.nvcc.compile_cuda = _patched_compile_cuda
# =========================================================

# 1. Attention 모델 정의 (Relay)
# =========================================================
# B: Batch, S: Sequence Length, H: Hidden Dim
B, S, H = 16, 128, 64
dtype = "float16" # cuBLAS TensorCore 활용

q = relay.var("q", shape=(B, S, H), dtype=dtype)
k = relay.var("k", shape=(B, S, H), dtype=dtype)
v = relay.var("v", shape=(B, S, H), dtype=dtype)

# 1) MatMul 1: Score = Q @ K^T
# cuBLAS가 좋아하는 nn.batch_matmul 사용
score = relay.nn.batch_matmul(q, k) 

# 2) Scale (나눗셈)
scale = relay.const(1.0 / np.sqrt(H), dtype=dtype)
score_scaled = relay.multiply(score, scale)

# 3) Softmax (이건 cuBLAS가 못함! -> CPU/Native GPU가 해야 함)
attn_probs = relay.nn.softmax(score_scaled, axis=-1)

# 4) MatMul 2: Output = Prob @ V
v_transposed = relay.transpose(v, axes=[0,2,1])
context = relay.nn.batch_matmul(attn_probs, v_transposed)

mod = tvm.IRModule.from_expr(context)

print("=== [1. Original Graph] ===")
# 여기서는 모든 연산이 평범하게 연결되어 있습니다.
print(mod["main"])

# =========================================================
# 2. BYOC 파티셔닝 (분리 수거)
# =========================================================
# TVM에게 "cuBLAS가 처리할 수 있는 것만 골라내!"라고 명령합니다.
# nn.batch_matmul은 가져가고, softmax는 버리고 갈 겁니다.
mod = partition_for_cublas(mod)

print("\n=== [2. Partitioned Graph (Sliced!)] ===")
# ★ 중요 관전 포인트 ★
# 그래프 중간에 'softmax'는 그대로 살아있고,
# 위아래의 'batch_matmul'만 '@tvmgen_default_cublas_...' 함수로 변했습니다.
print(mod["main"])

# =========================================================
# 3. 컴파일 및 실행
# =========================================================
# RTX 5090 (sm_90)
target = "cuda --arch=sm_90" 

print("\n=== [3. Build & Run] ===")
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params={})

# 데이터 준비
dev = tvm.cuda(0)
q_np = np.random.uniform(size=(B, S, H)).astype(dtype)
k_np = np.random.uniform(size=(B, S, H)).astype(dtype)
v_np = np.random.uniform(size=(B, S, H)).astype(dtype)

# 실행
m = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
m.set_input("q", q_np)
m.set_input("k", k_np)
m.set_input("v", v_np)
m.run()
out = m.get_output(0).numpy()

# 검증 (NumPy)
# Attention 수식: Softmax(Q @ K.T / sqrt(d)) @ V
score_np = np.matmul(q_np, k_np.transpose(0, 2, 1)) * (1.0 / np.sqrt(H))
# Softmax 구현 (Overflow 방지 생략)
exp_score = np.exp(score_np.astype("float32")) # float16 range issue 방지
softmax_np = exp_score / np.sum(exp_score, axis=-1, keepdims=True)
ref_out = np.matmul(softmax_np.astype(dtype), v_np)

np.testing.assert_allclose(out, ref_out, rtol=1e-2, atol=1e-2)
print(f"\n🎉 Success! Attention Output Shape: {out.shape}")
print("   -> MatMuls executed by cuBLAS")
print("   -> Softmax executed by TVM Native CUDA")