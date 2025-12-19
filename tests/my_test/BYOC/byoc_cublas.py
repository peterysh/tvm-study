import tvm
from tvm import relay
import numpy as np
from tvm.relay.op.contrib.cublas import partition_for_cublas

# =========================================================
# 1. 모델 정의 (행렬 곱셈)
# =========================================================
# (M, K) x (N, K)^T = (M, N)
M, N, K = 1024, 1024, 1024
dtype = "float16" # cuBLAS는 float16(TensorCore)에서 성능이 좋음

data = relay.var("data", shape=(M, K), dtype=dtype)
weight = relay.var("weight", shape=(N, K), dtype=dtype)

# Dense (Matrix Multiplication)
# cuBLAS가 좋아하는 패턴: Dense or BatchMatMul
out = relay.nn.dense(data, weight)

mod = tvm.IRModule.from_expr(out)

print("=== [1. Original Graph] ===")
print(mod["main"])

# =========================================================
# 2. BYOC 파티셔닝 (마법의 함수 ✨)
# =========================================================
# 아까 우리가 수동으로 했던 (패턴 매칭 -> Annotate -> Partition) 과정을
# 이 함수가 알아서 다 해줍니다. target="cublas" 태그를 붙여줍니다.
mod = partition_for_cublas(mod)

print("\n=== [2. Partitioned Graph (Offloaded to cuBLAS)] ===")
# 결과를 보면 @tvmgen_default_cublas_main_0 같은 함수가 생겨있을 겁니다.
print(mod["main"])

# =========================================================
# 3. 컴파일 (Build)
# =========================================================
# 주의: 실행 환경에 CUDA와 cuBLAS 라이브러리가 설치되어 있어야 합니다.
target = "cuda --arch=sm_120"

print("\n=== [3. Build with cuBLAS Codegen] ===")
# TVM이 내부적으로 cuBLAS API를 호출하는 코드를 생성해서 링킹합니다.
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params={})

print("Build Success!")

# =========================================================
# 4. 실행 및 검증
# =========================================================
dev = tvm.cuda(0)
input_data = np.random.uniform(size=(M, K)).astype(dtype)
input_weight = np.random.uniform(size=(N, K)).astype(dtype)
 
# 실행기 생성
m = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))

# 입력 설정
m.set_input("data", input_data)
m.set_input("weight", input_weight)

# 실행 (cuBLAS 호출!)
m.run()

# 결과 가져오기
tvm_output = m.get_output(0).numpy()

# 정답 비교 (NumPy)
# float16이라 오차가 좀 있을 수 있습니다.
np_output = np.dot(input_data, input_weight.T)
np.testing.assert_allclose(tvm_output, np_output, rtol=1e-2, atol=1e-2)

print(f"\n🎉 Success! cuBLAS Matrix Multiplication Result Shape: {tvm_output.shape}")