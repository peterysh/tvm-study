import tvm
from tvm import relay
from tvm.relay.dataflow_pattern import wildcard, is_op, is_constant
import numpy as np

# =========================================================
# [Part 1] 모델 및 패턴 정의 (아까와 동일)
# =========================================================
x = relay.var("x", shape=(10, 10))
y = relay.var("y", shape=(10, 10))
add_res = relay.add(x, y)
relu_res = relay.nn.relu(add_res)
out = relay.log(relu_res)
mod = tvm.IRModule.from_expr(out)

pattern_table = [
    ("mypim.add_relu", is_op("nn.relu")(is_op("add")(wildcard(), wildcard())))
]

# 파티셔닝 수행
mod = relay.transform.MergeComposite(pattern_table)(mod)
mod = relay.transform.AnnotateTarget("mypim")(mod)
mod = relay.transform.PartitionGraph()(mod)

# =========================================================
# [Part 2] Codegen 함수 작성 (여기가 핵심!)
# =========================================================

# TVM은 'Compiler=mypim'을 만나면 자동으로 'relay.ext.mypim' 함수를 찾습니다.
@tvm.register_func("relay.ext.mypim")
def mypim_compiler(func):
    """
    Input: func (파티셔닝된 서브그래프 함수)
    Output: CSourceModule (C 코드가 담긴 실행 모듈)
    """
    # 1. 함수 이름 가져오기 (예: tvmgen_default_mypim_main_0)
    func_name = func.attrs["global_symbol"]
    
    # 2. C 코드 문자열 작성 (String Templating)
    # 실제로는 func 내부를 순회하며 짜야 하지만, 지금은 패턴을 아니까 하드코딩합니다.
    c_source_code = f"""
    #include <stdio.h>
    #include <math.h>

    // 우리가 만든 가상의 가속기 API
    void PIM_Add_ReLU_10x10(float* in1, float* in2, float* out) {{
        for (int i = 0; i < 100; ++i) {{
            float val = in1[i] + in2[i];
            out[i] = (val > 0) ? val : 0.0f;
        }}
        printf("[MyPIM] Accelerated Add+ReLU executed!\\n");
    }}

    // TVM이 호출할 래퍼(Wrapper) 함수
    // TVM은 입출력 텐서를 void* 배열(args)로 묶어서 전달합니다.
    int {func_name}(void* args, void* type_codes, int num_args) {{
        // TVM DLTensor 구조체에서 데이터 포인터 꺼내기
        // args[0]: Input X, args[1]: Input Y, args[2]: Output
        float* x = ((DLTensor*)(((TVMValue*)args)[0].v_handle))->data;
        float* y = ((DLTensor*)(((TVMValue*)args)[1].v_handle))->data;
        float* out = ((DLTensor*)(((TVMValue*)args)[2].v_handle))->data;

        // 내 가속기 호출!
        PIM_Add_ReLU_10x10(x, y, out);
        return 0;
    }}
    """
    
    print(f"\n[Codegen] Generating C code for {func_name}...")
    print("---------------------------------------------------")
    print(c_source_code)
    print("---------------------------------------------------")

    # 3. TVM의 CSourceModule로 포장해서 리턴
    # 이렇게 하면 TVM이 나중에 gcc로 이 코드를 컴파일해서 실행 파일에 포함시킵니다.
    # 3번째 인자에 [func_name]을 넣어줍니다.
    return tvm.get_global_func("runtime.CSourceModuleCreate")(c_source_code, "c", [func_name], [])


# =========================================================
# [Part 3] 전체 컴파일 및 실행 (End-to-End)
# =========================================================
print("\n=== [Start Compilation] ===")
# 이제 relay.build를 하면, 우리가 등록한 함수가 호출됩니다!
target = "llvm" # 나머지는 CPU(LLVM)가 처리
exe = relay.create_executor("graph", mod=mod, device=tvm.cpu(0), target=target).evaluate()

# 실행 테스트
print("\n=== [Run Inference] ===")
input_x = np.random.uniform(size=(10, 10)).astype("float32")
input_y = np.random.uniform(size=(10, 10)).astype("float32")

# 실행하면 콘솔에 [MyPIM] ... 메시지가 떠야 성공!
result = exe(input_x, input_y)
print("\nResult shape:", result.shape)