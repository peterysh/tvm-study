import tvm
from tvm import te
import os

print("=== [1. Build Setup] ===")
# 1. 간단한 벡터 덧셈 정의
n = 1024
A = te.placeholder((n,), name="A", dtype="float32")
B = te.placeholder((n,), name="B", dtype="float32")
C = te.compute(A.shape, lambda i: A[i] + B[i], name="C")
func = te.create_prim_func([A, B, C])

# 2. "c" 타겟으로 빌드
# (우리가 수정한 codegen_c.cc가 여기서 동작합니다)
rt_mod = tvm.build(func, target="c")
print("Build Success!")

# 3. [필살기] 파일로 저장하기
# 파이썬 객체를 통하지 않고, C++ 백엔드가 직접 파일을 쓰게 만듭니다.
output_file = "my_kernel.c"
if os.path.exists(output_file):
    os.remove(output_file)

print(f"\n=== [2. Saving to {output_file}] ===")
try:
    # 이 함수는 C++의 SaveToFile을 직접 호출합니다. (가장 확실함)
    rt_mod.save(output_file)
    print("File saved successfully.")
except Exception as e:
    print(f"Save failed: {e}")
    # 혹시 모듈 구조가 다를 경우를 대비해 imported_modules 저장 시도
    try:
        if rt_mod.imported_modules:
            rt_mod.imported_modules[0].save(output_file)
            print("Saved from imported module.")
    except:
        pass

# 4. 파일 읽어서 확인하기
print(f"\n=== [3. Inspecting {output_file}] ===")
if os.path.exists(output_file):
    with open(output_file, "r") as f:
        source_code = f.read()
        
    print("-------------------------------------------------------------")
    print(source_code)
    print("-------------------------------------------------------------")

    # [검증] 우리가 심은 주석이 있는지 확인
    if "[Dodo7se's Compiler]" in source_code:
        print("\n🎉 SUCCESS! Custom watermark found! You hacked the compiler! 🎉")
    else:
        print("\n⚠️ Code generated, but watermark NOT found. (Rebuild might be needed)")
else:
    print("Error: Output file was not created.")