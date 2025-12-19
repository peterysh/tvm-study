import tvm

myadd = tvm.get_global_func("myadd")
# prints 3
print(myadd(1, 2))
import tvm

# 1. C++에서 등록한 "ir.IntImm" 타입의 객체를 파이썬에서 생성
x = tvm.tir.IntImm("int32", 1)

# 2. C++ 객체의 내부 멤버에 직접 접근
#    TVM의 FFI가 리플렉션 정보를 보고 이 요청을 C++의 x->value로 연결해줌
print(x.value)