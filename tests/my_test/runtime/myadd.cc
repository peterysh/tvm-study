#include <tvm/ffi/function.h>

void MyAdd(ffi::PackedArgs args, ffi::Any* rv) {
  // automatically convert arguments to desired type.
  int a = args[0].cast<int>();
  int b = args[1].cast<int>();
  // automatically assign value return to rv
  *rv = a + b;
}

void CallPacked() {
  PackedFunc myadd = PackedFunc(MyAdd);
  // get back 3
  int c = myadd(1, 2); 
}

// register a global packed function in c++
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed("myadd", MyAdd);
}


class IntImmNode : public PrimExprNode {
public:
    // 1. C++ 클래스의 내부 멤버 변수
    int64_t value;

    // 2. 리플렉션(스마트 라벨) 등록 함수
    static void RegisterReflection() {
        namespace refl = tvm::ffi::reflection;
        // IntImmNode 클래스에 대해...
        refl::ObjectDef<IntImmNode>()
            // "value"라는 이름으로 IntImmNode::value 멤버 변수를
            // 읽기 전용(read-only)으로 외부에 노출시킨다.
            .def_ro("value", &IntImmNode::value);
    }
    
    // 3. TVM Object 시스템에 이 클래스를 등록
    TVM_FFI_DECLARE_OBJECT_INFO_FINAL("ir.IntImm", IntImmNode, PrimExprNode);
};

// 4. 프로그램 시작 시 RegisterReflection 함수를 자동으로 호출하여 등록
TVM_FFI_STATIC_INIT_BLOCK() {
    IntImmNode::RegisterReflection();
}