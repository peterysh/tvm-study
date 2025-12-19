from tvm.script import tir as T

@T.prim_func # TVM의 저수준 함수를 정의하는 코드임을 명시
def main(
    A: T.Buffer((128,), "float32"),
    B: T.Buffer((128,), "float32"),
    C: T.Buffer((128,), "float32"),
) -> None:
    for i in range(128):
        with T.block("C"): # 스케줄링 적용을 명시하는 block. 주로 단일 연산문, loop 내의 여러 연산문, tensor core 같은 불투명한 지시문등
            vi = T.axis.spatial(128, i) # vi를 통해 최적화 대상을 명시, spatial은 병렬 가능한 (독립적인) 공간 축임을 의미
            C[vi] = A[vi] + B[vi]
    
    