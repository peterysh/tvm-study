import tvm
from tvm import relay
from tvm.relay.dataflow_pattern import wildcard, is_op, is_constant

# ---------------------------------------------------------
# 1. 모델 정의 (Frontend)
# ---------------------------------------------------------
# 간단한 그래프: input -> [Add -> ReLU] -> Log -> Output
# 우리의 목표: [Add -> ReLU] 부분만 "MyPIM"으로 보내기
x = relay.var("x", shape=(10, 10))
y = relay.var("y", shape=(10, 10))

# 1) Add
add_res = relay.add(x, y)
# 2) ReLU (이어서)
relu_res = relay.nn.relu(add_res)
# 3) Log (이건 MyPIM이 못함. CPU가 해야 함)
out = relay.log(relu_res)

mod = tvm.IRModule.from_expr(out)

print("=== [1. Original Graph (Before)] ===")
print(mod["main"])


# ---------------------------------------------------------
# 2. BYOC 패턴 정의 (The Menu)
# ---------------------------------------------------------
# "내 가속기는 Add 다음에 Relu가 오는 패턴을 처리할 수 있어"

def make_mypim_pattern():
    # 와일드카드: 무엇이든 될 수 있는 입력 노드
    pat_x = wildcard()
    pat_y = wildcard()
    
    # 패턴: Add(x, y)
    pat_add = is_op("add")(pat_x, pat_y)
    
    # 패턴: ReLU(Add(...))
    pat_relu = is_op("nn.relu")(pat_add)
    
    return pat_relu

# 패턴 이름: "mypim.add_relu"
pattern_table = [
    ("mypim.add_relu", make_mypim_pattern())
]

# ---------------------------------------------------------
# 3. 파티셔닝 (The Partitioning)
# ---------------------------------------------------------
# TVM에게 명령: "이 패턴들을 찾아서 'MyPIM'이라는 이름표를 붙이고, 별도 함수로 떼어내라"

# (1) MergeComposite: add+relu를 하나의 함수로 묶음
mod = relay.transform.MergeComposite(pattern_table)(mod)

# (2) AnnotateTarget: "mypim"이라는 타겟 이름표 부착
mod = relay.transform.AnnotateTarget("mypim")(mod)

# (3) PartitionGraph: 이름표 붙은 애들을 진짜로 떼어냄
mod = relay.transform.PartitionGraph()(mod)

print("\n=== [2. Partitioned Graph (After BYOC)] ===")
print(mod["main"])

print("\n=== [3. Extracted Subgraph (For MyPIM)] ===")
# 떼어내진 함수(Global Function) 확인
for global_var in mod.get_global_vars():
    if "mypim" in global_var.name_hint:
        print(f"Function Name: {global_var.name_hint}")
        print(mod[global_var])