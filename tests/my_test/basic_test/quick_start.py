import tvm
from tvm import relax
from tvm.relax.frontend import nn
import numpy as np # 데이터 생성을 위해 numpy 추가

# --- 1. 모델 정의 (작성하신 코드) ---
class MLPModel(nn.Module):
    def __init__(self):
        super(MLPModel, self).__init__()
        self.fc1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        return x

#1번 단계인 컴파일에 필요한 정보 (TVM IRModule) 생성
mod, param_spec = MLPModel().export_tvm(
    spec={"forward": {"x": nn.spec.Tensor((1, 784), "float32")}}
)
#2번 단계인 최적화
mod = relax.get_pipeline("zero")(mod)


#3번 단계인 디바이스에 맞는 코드 생성
# --- 2. 컴파일 (핵심 부분) ---
print("모델을 컴파일합니다...")
target = tvm.target.Target("llvm")  # CPU를 타겟으로 설정
ex = tvm.compile(mod, target)      # 컴파일 실행!


# --- 3. 실행 준비 ---
device = tvm.cpu()  # 코드를 실행할 장치(CPU)
vm = relax.VirtualMachine(ex, device) # 컴파일된 코드를 실행할 가상 머신 준비


# --- 4. 추론 실행 ---
print("추론을 실행합니다...")
# 모델에 입력할 임의의 데이터 생성 (1x784 크기)
data_np = np.random.rand(1, 784).astype("float32")
data = tvm.runtime.tensor(data_np, device=device)

params = [np.random.rand(*param.shape).astype("float32") for _, param in param_spec]
params = [tvm.runtime.tensor(param, device=device) for param in params]

print(vm["forward"](data, *params).numpy())
