import os
import numpy as np
import torch
from torch.export import export
from torchvision.models.resnet import ResNet18_Weights, resnet18
import tvm
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

torch_model = resnet18(weights=ResNet18_Weights.DEFAULT).eval()

# Give an example argument to torch.export
example_args = (torch.randn(1, 3, 224, 224, dtype=torch.float32),)

# Skip running in CI environment
IS_IN_CI = os.getenv("CI", "") == "true"

if not IS_IN_CI:
    # Convert the model to IRModule
    with torch.no_grad():
        exported_program = export(torch_model, example_args)
        mod = from_exported_program(exported_program, keep_params_as_input=True)

    mod, params = relax.frontend.detach_params(mod)
    mod.show()
    
TOTAL_TRIALS = 8000  # Change to 20000 for better performance if needed
# target = tvm.target.Target("cuda", host="llvm")  # Change to your target device
target_str = "cuda -keys=cuda,gpu -arch=sm_120 -max_num_threads=1024 -thread_warp_size=32"

# 2. 이 문자열과 host='llvm'을 사용하여 Target 객체를 생성합니다.
target = tvm.target.Target(target_str, host="llvm")
# ("cuda -max_threads_per_block 1024")
print(f"Manually specified target: {target}")


work_dir = "tuning_logs"

if not IS_IN_CI:
   
    mod = relax.get_pipeline("static_shape_tuning", target=target, total_trials=TOTAL_TRIALS)(mod)

    # Only show the main function
    mod["main"].show()
    
if not IS_IN_CI:
    ex = tvm.compile(mod, target="cuda")
    dev = tvm.device("cuda", 0)
    vm = relax.VirtualMachine(ex, dev)
    # Need to allocate data and params on GPU device
    gpu_data = tvm.runtime.tensor(np.random.rand(1, 3, 224, 224).astype("float32"), dev)
    gpu_params = [tvm.runtime.tensor(p, dev) for p in params["main"]]
    gpu_out = vm["main"](gpu_data, *gpu_params).numpy()

    print(gpu_out.shape)