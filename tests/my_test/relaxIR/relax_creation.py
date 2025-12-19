from tvm import relax, topi
from tvm.script import ir as I
from tvm.script import relax as R
from tvm.script import tir as T

# @I.ir_module
# class RelaxModule:
#     @R.function
#     def forward(
#         data: R.Tensor(("n", 784), dtype="float32"),
#         w0: R.Tensor((128, 784), dtype="float32"),
#         b0: R.Tensor((128,), dtype="float32"),
#         w1: R.Tensor((10, 128), dtype="float32"),
#         b1: R.Tensor((10,), dtype="float32"),
#     ) -> R.Tensor(("n", 10), dtype="float32"):
#         with R.dataflow():
#             lv0 = R.matmul(data, R.permute_dims(w0)) + b0
#             lv1 = R.nn.relu(lv0)
#             lv2 = R.matmul(lv1, R.permute_dims(w1)) + b1
#             R.output(lv2)
#         return lv2

# # RelaxModule.show()

# @I.ir_module
# class RelaxModuleWithTIR:
#     @T.prim_func
#     def relu(x: T.handle, y:T.handle):
#         n, m = T.int64(), T.int64()
#         X = T.match_buffer(x, (n,m), dtype="float32")
#         Y = T.match_buffer(y, (n,m), dtype="float32")
#         for i, j in T.grid(n, m):
#             with T.block("relu"):
#                 vi, vj = T.axis.remap("SS", [i,j])
#                 Y[vi, vj] = T.max(X[vi, vj], T.float32(0))
    
#     @R.function
#     def forward(data: R.Tensor(("n", 784), dtype="float32"),
#         w0: R.Tensor((128, 784), dtype="float32"),
#         b0: R.Tensor((128,), dtype="float32"),
#         w1: R.Tensor((10, 128), dtype="float32"),
#         b1: R.Tensor((10,), dtype="float32"),
#     ) -> R.Tensor(("n", 10), dtype="float32"):
#         n = T.int64()
#         cls = RelaxModuleWithTIR
#         with R.dataflow():
#             lv0 = R.matmul(data, R.permute_dims(w0)) + b0
#             lv1 = R.call_tir(cls.relu, lv0, R.Tensor((n,128), dtype="float32"))
#             lv2 = R.matmul(lv1, R.permute_dims(w1)) + b1
#             R.output(lv2)
#         return lv2
        
# # RelaxModuleWithTIR.show()

from tvm.relax.frontend import nn

class NNModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        return x
    
mod, params = NNModule().export_tvm({"forward": {"x":nn.spec.Tensor(("n",784), "float32")}})
mod.show()

@T.prim_func
def tir_linear(x: T.handle, w: T.handle, b: T.handle, z: T.handle):
    M, N, K = T.int64(), T.int64(), T.int64()
    X = T.match_buffer(x, (M, K), dtype="float32")
    W = T.match_buffer(w, (N, K), dtype="float32")
    B = T.match_buffer(b, (N,), dtype="float32")
    Z = T.match_buffer(z, (M, N), dtype="float32")
    Y = T.alloc_buffer((M, N), dtype="float32")
    for i, j, k in T.grid(M, N, K):
        with T.block("linear"):
            vi, vj, vk = T.axis.remap("SSR", [i, j, k])
            with T.init():
                Y[vi, vj] = T.float32(0)
            Y[vi, vj] = Y[vi, vj] + X[vi, vk] * W[vj, vk]
    for i, j in T.grid(M, N):
        with T.block("add"):
            vi, vj = T.axis.remap("SS", [i, j])
            Z[vi, vj] = Y[vi, vj] + B[vj]

class NNModuleWithTIR(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        n = x.shape[0]
        
        x = nn.extern(
            "env.linear",
            [x, self.fc1.weight, self.fc1.bias],
            out = nn.Tensor.placeholder((n, 128), dtype="float32")
        )
        
        x = nn.tensor_expr_op(topi.nn.relu, "relu", [x])
        x = nn.tensor_ir_op(
            tir_linear,
            "tir_linear",
            [x, self.fc2.weight, self.fc2.bias],
            out = nn.Tensor.placeholder((n, 10), dtype="float32")
        )
        return x

mod, params = NNModuleWithTIR().export_tvm(
    {"forward": {"x":nn.spec.Tensor(("n",784), "float32")}}
)
mod.show()