import tvm
from tvm import te

M, N, K = te.var("m"), te.var("n"), te.var("k")
A = te.placeholder((M,K), "float32", name="A")
B = te.placeholder((K,N), "float32", name="B")
k = te.reduce_axis((0,128), "my_reduce_axis")
Y = te.compute((M,N), lambda i, j: te.sum(A[i,k] * B[k,j], axis=k), name="Y")
C = te.compute((M,N), lambda i, j: te.max(Y[i,j], 0), name="C")

te_func = te.create_prim_func([A, B, C]).with_attr({"global_symbol":"mm_relu"})
TEModule = tvm.IRModule({"function_name": te_func})
TEModule.show()