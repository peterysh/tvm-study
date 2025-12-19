import tvm
from tvm import IRModule, relax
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

origin_mod, params = NNModule().export_tvm(
    {"forward": {"x": nn.spec.Tensor(("n", 784), "float32")}} 
)
# origin_mod.show()

mod = tvm.relax.transform.LegalizeOps()(origin_mod)
# mod.show()

mod = tvm.ir.transform.Sequential(
    [
      tvm.relax.transform.AnnotateTIROpPattern(),
      tvm.relax.transform.FuseOps(),
      tvm.relax.transform.FuseTIR(),  
    ]
)(mod)
# mod.show()

from tvm.relax.expr_functor import PyExprMutator, mutator

@mutator
class ReluRewriter(PyExprMutator):
    def __init__(self, mod = None):
        super().__init__(mod)
        
    def visit_call_(self, call: relax.Call)->relax.Expr:
        if call.op.name == "relax.nn.relu":
            return relax.op.nn.gelu(call.args[0])
        return super().visit_call_(call)
    
@tvm.transform.module_pass(opt_level=0, name="ReluToGelu")
class ReluToGelu:
    def transform_module(self, mod: IRModule, _ctx: tvm.transform.PassContext) -> IRModule:
        rewriter = ReluRewriter(mod)
        for g_var, func in mod.functions_items():
            if isinstance(func, relax.Function):
                func = rewriter.visit_expr(func)
                rewriter.builder_.update_func(g_var, func)
        return rewriter.builder_.get()

mod = ReluToGelu()(origin_mod)
mod.show()