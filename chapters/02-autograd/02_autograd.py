# %% [markdown]
# # 02 · Autograd

# %%
import torch

# %% Basic: y = x^2 + 3x  ->  dy/dx = 2x + 3
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 3 * x
y.backward()
assert x.grad == 7.0
print(y.grad_fn)  # the graph node that produced y

# %% Gradients ACCUMULATE: zero them between steps
y = x**2 + 3 * x
y.backward()
assert x.grad == 14.0  # 7 + 7
x.grad = None  # what optimizer.zero_grad(set_to_none=True) does

# %% Non-scalar outputs: reduce first (or pass gradient=)
w = torch.randn(3, requires_grad=True)
out = w * 2
out.sum().backward()  # same as out.backward(gradient=torch.ones(3))
assert torch.equal(w.grad, torch.full((3,), 2.0))

# %% Leaves vs intermediates
a = torch.randn(3, requires_grad=True)  # leaf
b = a * 2  # intermediate
b.retain_grad()  # without this b.grad would be None
b.sum().backward()
print(a.is_leaf, b.is_leaf, b.grad)

# %% Turning tracking off: no_grad / inference_mode / detach
with torch.no_grad():
    z = a * 2
assert not z.requires_grad
with torch.inference_mode():  # even cheaper; the result can never enter autograd later
    z = a * 2
d = a.detach()  # shares data, no graph
assert not d.requires_grad

# %% torch.autograd.grad: get gradients without touching .grad (e.g. gradient penalties)
x = torch.linspace(-1, 1, 5, requires_grad=True)
(dy_dx,) = torch.autograd.grad((x**3).sum(), x)
assert torch.allclose(dy_dx, 3 * x**2)

# %% Custom autograd.Function: straight-through estimator for rounding
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out  # pretend round() is the identity


x = torch.tensor([0.4, 1.6], requires_grad=True)
RoundSTE.apply(x).sum().backward()
assert torch.equal(x.grad, torch.ones(2))  # plain round() would give zeros

# %% Hooks: inspect or modify gradients as they flow
x = torch.randn(4, requires_grad=True)
x.register_hook(lambda g: print("grad norm:", g.norm().item()))
(x * 3).sum().backward()

# %% [markdown]
# ## Putting it together: linear regression with nothing but autograd
# This is exactly what `nn.Linear` + `optim.SGD` automate (ch03/ch05).

# %%
torch.manual_seed(0)
X = torch.randn(200, 3)
true_w, true_b = torch.tensor([2.0, -1.0, 0.5]), 0.3
Y = X @ true_w + true_b + 0.01 * torch.randn(200)

w = torch.zeros(3, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.1
for step in range(200):
    loss = ((X @ w + b - Y) ** 2).mean()
    loss.backward()
    with torch.no_grad():  # the update itself must not be tracked
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad = b.grad = None
print(f"loss={loss.item():.5f}  w={w.data.tolist()}  b={b.item():.3f}")
assert torch.allclose(w, true_w, atol=0.05)
print("02 OK")
