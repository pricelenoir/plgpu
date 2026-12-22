"""Random functions of tensors for the differential fuzzer (plgpu/tensor.hpp). gen_math.py <seed> <count> <out.inc>

Every value is a whole number and products and sums take operands of at most 16, so float arithmetic is exact.
"""
import random, sys

seed, count, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
R = random.Random(seed)


def function(name, product):  # product: around one matmul, else with reductions
    lines = []
    numbers = {"x": 16, "z": 16, "g": 16, "h": 4}  # name -> largest magnitude
    rowwise = {"h"}  # one value per row
    masks = []

    def let(expression, bound=None, per_row=False):
        v = f"v{len(lines)}"
        lines.append(f"    auto {v} = {expression};")
        if bound is None:
            masks.append(v)
        else:
            numbers[v] = bound
        if per_row:
            rowwise.add(v)
        return v

    def number():  # recent values more often, for deep graphs
        return R.choice(list(numbers)[-6:] if R.random() < 0.6 else list(numbers))

    def small():
        v = number()
        if numbers[v] <= 16:
            return v
        return let(f"plmin(plmax({v}, -16.0f), 16.0f)", 16, v in rowwise)

    if product:  # k is at most 48
        let("matmul(x, w)", 16 * 16 * 48)
        del numbers["x"]
    for _ in range(R.randint(4, 14)):
        kind = R.choice(["add", "sub", "mul", "minmax", "literal", "neg", "compare", "mask", "where", "reduce", "reduce"])
        if kind in ("add", "sub", "mul"):
            a, b = small(), small()
            let(f"{a} {dict(add='+', sub='-', mul='*')[kind]} {b}", 256 if kind == "mul" else 32, {a, b} <= rowwise)
        elif kind == "minmax":
            a, b = number(), number()
            let(f"{R.choice(['plmax', 'plmin'])}({a}, {b})", max(numbers[a], numbers[b]), {a, b} <= rowwise)
        elif kind == "literal":
            a = small()
            let(f"{R.randint(-9, 9)}.0f {R.choice('+-')} {a}", 32, a in rowwise)
        elif kind == "neg":
            a = number()
            let(f"{R.choice(['-', 'abs'])}({a})", numbers[a], a in rowwise)
        elif kind == "compare":
            a, b = number(), number()
            let(f"{a} {R.choice(['<', '<=', '>', '>=', '==', '!='])} {b}", None, {a, b} <= rowwise)
        elif kind == "mask" and masks:
            a, b = R.choice(masks), R.choice(masks)
            let(R.choice([f"{a} & {b}", f"{a} | {b}", f"!{a}"]), None, {a, b} <= rowwise)
        elif kind == "where" and masks:
            m, a, b = R.choice(masks), number(), number()
            let(f"where({m}, {a}, {b})", max(numbers[a], numbers[b]), {m, a, b} <= rowwise)
        elif kind == "reduce" and not product:
            a = small()
            if a in rowwise:
                continue
            f = R.choice(["sum", "plmax1", "plmin1"])
            let(f"{f}({a})", 16 * 4096 if f == "sum" else 16, True)
    last = small()
    end = ["v0", "z * h - v0"] if product else ["x", "sum(x)", "x * z", "plmax1(z) - x"]
    lines.append(f"    return {last} + {R.choice(end)};")
    return (
        f"template <class X, class G, class S>\nconstexpr auto {name}(X x, {'X w, ' if product else ''}X z, G g, S h) {{\n" + "\n".join(lines) + "\n}\n"
    )


with open(path, "w") as out:
    names = [f"math_{seed}_{i}" for i in range(count)]
    for i, name in enumerate(names):
        out.write(function(name, i % 4 == 3))
    out.write("template <class Run>\nvoid run_all(Run& r) {\n")
    for i, name in enumerate(names):
        x = ["plgpu::tensor<2>", "plgpu::tensor<2, 1024>", "plgpu::tensor<2, 300>"][i % 3 if i % 4 != 3 else 0]
        out.write(f"    r.template go<&{name}<{x}, plgpu::tensor<1>, plgpu::scalar>>(&{name}<Host, Host, Host>);\n")
    out.write("}\n")
