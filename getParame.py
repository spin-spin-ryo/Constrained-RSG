eps1 = 1e-4
# dim = 669706
dim = 33738
rate = 0.1
reduced_dim = int(dim * rate)
L = 1

delta1 = (reduced_dim / (2 * dim*dim)) ** 0.5 * eps1
alpha = dim*dim / (3 * L)

print("proposed method parameters:")
print(f"delta: {delta1}")
print(f"reduced dim: {reduced_dim}")
print(f"alpha: {alpha}")


print("other method parameters:")
print(f"alpha for G-LC: {1 / L}")