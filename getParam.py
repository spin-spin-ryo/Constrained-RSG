dims = [1000, 10000, 50000,]
rates = [0.001,0.01,0.05,0.1]
constraints_nums = [1,5,10]
CONFIG_SAVE_PATH = "./configs/exp1/"


def get_proposed_method_params(dim,rate,L = 1,eps1 = 1e-4):

# dim = 669706
  reduced_dim = int(dim * rate)
  delta1 = (reduced_dim / (2 * dim*dim)) ** 0.5 * eps1
  alpha = dim*dim / (3 * L)
  return reduced_dim, delta1, alpha

  print("proposed method parameters:")
  print(f"delta: {delta1}")
  print(f"reduced dim: {reduced_dim}")
  print(f"alpha: {alpha}")


  print("other method parameters:")
  print(f"alpha for G-LC: {1 / L}")

for dim in dims:
  for rate in rates:
    for constraints_num in constraints_nums:
      reduced_dim, delta1, alpha = get_proposed_method_params(dim,rate)
      template_json = {
        "objective": {
          "objective_name": "Quadratic",
          "data_name": "random",
          "convex":False,
          "dim":dim
        },
        "constraints": {
          "constraints_name": "Quadratic",
          "data_name": "random",
          "constraints_num":constraints_num,
          "dim":dim
        },
        "algorithms": {
          "solver_name": "proposed_nonlinear",
          "eps0": 0.1,
          "delta1": delta1,
          "eps2": 1e-04,
          "dim": dim,
          "reduced_dim": reduced_dim,
          "alpha": alpha,
          "beta": 0.8,
          "mode": "random",
          "r": 0.5,
          "backward": True
        },
        "iteration": 10000,
        "log_interval": 10
      }
      file_name = f"proposed_nonlinear_dim{dim}_rate{rate}_cn{constraints_num}.json"
      with open(CONFIG_SAVE_PATH + file_name, 'w') as f:
        import json
        json.dump(template_json, f, indent=2)
      print(f"Saved config file: {file_name}")


