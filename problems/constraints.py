import numpy as np
import jax.numpy as jnp
from jax import jacrev,jit
from utils.calculate import hessian, LogSumExpMatrix
from functools import partial
import jaxlib
# Implemented by Jax

class constraints:
    def __init__(self,params):
        self.params = params
    
    
    def get_number_of_constraints(self):
        return

    def __call__(self,x):
        # evaluate function values
        return
    
    def set_type(self,dtype):
        for i in range(len(self.params)):
            if isinstance(self.params[i],jaxlib._jax.ArrayImpl):
                self.params[i] = self.params[i].astype(dtype)
            return
  
    
    def is_feasible(self,x):
        g_values = self(x)
        return np.all(g_values<=0)

    def grad(self,x):
        return jacrev(self)(x)
    
    def second_order_oracle(self,x,l):
        @jit
        def func(x):
            return jnp.dot(self(x),l)        
        return hessian(func)(x)
 
class Polytope(constraints):
    # Ax - b
    def __init__(self, params):
        # params: [A,b] 
        super().__init__(params)
    
    @partial(jit, static_argnums=0)
    def __call__(self,x):
        return self.params[0]@x-self.params[1]
    
    def grad(self, x):
        return self.params[0]
    
    def second_order_oracle(self, x, l):
        return 0
    
    def get_number_of_constraints(self):
        return self.params[0].shape[0]

class NonNegative(constraints):
    # x >= 0
    def __init__(self, params):
        # params = [dim]
        super().__init__(params)

    def grad(self,x):
        return -jnp.eye(x.shape[0],dtype = x.dtype)
    
    @partial(jit, static_argnums=0)
    def __call__(self,x):
        return -x

    def second_order_oracle(self, x, l):
        return 0
    
    def get_number_of_constraints(self):
        return self.params[0]
class Quadratic(constraints):
    # params: [P, b, c]
    # P: [constraints_num-1, rank, dim] - 2番目以降の制約の低ランク因子
    # 1番目の制約: 1/2*x^T x + c_0 (ball制約)
    # i番目の制約(i>=2): 1/2*x^T P[i-1]^T P[i-1] x + b[i-1]^T x + c[i]

    def grad(self, x):
        # 1番目の制約の勾配: x
        grad_0 = x.reshape(1, -1)
        
        # 2番目以降の制約の勾配: P[i-1]^T P[i-1] x + b[i-1]
        P = self.params[0]  # [constraints_num-1, rank, dim]
        b = self.params[1]  # [constraints_num-1, dim]
        
        # P @ x: [constraints_num-1, rank]
        Px = jnp.einsum('ijk,k->ij', P, x)
        # P^T @ (P @ x): [constraints_num-1, dim]
        grad_rest = jnp.einsum('ijk,ij->ik', P, Px) + b
        
        return jnp.concatenate([grad_0, grad_rest], axis=0)

    @partial(jit, static_argnums=0)
    def __call__(self, x):
        # 1番目の制約: 1/2*x^T x + c_0
        val_0 = 0.5 * jnp.dot(x, x) + self.params[2][0]
        
        # 2番目以降の制約: 1/2*x^T P[i-1]^T P[i-1] x + b[i-1]^T x + c[i]
        P = self.params[0]  # [constraints_num-1, rank, dim]
        b = self.params[1]  # [constraints_num-1, dim]
        c = self.params[2][1:]  # [constraints_num-1]
        
        # P @ x: [constraints_num-1, rank]
        Px = jnp.einsum('ijk,k->ij', P, x)
        # ||P @ x||^2: [constraints_num-1]
        quadratic_terms = 0.5 * jnp.sum(Px**2, axis=1)
        # b^T x: [constraints_num-1]
        linear_terms = jnp.einsum('ij,j->i', b, x)
        
        val_rest = quadratic_terms + linear_terms + c
        
        return jnp.concatenate([jnp.array([val_0]), val_rest])
    
    def second_order_oracle(self, x, l):
        # 1番目の制約のヘッセ行列: l[0] * I
        hess_0 = l[0] * jnp.eye(x.shape[0])
        
        # 2番目以降の制約のヘッセ行列: sum_i l[i] * P[i-1]^T P[i-1]
        P = self.params[0]  # [constraints_num-1, rank, dim]
        l_rest = l[1:]  # [constraints_num-1]
        
        # l[i] * P[i-1]^T P[i-1]: weighted sum
        # P^T @ P: [constraints_num-1, dim, dim]
        PtP = jnp.einsum('ijk,ijl->ikl', P, P)
        hess_rest = jnp.einsum('i,ikl->kl', l_rest, PtP)
        
        return hess_0 + hess_rest
    
    def get_number_of_constraints(self):
        # P.shape[0] + 1 (最初のball制約を含む)
        return self.params[0].shape[0] + 1
      
class Fused_Lasso(constraints):
    @partial(jit,static_argnums = 0)
    def function(self,x):
        return jnp.sum(jnp.abs(x))
    
    @partial(jit,static_argnums = 0)
    def function2(self,x):
        return jnp.sum(jnp.abs(x[1:]-x[0:-1]))
    
    @partial(jit,static_argnums = 0)
    def __call__(self, x):
        return jnp.array([self.function(x)-self.params[0],self.function2(x)-self.params[1]],dtype = x.dtype)
 
    def get_number_of_constraints(self):
        return 2
    
class Ball(constraints):
    @partial(jit,static_argnums = 0)
    def __call__(self, x):
        return (x@x -  self.params[0]).reshape(1)
        # return ( jnp.linalg.norm(x,ord = self.params[1])**self.params[1]-self.params[0]).reshape(1)
    
    def get_number_of_constraints(self):
        return 1
    
class Huber(constraints):
    @partial(jit,static_argnums = 0)
    def __call__(self,x):
        index = x < self.params[0]
        a = jnp.sum(1/2*x[index]**2)
        b = jnp.sum( self.params[0]*(jnp.abs(x[jnp.logical_not(index)] - 0.5*self.params[1])))
        return (a +b - self.params[1]).reshape(1)

    def get_number_of_constraints(self):
        return 1

class LogSumExp(constraints):
    # params: [column, row, rank,beta,tau]
    @partial(jit, static_argnums=0)
    def __call__(self, x):
        W = x[:self.params[2]*self.params[0]].reshape(self.params[0],self.params[2])
        V = x[self.params[2]*self.params[0]:].reshape(self.params[2],self.params[1])
        WV = W@V
        return LogSumExpMatrix(WV,beta = self.params[3]).reshape(1) - self.params[4]
    
    def get_number_of_constraints(self):
        return 1
    
# class LogSumExp(constraints):
#     def __init__(self, params, con,eps=0):
#         super().__init__(params, eps)
#         self.constraints = con

#     def Name(self):
#         return "LogSumExp"
    
#     def LogSumExp_value(self,x,t = 1):
#         return torch.log(torch.sum(torch.exp(t*x)))/t
  
#     def LogSumExpGrad(self,x,t = 1):
#         return torch.exp(t*x)/torch.sum(torch.exp(t*x))
    
#     def D(self,x):
#         y = x.detach().clone()
#         y.requires_grad_(True)
#         self.Value(y).backward()
#         return y.grad.reshape(1,-1)

#     def Value(self,x):
#         return self.LogSumExp_value(self.constraints.Value(x),t = torch.log(torch.tensor(1 + x.shape[0]))).reshape(1) - 1 -self.error
    

    
# class Fairness(constraints):
#     def __init__(self, params, eps=0):
#         super().__init__(params, eps)
#         self.z_mean = torch.mean(self.params[1])
    
#     def SetDevice(self, device):
#         super().SetDevice(device)
#         self.z_mean = self.z_mean.to(device)
    
#     def SetDtype(self, dtype):
#         super().SetDtype(dtype)
#         self.z_mean = self.z_mean.to(dtype)
    
#     def Name(self):
#         return "Fairness"

#     def d_theta(self,x):
#         # 各データに対応する d_\thetaを出力する
#         return self.params[0]@x[:self.params[3].to(torch.int64)]

#     def Value(self,x):
#         v1 = torch.mean( (self.params[1]- self.z_mean)*self.d_theta(x) ) -self.params[2]
#         v2 = -torch.mean( (self.params[1]- self.z_mean)*self.d_theta(x) ) -self.params[2]
#         return torch.tensor([v1,v2],device=x.device,dtype=x.dtype)

#     def D(self,x):
#         y1 = x.detach().clone()
#         y1.requires_grad_(True)
#         v1 = torch.mean( (self.params[1]- self.z_mean)*self.d_theta(y1) ) -self.params[2]
#         v1.backward()
#         return torch.concat([y1.grad.reshape(1,-1),-y1.grad.reshape(1,-1)],dim = 0)
