Using Euler-Lagrange from Onsager-Machlup function to find most likely path (MLP) for projected stochastic heat equation into 2 coupled SDEs. 
Including comparison to path for noise free (deterministic) heat equation.

"model.py" sets up the projected SDPE 

"build_el.py" uses Sympy to calculate the Euler-Lagrange equation symbolically

"solve_el.py" solves the Euler-Lagrange equation by specifying a reasonable initial guess

"solve_deterministic.py" generates the solution of the deterministic PDE which has an exact solution

"compare_plot.py" builds the figures for comparison between the stochastic most-likely path and deterministic solution

Run "run_comparison.py" and the plots and animation are produced showing the comparisons between the MLP solution and deterministic solution. 
