# Selected linear-noise covariance at one endpoint

Use the interchange host operation `analyze` with `analysis: "lna_selected_endpoint"`
and a declarative BNGL source. Example options:

```json
{"observable_names":["FreeA","BoundA"],"t_end":10,"mean_steps":256,"volume":1}
```

The result contains the endpoint time, generated species/reaction counts, named
means and a symmetric covariance matrix in request order. For 100 A molecules
undergoing A -> B at rate 0.25, at t=4 the two variances are about 23.2544,
their covariance is -23.2544 and the total has zero variance (volume 1).
The existing steady-state / time-course APIs are unchanged.

**Scope.** Deterministic initial amounts (zero initial covariance), complete
unpruned generated network, one volume without explicit compartments, no
delays, events, interventions, absolute fluxes or functional coefficients.
Ordinary constant-coefficient mass-action channels with zero, one or two
reactants are supported, including repeated reactants, clamped species and
weighted molecular observables. Volume scales diffusion (flux / volume), not
the mean rate law. Nonlinear LNA covariances are not exact CME moments.
The hosted operation rejects authored actions rather than ignoring them.

**Accuracy.** The host runs the ordinary CVODE mean solver, requesting sparse
linear algebra, then linearly interpolates the resulting checkpoints. The
C++ API `LnaAnalyzer::analyzeSelectedEndpoint(model, net, meanPath, names, options)`
can use a caller's deterministic mean trajectory, including irregular
checkpoints. On each knot interval an embedded RK3(2) integrator uses local
componentwise tolerances `adjoint_rtol` (1e-6) and `adjoint_atol` (1e-10).
Halve the checkpoint spacing and tighten the tolerances to check convergence;
a small adjoint tolerance does not bound mean interpolation error. No global
relative error guarantee or stiff-adjoint performance claim is made. A step
budget is enforced and there is no equilibrium or dense covariance fallback.

**Algorithm.** For observable columns W, drift Jacobian J and diffusion D,
integrate in reverse elapsed time s=T-t:
`U(0)=W, K(0)=0; U'=J^T U, K'=U^T D U`. Differentiating
`U^T Sigma U` in forward time using the LNA Lyapunov ODE shows that the final
K equals `W^T Sigma(T) W` for deterministic initial conditions. Each channel
only contributes through its signed projected jump, flux and flux gradient;
fixed species have no jump or fluctuation. Thus conserved totals need no
nullspace calculation.

The adjoint uses six work vectors of length n*k+k² and scratch of length n+k
for n species and k readouts; no n×n covariance, Jacobian or diffusion and no
dense n×r stoichiometry. Network construction and the mean solver/checkpoints
remain additional costs. The host bounds requests to eight readouts, 100,000
mean intervals (default 256), and 4,194,304 scalar mean-history entries.
