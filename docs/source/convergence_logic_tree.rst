Convergence Logic Tree
======================

This page helps trace an AL-iLQR solve from the innermost line-search
decision to the final AL-iLQR status. Use it when ``trajOpt`` reports a
failure, when constraints are satisfied but the inner iLQR status is not
``Converged``, or when a trajectory appears unchanged despite a successful
return.

.. danger::

   **Top failure mode — multi-RW (≥2 reaction wheels) do-nothing solve is a
   CONFIG TRAP, not a solver bug.** Symptom: the solve returns ``ok=False`` with
   the *untouched warm-start* trajectory (zero control, no slew), inner status
   ``RegularizationExceeded`` and ``accepted_steps = 0`` at every outer
   iteration; the backward pass fails at every regularization value from
   ``reg_init`` up to ``reg_max``. Single-wheel (3+1) configs survive; 3+3 fails.

   **Before suspecting the solver, check two things (re-verified 2026-06-02 —
   the earlier "deep solver bug" diagnosis was WRONG):**

   1. **Is a stale ``.so`` loaded?** Python loads
      ``Generalized_ADCS/SALTRO/build/saltro_py*.so``. If that binary lags
      ``src/`` you can chase a bug that the source already fixed. Rebuild
      (``cd build && make saltro_py``) *first*. This alone produced most of the
      phantom 3+3 failures.
   2. **Is the cost config the multi-RW-safe pairing?** Pristine ``HEAD``
      converges 3+3 with ``cost_hess_gauss_newton = True`` **and**
      ``ang_cost_func_type = 4`` (``(1-c)²``, ``f''=2``); it does *not* converge
      with the old ADCS defaults ``cost_hess_gauss_newton = False`` +
      ``ang_cost_func_type = 2`` (``acos``).

   **Why the bad config fails — genuine negative curvature, not conditioning**
   (``equilibrate_quu`` does not help): ``acos`` has ``f'' = -c/(omc2·s) < 0``
   for ``c = cos(angle) > 0`` (target within 90°), so with full-Newton
   (``cost_hess_gauss_newton = False``) the attitude block of ``Q_xx`` is
   indefinite. ``P_k`` is propagated from the **unregularized** ``Q_uu``
   (``P_k = Q_xx + Kᵀ Q_uu K + …``), so that concave attitude mode survives into
   the value function; the reaction wheels' huge attitude authority
   (``B_rw ~ torque / tiny_wheel_inertia``) then amplifies it through
   ``B_rwᵀ P_k B_rw`` into a massive negative RW-block eigenvalue (≈ −3.4e10,
   ``λ_max ≈ 1.4e12``) that exceeds ``reg_max``. Magnetorquers (weak ``m×B``)
   amplify far less, so 3+1 (one amplifier) survives the same bad config while
   3+3 (three) does not. ``ang_cost_func_type = 5`` is **not implemented** in
   ``angCostShape`` (falls through ``default:`` to the non-convex ``acos`` shape).

   **Fix = config, applied 2026-06-02.** The ADCS ``CostConfig``
   (``ADCS/controller/saltro/SALTRO_pass_settings.py``) now defaults to
   ``ang_cost_func_type = 4`` and newly exposes ``cost_hess_gauss_newton = True``
   (it previously fell through to the C++ default ``False``). With ``GN = True``
   the attitude cost Hessian is PSD **by construction**, so ``P_k`` never inherits
   a concave attitude mode for the wheels to amplify — no solver change required.

   **What does NOT help (don't re-try these):** a ``P_k`` PSD-clip after the
   Riccati update was implemented and ablated — results are *identical* with and
   without it once ``GN = True`` + type 4 are set (it is **not** load-bearing).
   The proper Gauss-Newton curvature ``f'²/(2f)`` (vs the raw shape ``f.fpp``) is
   a no-op for type 4 (both give 2); its only effect is making the ``acos``
   default itself PSD, which matters only if you must keep ``ang_cost_func_type =
   2``. Neither is needed for the default config above.

.. warning::

   **Second multi-RW do-nothing cause — a nonzero ``ang_vel_err_dir`` (or
   ``ang_vel_mag``) cost.** Same symptom as above (``ok=False``, do-nothing,
   ``RegularizationExceeded``) but a different source: the backward-pass Hessian
   addends for the ``ang_vel_err_dir`` (Lyapunov rate-direction cross-term) and
   ``ang_vel_mag`` costs are **not implemented** (``stageCostHessians`` "KNOWN
   GAP" in ``satellite.cpp``). The gradient is applied without its curvature, so
   on 3MTQ+3RW the quadratic model is inconsistent and the solve produces no
   accepted step. Found 2026-06-02 wiring P2.6 to SALTRO: with everything else
   identical, adding ``ang_vel_err_dir = 1e2`` flipped a converging plan to
   ``ok=False``. **Keep ``ang_vel_err_dir = 0`` and ``ang_vel_mag = 0``** (the
   ADCS ``CostConfig`` defaults already do); use ``ang_vel`` for rate damping.
   Proper fix = implement the missing ``(ω,ω)`` / ``(q,q)`` Hessian terms.

.. tip::

   **A SOLVE THAT CONVERGES CLEANLY CAN STILL GIVE A BAD CLOSED LOOP — and that is
   almost always a cost-tuning / plan problem, NOT a SALTRO capability limit**
   (corrected 2026-06-04, after weeks of wrongly blaming SALTRO as "limited" /
   "loose ~5 deg tracking" / "only holds ~10 deg"). Two lessons from wiring P2.6
   (cold-gas leak, anti-ram, 3MTQ+3RW):

   1. **The closed loop follows the nominal almost exactly.** In P2.6 the tracked
      pointing error and the *planned* nominal error were within noise of each
      other at every timestep. So when the closed loop looks bad, do not reach for
      "tracking is loose" or "SALTRO can't do this" — pull the active trajectory's
      nominal and look at it. The fault is in the plan (cost weights), and the
      TVLQR is faithfully reproducing it.

   2. **A momentum penalty (`rw_AM_weight`) that is too stiff makes the converged
      plan DUMP absorbed wheel momentum in a body-torquing lump.** When a constant
      disturbance (a leak) appears, the wheels absorb it (their momentum ramps); a
      stiff ``rw_AM_weight`` (1e3) then makes the very next replan plan to dump that
      momentum back to the MTQ, which torques the body → a ~5 deg transient spike
      that the tracker follows. This was misread as a SALTRO "10 deg tracking
      limitation" for weeks. A LIGHT penalty (``rw_AM_weight = 1e1``) lets the
      wheels HOLD the disturbance: no spike, sub-degree hold, clean recovery on the
      feedforward replan. (Cranking ``rw_AM`` up with ``mtq_control_weight = 0`` to
      force gentler dumping does NOT work — same lump, bigger. Continuous gentle
      desaturation needs the desat-knee, ``RWh_desat_mult``.)

   3. **SALTRO's disturbance feedforward genuinely reaches its optimizer** — the
      SALTRO controller rebuilds the C++ satellite inside ``calculate_trajectory``,
      so ``plan_for_prop``/``gendist`` set at a replan IS applied (``u_ref`` counters
      the leak). This is the OPPOSITE of OldPlanner, whose C++ ``Planner`` copies
      the satellite once at construction, so a disturbance set on ``planner_settings``
      after init was a silent no-op (it planned the undisturbed problem; the leak
      was absorbed entirely by the proportional TVLQR as a constant offset). The
      real fix (``PlanAndTrackBase._refresh_planner_if_dirty``) makes the disturbance
      reach OldPlanner too — which then DIVERGES on the disturbed problem (a 174 deg
      warm-start spike). So OldPlanner, not SALTRO, was the limited one; its
      "0.3 deg leak rejection" was an artifact of ignoring the leak.

The three layers are:

.. raw:: html

   <div class="saltro-legend" aria-label="Convergence logic tree color legend">
     <span class="saltro-pill saltro-pill-inner">Inner: line search / forward pass</span>
     <span class="saltro-pill saltro-pill-middle">Middle: iLQR subproblem</span>
     <span class="saltro-pill saltro-pill-outer">Outer: AL-iLQR constraints</span>
   </div>


How To Read The Tree
--------------------

Start at the top of the outer layer. Each AL-iLQR outer iteration calls one
iLQR subproblem. Each iLQR iteration repeatedly tries a backward pass and a
forward-pass line search while increasing regularization. The forward pass is
the only place where the state and control trajectory are actually accepted
and overwritten.

.. raw:: html

   <div class="saltro-tree">
     <section class="saltro-layer saltro-outer">
       <header>
         <span class="saltro-layer-name">Outer Layer</span>
         <h2>AL-iLQR loop</h2>
         <p>Goal: satisfy all inequality constraints, then return a trajectory only if the inner solve made real progress or converged.</p>
       </header>

       <ol class="saltro-steps">
         <li>
           <div class="saltro-node saltro-node-action">
             <strong>Initialize augmented terms</strong>
             <p>Collect each constraint vector <code>c_k</code>. Initialize <code>lambda_aug</code> and <code>mu_aug</code> with the same per-timestep sizes.</p>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-call">
             <strong>Call the iLQR subproblem</strong>
             <p>Run the middle layer with the current augmented Lagrangian penalties.</p>
           </div>
           <div class="saltro-branch saltro-middle">
             <span class="saltro-branch-label">enter middle layer</span>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Did iLQR return a non-recoverable failure?</strong>
             <p>Current recoverable statuses are <code>MaxIterations</code> and <code>RegularizationExceeded</code>, because either may still leave an improved trajectory.</p>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-bad">
               <strong>Yes</strong>
               <p>Return <code>ALILQRStatus::InnerFailed</code>.</p>
             </div>
             <div class="saltro-outcome saltro-good">
               <strong>No</strong>
               <p>Measure the maximum positive constraint violation.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Is <code>max_c <= constraint_tol</code>?</strong>
             <p>This is the AL feasibility test. It is checked after every iLQR subproblem, even if the iLQR status is not <code>Converged</code>.</p>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-good">
               <strong>Yes, and iLQR converged or accepted at least one forward-pass step</strong>
               <p>Return <code>ALILQRStatus::Converged</code>. Constraint satisfaction is valid because the trajectory was optimized or the inner cost tolerance was reached.</p>
             </div>
             <div class="saltro-outcome saltro-bad">
               <strong>Yes, but iLQR accepted zero steps</strong>
               <p>Return <code>ALILQRStatus::InnerFailed</code>. This blocks false positives where the warm start was feasible but the optimizer never improved the trajectory.</p>
             </div>
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Update <code>lambda_aug</code> and <code>mu_aug</code>, then start another AL outer iteration.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-stop">
             <strong>Outer iteration budget exhausted</strong>
             <p>If constraints never satisfy the tolerance, return <code>ALILQRStatus::MaxOuterIterations</code>.</p>
           </div>
         </li>
       </ol>
     </section>

     <section class="saltro-layer saltro-middle">
       <header>
         <span class="saltro-layer-name">Middle Layer</span>
         <h2>iLQR subproblem</h2>
         <p>Goal: locally reduce the augmented trajectory cost by alternating backward and forward passes.</p>
       </header>

       <ol class="saltro-steps">
         <li>
           <div class="saltro-node saltro-node-action">
             <strong>Start iLQR iteration</strong>
             <p>Set <code>reg = reg_init</code>. Telemetry starts with <code>accepted_steps = 0</code>.</p>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Does the backward pass factorize successfully?</strong>
             <p>The Riccati step requires a positive-definite regularized <code>Q_uu</code>.</p>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Increase regularization by <code>reg_scale</code> and retry the same iLQR iteration.</p>
             </div>
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Build feedback gains <code>K</code>, feedforward terms <code>d</code>, and expected cost terms <code>deltaV</code>.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-call">
             <strong>Run forward-pass line search</strong>
             <p>Try to roll out a new trajectory using <code>K</code>, <code>d</code>, and decreasing line-search step sizes.</p>
           </div>
           <div class="saltro-branch saltro-inner">
             <span class="saltro-branch-label">enter inner layer</span>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Did the forward pass accept a rollout?</strong>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Increase regularization by <code>reg_scale</code> and retry from the backward pass.</p>
             </div>
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Overwrite <code>X</code> and <code>U</code>. Increment <code>accepted_steps</code>, store <code>last_delta_J</code>, and store <code>final_cost</code>.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Is <code>abs(J_prev - J_new) <= cost_tol</code>?</strong>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Return <code>ILQRStatus::Converged</code> and <code>true</code>.</p>
             </div>
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Continue to the next iLQR iteration. The trajectory may still be useful because a forward pass was accepted.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-stop">
             <strong>Middle-layer terminal statuses</strong>
             <p><code>RegularizationExceeded</code> means all regularization retries failed. <code>MaxIterations</code> means the cost tolerance was not reached before the iLQR iteration budget ended.</p>
           </div>
         </li>
       </ol>
     </section>

     <section class="saltro-layer saltro-inner">
       <header>
         <span class="saltro-layer-name">Inner Layer</span>
         <h2>Forward pass and line search</h2>
         <p>Goal: find one acceptable rollout that decreases cost consistently with the expected model reduction.</p>
       </header>

       <ol class="saltro-steps">
         <li>
           <div class="saltro-node saltro-node-action">
             <strong>Try line-search step <code>alpha = 1, 1/2, 1/4, ...</code></strong>
             <p>Initialize <code>X_bar</code> and <code>U_bar</code> from the current nominal trajectory.</p>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Is the rollout dynamically valid?</strong>
             <p>Reject the trial if the state is non-finite, the timestep is invalid, dynamics throw, the next state is invalid, or quaternion normalization fails.</p>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Reject this <code>alpha</code> and try the next smaller step.</p>
             </div>
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Compute nominal cost plus augmented Lagrangian penalty terms.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Are augmented-constraint vector sizes consistent?</strong>
             <p>The line search requires <code>lambda_aug[k]</code>, <code>mu_aug[k]</code>, and <code>c_k</code> to have matching sizes.</p>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-bad">
               <strong>No</strong>
               <p>Return forward-pass failure immediately.</p>
             </div>
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Evaluate the line-search acceptance ratio.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-decision">
             <strong>Does the line-search ratio satisfy <code>beta1 <= z <= beta2</code>?</strong>
           </div>
           <div class="saltro-outcomes">
             <div class="saltro-outcome saltro-good">
               <strong>Yes</strong>
               <p>Accept the rollout, overwrite <code>X</code> and <code>U</code>, return forward-pass success.</p>
             </div>
             <div class="saltro-outcome saltro-warn">
               <strong>No</strong>
               <p>Reject this <code>alpha</code> and keep searching.</p>
             </div>
           </div>
         </li>
         <li>
           <div class="saltro-node saltro-node-stop">
             <strong>All line-search trials rejected</strong>
             <p>Return forward-pass failure. The middle layer will usually increase regularization and retry.</p>
           </div>
         </li>
       </ol>
     </section>
   </div>


Status Reference
----------------

.. list-table:: Where each status comes from and what to inspect
   :header-rows: 1
   :widths: 20 24 30 26

   * - Layer
     - Status or return
     - Meaning
     - First places to inspect
   * - Inner
     - ``forwardPass == true``
     - A line-search trial accepted and updated the trajectory.
     - Accepted ``alpha``, ``J_prev``, ``J_new``, ``deltaV``, constraint penalties.
   * - Inner
     - ``forwardPass == false``
     - No line-search step was accepted, or augmented constraint vector sizes mismatched.
     - State validity, dynamics exceptions, ``beta1``/``beta2``, ``deltaV``, ``lambda_aug`` and ``mu_aug`` sizes.
   * - Middle
     - ``ILQRStatus::Converged``
     - The latest accepted rollout reached ``abs(J_prev - J_new) <= cost_tol``.
     - ``last_delta_J`` and ``cost_tol``.
   * - Middle
     - ``ILQRStatus::MaxIterations``
     - iLQR accepted steps but never reached the cost tolerance before ``max_iters``.
     - ``accepted_steps``, ``last_delta_J``, ``max_iters``, cost scaling.
   * - Middle
     - ``ILQRStatus::RegularizationExceeded``
     - Backward or forward pass kept failing until ``reg > reg_max``.
     - Whether ``accepted_steps`` is zero, backward-pass factorization, line-search rejection pattern, ``reg_init``/``reg_scale``/``reg_max``.
   * - Outer
     - ``ALILQRStatus::Converged``
     - Constraints are within tolerance and the iLQR subproblem either converged or accepted at least one rollout.
     - ``max_constraint_violation``, ``accepted_steps``, final trajectory quality.
   * - Outer
     - ``ALILQRStatus::InnerFailed``
     - The inner solve failed in a way AL-iLQR cannot safely accept, or constraints were satisfied with zero accepted trajectory updates.
     - Warm-start feasibility, ``accepted_steps == 0``, first backward/forward failure reason.
   * - Outer
     - ``ALILQRStatus::MaxOuterIterations``
     - AL penalty updates did not drive constraints below ``constraint_tol`` before the outer iteration budget ended.
     - Constraint component traces, penalty scaling, active constraints, actuator limits.


Common Diagnosis Paths
----------------------

.. raw:: html

   <div class="saltro-diagnosis-grid">
     <article>
       <h3>Constraints satisfied, but iLQR did not converge</h3>
       <p>This can be acceptable if <code>accepted_steps > 0</code>. It means the trajectory was optimized, but the inner cost-delta tolerance was not the final stopping reason.</p>
     </article>
     <article>
       <h3>Constraints satisfied with zero accepted steps</h3>
       <p>Treat this as unsafe. The warm start may have been feasible, but the optimizer did not produce a new trajectory.</p>
     </article>
     <article>
       <h3>Regularization exceeded after accepted steps</h3>
       <p>The latest refinement attempt stalled, but previous accepted steps may still have produced a valid AL solution if constraints are now below tolerance.</p>
     </article>
     <article>
       <h3>Max outer iterations</h3>
       <p>The middle layer may be working, but AL penalty updates are not enforcing at least one active constraint quickly enough.</p>
     </article>
   </div>
