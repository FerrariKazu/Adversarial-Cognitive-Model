// UKF and Continuous Entity State — square-root UKF explanation
// Authoritative source: 05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface UKFEntityStateProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Visual explanation of the square-root unscented Kalman filter.
 *
 * The eight-dimensional state, the committed parameter set, and the QR-only
 * update come from UKF_AND_CONTINUOUS_STATE.md.
 *
 * This illustration is not normative. UKF behavior and equations are documented
 * in the authoritative specification. Readers should refer to the source
 * documents for formal definitions and verified behavior.
 */
export function UKFEntityState({ sourceRef, caption }: UKFEntityStateProps) {
  const stateComponents: ProcessStep[] = [
    { id: "u", title: "u", body: "Box centre, horizontal, in pixels.", status: "position", tone: "input" },
    { id: "v", title: "v", body: "Box centre, vertical, in pixels.", status: "position", tone: "input" },
    { id: "logw", title: "log w", body: "Log of the positive box width.", status: "size", tone: "input" },
    { id: "logh", title: "log h", body: "Log of the positive box height.", status: "size", tone: "input" },
    { id: "udot", title: "u_dot", body: "Horizontal velocity, pixels per second.", status: "velocity", tone: "execution" },
    { id: "vdot", title: "v_dot", body: "Vertical velocity, pixels per second.", status: "velocity", tone: "execution" },
    { id: "logwdot", title: "(log w)_dot", body: "Velocity of log width, log-size units per second.", status: "velocity", tone: "execution" },
    { id: "loghdot", title: "(log h)_dot", body: "Velocity of log height, log-size units per second.", status: "velocity", tone: "execution" },
  ];

  const parameters: ProcessStep[] = [
    { id: "n", title: "n = 8", body: "State dimension.", status: "", tone: "context" },
    { id: "k", title: "κ = 0", body: "Secondary scaling parameter.", status: "", tone: "context" },
    { id: "a", title: "α = 0.9", body: "Primary scaling parameter. The committed value is interior to the admissible interval [0.5176, 1.932]; a config outside it is rejected with CONFIG_UKF_WEIGHT, not silently clamped.", status: "", tone: "context" },
    { id: "b", title: "β = 2", body: "Prior weighting parameter.", status: "", tone: "context" },
  ];

  const weights: ProcessStep[] = [
    { id: "wm0", title: "W_m⁰ = λ/(n+λ)", body: "Negative (−0.2345679…). Allowed: the mean is a direct weighted sum and negative mean weights never enter a QR factorization.", status: "−0.2345679…", tone: "model" },
    { id: "wc0", title: "W_c⁰", body: "Central covariance weight. Positive, so it can be used as a square-root weight.", status: "1.9554321…", tone: "verified" },
    { id: "wci", title: "W_cⁱ = W_mⁱ = 1/(2(n+λ))", body: "Off-centre weights, for i = 1..2n.", status: "0.07716049…", tone: "verified" },
    { id: "lambda", title: "λ = α²(n+κ) − n", body: "With n = 8, κ = 0, α = 0.9: λ = −1.52, n+λ = 6.48, c = √(n+λ) = 2.545584…", status: "", tone: "context" },
  ];

  const prediction: ProcessStep[] = [
    { id: "p1", title: "Propagate the sigma points", body: "Y_i = f(X_i, Δt) for every sigma point.", status: "", tone: "execution" },
    { id: "p2", title: "Form the predicted mean", body: "m⁻ = Σ_i W_mⁱ Y_i.", status: "", tone: "model" },
    { id: "p3", title: "Form the weighted deviations", body: "D_i = √(W_cⁱ)(Y_i − m⁻), for i = 0..2n.", status: "", tone: "model" },
    { id: "p4", title: "Compute the square root", body: "S⁻ = qr_lower([D_0, …, D_2n, S_Q]), where Q = S_Q S_Qᵀ. Then S⁻(S⁻)ᵀ = P⁻, up to roundoff.", status: "", tone: "verified" },
  ];

  const update: ProcessStep[] = [
    { id: "u1", title: "Regenerate the sigma points", body: "From (m⁻, S⁻), then propagate through h and compute z⁻ = Σ W_mⁱ Z_i.", status: "", tone: "execution" },
    { id: "u2", title: "Compute the measurement square root", body: "S_z = qr_lower([D_z,0, …, D_z,2n, S_R]) and the cross-covariance P_xz = Σ_i W_cⁱ (X_i − m⁻)(Z_i − z⁻)ᵀ.", status: "", tone: "model" },
    { id: "u3", title: "Solve for the Kalman gain", body: "K = (P_xz / S_zᵀ) / S_z, by triangular solves. Never form P_z⁻¹ explicitly.", status: "", tone: "model" },
    { id: "u4", title: "Apply the innovation", body: "m = m⁻ + K(z − z⁻), where z − z⁻ is the innovation.", status: "", tone: "verified" },
    { id: "u5", title: "Compute the posterior square root", body: "S = qr_lower([D_x − K D_z, K S_R]) — by QR, not by a Cholesky downdate.", status: "", tone: "verified" },
  ];

  return (
    <IllustrationFigure title="UKF continuous entity state" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The 8-D continuous entity state
      </h4>
      <div className="mb-4 overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText
          latex={String.raw`x = [\,u,\; v,\; \log w,\; \log h,\; \dot{u},\; \dot{v},\; (\log w)^{\cdot},\; (\log h)^{\cdot}\,]^{\mathsf{T}}`}
          display
        />
      </div>
      <FigureCardGrid items={stateComponents} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Committed UKF parameters
      </h4>
      <FigureCardGrid items={parameters} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Sigma-point weights
      </h4>
      <FigureCardGrid items={weights} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        2n + 1 = 17 sigma points
      </h4>
      <div className="overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText
          latex={String.raw`X_0 = m,\qquad X_i = m + c\,S[:,i],\qquad X_{i+n} = m - c\,S[:,i] \quad (i=1..n)`}
          display
        />
      </div>

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Prediction</h4>
      <ProcessFigure steps={prediction} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Update</h4>
      <ProcessFigure steps={update} />

      <FigureNote tone="failure">
        The filter stores (m, S) with P = S Sᵀ, where S is lower triangular. It never stores P
        alone as the primary state, and it uses no signed QR and no Cholesky downdate in the active
        algorithm.
      </FigureNote>
      <FigureNote tone="failure">
        The initial profile is 8-D image-plane. Metric 3D and moving-camera pose are out of scope
        (<code>UNSUPPORTED_METRIC_GEOMETRY</code>).
      </FigureNote>
    </IllustrationFigure>
  );
}
