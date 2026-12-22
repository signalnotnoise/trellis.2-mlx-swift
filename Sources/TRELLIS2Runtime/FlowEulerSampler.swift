import Foundation

/// Pure-Swift schedule math for upstream `FlowEulerGuidanceIntervalSampler`.
///
/// This type deliberately performs no model inference and has no MLX
/// dependency. It reproduces the two pieces of upstream sampler behaviour
/// that are independent of the model:
///
/// 1. The timestep schedule from `FlowEulerSampler.sample`:
///    `t_seq = linspace(1, 0, steps + 1)`, then each element is rescaled as
///    `rescale_t * t / (1 + (rescale_t - 1) * t)`.
/// 2. The guidance-interval predicate from `GuidanceIntervalSamplerMixin`:
///    classifier-free guidance is applied only while
///    `guidance_interval[0] <= t <= guidance_interval[1]`; outside the
///    interval the effective guidance strength is forced to 1.
public struct FlowEulerSampler: Equatable, Sendable {
    /// Minimum noise scale (`sigma_min` upstream, 1e-5 for TRELLIS.2).
    public var sigmaMin: Double

    public init(sigmaMin: Double = 1e-5) {
        self.sigmaMin = sigmaMin
    }

    /// The rescaled timestep sequence for `steps` Euler steps.
    ///
    /// Returns `steps + 1` values, starting at 1 and ending at 0, matching
    /// upstream `np.linspace(1, 0, steps + 1)` followed by the `rescale_t`
    /// warp. With `rescaleT == 1` the sequence is the plain linear spacing.
    public static func rescaledTimesteps(steps: Int, rescaleT: Double) -> [Double] {
        precondition(steps > 0, "steps must be positive")
        return (0...steps).map { index in
            timestep(index, steps: steps, rescaleT: rescaleT)
        }
    }

    static func timestep(_ index: Int, steps: Int, rescaleT: Double) -> Double {
        if index == 0 { return 1 }
        let t = 1.0 - Double(index) / Double(steps)
        return rescaleT * t / (1.0 + (rescaleT - 1.0) * t)
    }

    /// Consecutive `(t, tPrev)` pairs derived from ``rescaledTimesteps(steps:rescaleT:)``.
    public static func timestepPairs(steps: Int, rescaleT: Double) -> [(t: Double, tPrev: Double)] {
        let sequence = rescaledTimesteps(steps: steps, rescaleT: rescaleT)
        return (0..<steps).map { (t: sequence[$0], tPrev: sequence[$0 + 1]) }
    }

    /// Whether classifier-free guidance applies at timestep `t`.
    ///
    /// Mirrors `GuidanceIntervalSamplerMixin`: the interval is inclusive on
    /// both ends.
    public static func guidanceApplies(at t: Double, parameters: SamplerParameters) -> Bool {
        parameters.guidanceInterval.contains(t)
    }

    /// The guidance strength upstream would use at timestep `t`: the
    /// configured strength inside the guidance interval, exactly 1 outside it.
    public static func effectiveGuidanceStrength(at t: Double, parameters: SamplerParameters) -> Double {
        guidanceApplies(at: t, parameters: parameters) ? parameters.guidanceStrength : 1.0
    }

    /// One Euler update, mirroring `FlowEulerSampler.sample_once`:
    /// `x_prev = x_t - (t - t_prev) * v`, where `v` is the model velocity.
    public static func eulerStep(x: [Double], velocity v: [Double], t: Double, tPrev: Double) -> [Double] {
        precondition(x.count == v.count)
        let dt = t - tPrev
        return zip(x, v).map { value, velocity in value - dt * velocity }
    }
}
