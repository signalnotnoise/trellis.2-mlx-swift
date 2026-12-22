import MLX

/// Dense, batch-first sampler for sparse-structure flow. The model closure
/// owns conditioning and backbone casts. Only diagnostics opt into observing evaluated states.
enum MLXFlowEulerSampler {
    enum Branch { case positive, negative }

    /// The model receives float32 state, one 1000*t per batch item and
    /// the requested conditioning branch. Its velocity must match the state.
    static func sample(
        noise: MLXArray, parameters p: SamplerParameters,
        completedSteps: Int = 0, stdDegreesOfFreedom: Int = 1, onStep: ((MLXArray) -> Void)? = nil,
        model: (MLXArray, MLXArray, Branch) throws -> MLXArray
    ) throws -> MLXArray {
        try p.validate()
        guard noise.ndim >= 2, noise.size > 0, Float(p.guidanceStrength).isFinite else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected nonempty batched noise and finite guidance")
        }
        guard (0..<p.steps).contains(completedSteps) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected at least one remaining Euler step")
        }
        // A diagnostic restart replaces only the state, preserving the original
        // time warp, guidance interval and number of schedule subdivisions.
        var state = noise.asType(.float32)
        var t = FlowEulerSampler.timestep(completedSteps, steps: p.steps, rescaleT: p.rescaleT)
        for step in (completedSteps + 1)...p.steps {
            try Task.checkCancellation()
            let next = FlowEulerSampler.timestep(step, steps: p.steps, rescaleT: p.rescaleT)
            let time = MLXArray.full([state.shape[0]], values: MLXArray(Float(1000 * t)))
            func predict(_ branch: Branch) throws -> MLXArray {
                let v = try model(state, time, branch)
                guard v.shape == state.shape else {
                    throw TRELLIS2Error.invalidConfiguration(reason: "flow velocity shape mismatch")
                }
                return v.asType(.float32)
            }

            let strength = FlowEulerSampler.effectiveGuidanceStrength(at: t, parameters: p)
            let velocity: MLXArray
            if strength == 1 || strength == 0 {
                velocity = try predict(strength == 1 ? .positive : .negative)
            } else {
                let positive = try predict(.positive)
                let negative = try predict(.negative)
                let guided = Float(strength) * positive + Float(1 - strength) * negative
                if p.guidanceRescale > 0 {
                    velocity = rescale(state: state, positive: positive, guided: guided, t: t,
                                       parameters: p, ddof: stdDegreesOfFreedom)
                } else {
                    velocity = guided
                }
            }
            state = state - Float(t - next) * velocity
            eval(state)
            onStep?(state)
            t = next
        }
        guard MLX.all(isFinite(state)).item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "nonfinite flow sample")
        }
        return state
    }

    // TRELLIS rescales predicted clean samples independently for each
    // batch item, then converts the blended prediction back to velocity.
    private static func rescale(
        state: MLXArray, positive: MLXArray, guided: MLXArray, t: Double,
        parameters p: SamplerParameters, ddof: Int
    ) -> MLXArray {
        let base = Float(1 - p.sigmaMin) * state
        let scale = Float(p.sigmaMin + (1 - p.sigmaMin) * t)
        let clean = base - scale * guided
        let reference = base - scale * positive
        let axes = 1..<state.ndim
        let target = MLX.std(reference, axes: axes, keepDims: true, ddof: ddof)
        let current = MLX.std(clean, axes: axes, keepDims: true, ddof: ddof)
        let blend = Float(p.guidanceRescale)
        let adjusted = blend * (clean * (target / current)) + (1 - blend) * clean
        return (base - adjusted) / scale
    }
}
