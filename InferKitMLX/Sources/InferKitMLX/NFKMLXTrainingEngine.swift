//
//  NFKMLXTrainingEngine.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

/// Trains the models InferKitMLX has recipes for, from Swift and from Objective-C.
///
/// An app lists ``recipes``, fills an `NFKTrainingRequest` from a recipe's ports and settings, and starts it:
///
/// ```swift
/// let engine = NFKMLXTrainingEngine.shared
/// let job = try engine.startTraining(request)
/// job.stepHandler = { _, step in print(step.index, step.loss) }
/// job.completionHandler = { job in print(job.result?.outputURL as Any, job.error as Any) }
/// ```
///
/// @discussion **One run at a time.** Runs of every engine in the process share one queue, and a run waits in
/// `NFKTrainingPhaseWaiting` until the runs started before it have ended. A run has a thread of its own, on
/// which it also reads the items.
///
/// **Items.** Each item is encoded once and kept in the temporary directory, whose size
/// `NFKTrainingJob.preparedItemsByteCount` reports. The files go when the run ends.
///
/// **Resuming.** A resumed run continues the order of the items, every random draw, the optimizer's state, and
/// the learning rate from the checkpoint's step.
///
/// **Inference during a run.** On the GPU a run holds MLX's buffer cache at zero for the whole process until it
/// ends (``NFKMLXTrainingCachePolicy/disabledOnGPU``), so another MLX model runs slower meanwhile.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXTrainingEngine)
public final class NFKMLXTrainingEngine: NSObject, NFKTrainingEngine, Sendable {

    /// The engine an app uses.
    @objc(sharedEngine) public static let shared = NFKMLXTrainingEngine()

    private static let runners: [any NFKMLXTrainingRunner] = [
        NFKMLXStableDiffusionTrainingRunner(model: .stableDiffusion15, displayName: "Stable Diffusion 1.5",
                                            memory: .stableDiffusion15),
        NFKMLXChronosTrainingRunner(),
        NFKMLXNeuralG2PTrainingRunner(),
        NFKMLXModernBERTTrainingRunner(),
        NFKMLXTripoSGTrainingRunner(variant: .base),
        NFKMLXTripoSGTrainingRunner(variant: .scribble),
        NFKMLXMIDI3DTrainingRunner(),
    ]

    /// Every run of the process, one after another: the cache policy a run sets is the process's own.
    private static let runs = DispatchQueue(label: "InferKit.training.runs", qos: .userInitiated)

    /// mlx differentiates a graph recursively, which the 512 KB stack of a dispatch thread is too small for.
    private static let stackByteCount = 16 << 20

    private let runners: [any NFKMLXTrainingRunner]

    /// An engine with every shipped recipe.
    @objc public override convenience init() {
        self.init(runners: Self.runners)
    }

    init(runners: [any NFKMLXTrainingRunner]) {
        self.runners = runners
        super.init()
    }

    @objc public var recipes: [NFKTrainingRecipe] { runners.map(\.recipe) }

    @objc public func recipes(forModelIdentifier modelIdentifier: String) -> [NFKTrainingRecipe] {
        recipes.filter { $0.modelIdentifier == modelIdentifier }
    }

    @objc public func recipe(withIdentifier identifier: String) -> NFKTrainingRecipe? {
        runner(identifier)?.recipe
    }

    @objc public func problems(with request: NFKTrainingRequest) -> [NFKTrainingProblem] {
        guard let runner = runner(request.recipeIdentifier) else {
            return [NFKTrainingProblem(key: "recipeIdentifier", code: NFKTrainingProblemUnknownRecipe,
                                       message: "There is no training recipe named \"\(request.recipeIdentifier)\".")]
        }
        let problems = runner.recipe.problems(with: request)
        guard let settings = settings(of: request, for: runner) else { return problems }
        return problems + runner.problems(with: request, settings: settings)
    }

    @objc public func memoryEstimate(for request: NFKTrainingRequest) -> NFKTrainingMemoryEstimate {
        guard let runner = runner(request.recipeIdentifier), let settings = settings(of: request, for: runner) else {
            return .unknown()
        }
        return runner.memoryEstimate(for: request, settings: settings)
    }

    /// The size an image of the request's items trains at, and what it loses, or nil for a recipe that does not
    /// scale images by area or a setting the recipe refuses. The run uses the same fit.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(imageFitForRequest:imageWidth:imageHeight:)
    public func imageFit(for request: NFKTrainingRequest, imageWidth: Int, imageHeight: Int) -> NFKMLXTrainingImageFit? {
        guard imageWidth > 0, imageHeight > 0, let runner = runner(request.recipeIdentifier),
              let multiple = runner.imageSideMultiple, let settings = settings(of: request, for: runner) else {
            return nil
        }
        return NFKMLXTrainingImageFit(imageWidth: imageWidth, imageHeight: imageHeight,
                                      resolution: settings.integer(NFKTrainingSettingResolution), sideMultiple: multiple)
    }

    public func startTraining(_ request: NFKTrainingRequest) throws -> NFKTrainingJob {
        // The caller's later changes to its request do not reach the run.
        guard let request = request.copy() as? NFKTrainingRequest else {
            throw NFKMLXTrainingRun.error(.invalidRequest, "The request cannot be copied.")
        }
        let problems = problems(with: request)
        guard problems.isEmpty, let runner = runner(request.recipeIdentifier),
              let settings = settings(of: request, for: runner) else {
            throw NFKMLXTrainingRun.error(.invalidRequest, problems.first?.message ?? "The request cannot run.",
                                          problems: problems)
        }
        let job = NFKTrainingJob()
        let run = NFKMLXTrainingRun(request: request, recipe: runner.recipe, settings: settings, job: job)
        Self.runs.async { Self.perform(run, with: runner) }
        return job
    }

    private func runner(_ identifier: String) -> (any NFKMLXTrainingRunner)? {
        runners.first { $0.recipe.identifier == identifier }
    }

    private func settings(of request: NFKTrainingRequest, for runner: any NFKMLXTrainingRunner) -> NFKMLXTrainingSettings? {
        (try? runner.recipe.resolvedSettings(request.settings)).map { NFKMLXTrainingSettings(values: $0) }
    }

    /// Runs `run` on a thread of its own and returns once it has ended.
    private static func perform(_ run: NFKMLXTrainingRun, with runner: any NFKMLXTrainingRunner) {
        let ended = DispatchSemaphore(value: 0)
        let thread = Thread {
            finish(run, with: Result {
                try withoutBufferCache { try autoreleasepool { try NFKMLXErrorScope.run { try runner.run(run) } } }
            })
            ended.signal()
        }
        thread.name = "InferKit training"
        thread.qualityOfService = .userInitiated
        thread.stackSize = stackByteCount
        thread.start()
        ended.wait()
    }

    /// Runs `body` with MLX's buffer cache held at zero on the GPU. The trainer holds it for its steps alone, and
    /// an encoder that reads images of several sizes would fill it before the first one.
    static func withoutBufferCache<T>(_ body: () throws -> T) rethrows -> T {
        guard NFKMLXGPU.metalLibraryURL != nil, NFKMLXDevice.currentType == .gpu else { return try body() }
        // Changing the limit trims the cache, which must not happen under work the GPU still reads.
        NFKMLXGPU.synchronize()
        let limit = NFKMLXGPU.cacheLimit
        NFKMLXGPU.setCacheLimit(0)
        defer {
            NFKMLXGPU.synchronize()
            NFKMLXGPU.setCacheLimit(limit)
        }
        return try body()
    }

    private static func finish(_ run: NFKMLXTrainingRun, with outcome: Result<Void, Error>) {
        // The run's arrays are gone; this returns the buffers they leave in the cache.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.synchronize()
            NFKMLXGPU.clearCache()
        }
        switch outcome {
        case .success:
            if let result = run.result {
                run.job.finish(with: result)
            } else {
                run.job.finish(withError: NFKMLXTrainingRun.error(.engineFailure, "The recipe wrote no output."))
            }
        case .failure(is CancellationError):
            run.job.finishCancelled()
        case .failure where run.job.isCancellationRequested:
            run.job.finishCancelled()
        case .failure(let error):
            run.job.finish(withError: NFKMLXTrainingRun.translated(error))
        }
    }
}
