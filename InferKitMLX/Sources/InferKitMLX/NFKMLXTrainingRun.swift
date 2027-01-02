//
//  NFKMLXTrainingRun.swift
//  InferKitMLX
//
//  What every recipe of NFKMLXTrainingEngine shares: the settings, the encoded items, the order they are
//  read in, the checkpoints, and the output. A recipe supplies the encoding, the network, and its fineTune.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// One recipe of ``NFKMLXTrainingEngine``.
protocol NFKMLXTrainingRunner: Sendable {
    var recipe: NFKTrainingRecipe { get }

    /// What the sides of a training image divide by, for a recipe that scales its images with
    /// ``NFKMLXTrainingImageFit``.
    var imageSideMultiple: Int? { get }

    /// The memory a run with these settings needs at its peak.
    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate

    /// The problems only this recipe can see, such as a release it does not train. Runs before anything loads.
    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem]

    /// Prepares the items, loads the network, and trains, through `run`'s methods in that order. Everything the
    /// recipe holds is released when this returns.
    func run(_ run: NFKMLXTrainingRun) throws
}

extension NFKMLXTrainingRunner {
    var imageSideMultiple: Int? { nil }

    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        .unknown()
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] { [] }
}

/// A request's settings after the recipe resolved them, so every setting has a value of its option's kind.
struct NFKMLXTrainingSettings {
    let values: [String: Any]

    func integer(_ key: String) -> Int { (values[key] as? NSNumber)?.intValue ?? 0 }
    func number(_ key: String) -> Float { (values[key] as? NSNumber)?.floatValue ?? 0 }
    func boolean(_ key: String) -> Bool { (values[key] as? NSNumber)?.boolValue ?? false }
    func string(_ key: String) -> String { values[key] as? String ?? "" }
    var steps: Int { integer(NFKTrainingSettingSteps) }
    var seed: UInt64 { UInt64(bitPattern: Int64(integer(NFKTrainingSettingSeed))) }
}

/// The order a run reads its items in: every item once per epoch, each epoch shuffled by the seed and its own
/// number, so a resumed run continues the order without having drawn the earlier epochs.
struct NFKMLXTrainingOrder {
    private let count: Int
    private let batchSize: Int
    private let seed: UInt64
    private var epoch = -1
    private var permutation = [Int]()

    init(count: Int, batchSize: Int, seed: UInt64) {
        self.count = count
        self.batchSize = max(batchSize, 1)
        self.seed = seed
    }

    /// The items of batch `index`. A batch that an epoch's end cuts short takes the rest from the next epoch.
    mutating func batch(at index: Int) -> [Int] {
        (0 ..< batchSize).map { item(at: index * batchSize + $0) }
    }

    private mutating func item(at position: Int) -> Int {
        if position / count != epoch {
            epoch = position / count
            var generator = SplitMix64(state: seed ^ (UInt64(epoch) &* 0x9E37_79B9_7F4A_7C15))
            permutation = Array(0 ..< count).shuffled(using: &generator)
        }
        return permutation[position % count]
    }

    private struct SplitMix64: RandomNumberGenerator {
        var state: UInt64

        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}

/// The order of a run whose batches hold items of one group, such as images of one size.
///
/// @discussion An epoch reads every item once: each group is shuffled and cut into batches, the last of which
/// holds what is left, and the batches of all groups are shuffled together. The seed and the batch's index decide
/// it, as in ``NFKMLXTrainingOrder``.
struct NFKMLXTrainingGroupedOrder {
    private let groups: [[Int]]
    private let batchSize: Int
    private let batchesPerEpoch: Int
    private let seed: UInt64
    private var epoch = -1
    private var batches = [[Int]]()

    /// - Parameter groups: the group of each item, in the items' order.
    init<Group: Hashable>(groups: [Group], batchSize: Int, seed: UInt64) {
        let size = max(batchSize, 1)
        var places = [Group: Int]()
        var members = [[Int]]()
        for (item, group) in groups.enumerated() {
            if let place = places[group] {
                members[place].append(item)
            } else {
                places[group] = members.count
                members.append([item])
            }
        }
        self.groups = members
        self.batchSize = size
        self.seed = seed
        batchesPerEpoch = members.reduce(0) { $0 + ($1.count + size - 1) / size }
    }

    /// The items of batch `index`.
    mutating func batch(at index: Int) -> [Int] {
        if index / batchesPerEpoch != epoch {
            epoch = index / batchesPerEpoch
            var generator = NFKMLXSplitMix64(seed: seed ^ (UInt64(epoch) &* 0x9E37_79B9_7F4A_7C15))
            batches = []
            for group in groups {
                let shuffled = group.shuffled(using: &generator)
                for start in stride(from: 0, to: shuffled.count, by: batchSize) {
                    batches.append(Array(shuffled[start ..< min(start + batchSize, shuffled.count)]))
                }
            }
            batches.shuffle(using: &generator)
        }
        return batches[index % batchesPerEpoch]
    }
}

/// The encoded items of a run, one file each in a directory the run removes when it ends.
final class NFKMLXTrainingItemStore {
    private let directory: URL
    private(set) var count = 0
    private(set) var byteCount = 0

    init() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("InferKitTraining-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    deinit {
        try? FileManager.default.removeItem(at: directory)
    }

    func append(_ arrays: [String: MLXArray]) throws {
        eval(Array(arrays.values))
        try save(arrays: arrays, url: url(count))
        count += 1
        byteCount += arrays.values.reduce(0) { $0 + $1.nbytes }
    }

    func arrays(at index: Int) throws -> [String: MLXArray] {
        let arrays = try loadArrays(url: url(index))
        eval(Array(arrays.values))
        return arrays
    }

    private func url(_ index: Int) -> URL {
        directory.appendingPathComponent("\(index).safetensors")
    }
}

/// One training run of ``NFKMLXTrainingEngine``, as its recipe drives it.
final class NFKMLXTrainingRun: @unchecked Sendable {
    let request: NFKTrainingRequest
    let recipe: NFKTrainingRecipe
    let settings: NFKMLXTrainingSettings
    let job: NFKTrainingJob

    private var completedSteps = 0
    private var written = [NFKTrainingCheckpoint]()
    private(set) var result: NFKTrainingResult?

    init(request: NFKTrainingRequest, recipe: NFKTrainingRecipe, settings: NFKMLXTrainingSettings, job: NFKTrainingJob) {
        self.request = request
        self.recipe = recipe
        self.settings = settings
        self.job = job
    }

    // MARK: Phases

    /// Reads and encodes every item. `encode` answers the arrays a step needs of one item.
    func prepareItems(_ encode: (NFKTrainingItem, Int) throws -> [String: MLXArray]) throws -> NFKMLXTrainingItemStore {
        let store = try NFKMLXTrainingItemStore()
        try eachItem(encode) { arrays in
            try store.append(arrays)
            if let failure = NFKMLXErrorScope.failure { throw failure }
            job.reportPreparedItemsByteCount(store.byteCount)
        }
        return store
    }

    /// Reads every item into memory, for a recipe whose items are a few words of text.
    func readItems<Value>(_ read: (NFKTrainingItem, Int) throws -> Value) throws -> [Value] {
        var values = [Value]()
        try eachItem(read) { values.append($0) }
        return values
    }

    private func eachItem<Value>(_ read: (NFKTrainingItem, Int) throws -> Value, keep: (Value) throws -> Void) throws {
        let source = request.items
        let count = Int(source.trainingItemCount)
        try begin(.preparingItems, count: count)
        for index in 0 ..< count {
            try verify()
            try autoreleasepool {
                try keep(try value(source, at: index, read))
            }
            job.reportCompletedCount(index + 1)
        }
    }

    private func value<Value>(_ source: NFKTrainingItemSource, at index: Int,
                              _ read: (NFKTrainingItem, Int) throws -> Value) throws -> Value {
        let item: NFKTrainingItem
        do {
            item = try source.trainingItem(at: UInt(index))
        } catch {
            throw Self.unusable(index, code: NFKTrainingProblemUnreadableValue, key: "items", underlying: error)
        }
        if let problem = recipe.problems(with: item, at: UInt(index)).first {
            throw Self.error(.unusableItem, problem.message, problems: [problem])
        }
        do {
            return try read(item, index)
        } catch let error as NFKMLXError {
            guard case .trainingDataMismatch(let reason) = error else { throw error }
            throw Self.unusable(index, code: NFKTrainingProblemUnreadableValue, key: "items",
                                underlying: Self.error(.unusableItem, reason, underlying: error))
        } catch {
            throw Self.unusable(index, code: NFKTrainingProblemUnreadableValue, key: "items", underlying: error)
        }
    }

    /// Loads what the recipe trains.
    func load<T>(_ body: () throws -> T) throws -> T {
        try begin(.loading, count: 0)
        let value = try body()
        if let failure = NFKMLXErrorScope.failure { throw failure }
        return value
    }

    /// Trains and writes the output.
    ///
    /// - Parameters:
    ///   - save: writes the network's adapter or weights to a file the model loads. The output and every
    ///     checkpoint's output go through it.
    ///   - body: the recipe's `fineTune`, given the checkpoint and the observer to pass on.
    func train<Net: Module>(_ net: Net, save: @escaping (Net, URL) throws -> Void,
                            body: (NFKMLXTrainingCheckpoint, @escaping NFKMLXTrainer.Observer) throws -> Void) throws {
        try begin(.training, count: settings.steps)
        try body(checkpoint(for: net, save: save), { [self] step in report(step) })
        if let failure = NFKMLXErrorScope.failure { throw failure }
        guard !job.isCancellationRequested else { throw CancellationError() }
        try begin(.saving, count: 0, verifying: false)
        try writeOutput { try save(net, $0) }
        let last = written.last
        result = NFKTrainingResult(
            outputURL: request.outputURL, outputKind: recipe.outputKind, modelIdentifier: recipe.modelIdentifier,
            completedSteps: completedSteps, stoppedEarly: completedSteps < settings.steps,
            finalCheckpoint: last?.completedSteps == completedSteps ? last : nil)
    }

    private func begin(_ phase: NFKTrainingPhase, count: Int, verifying: Bool = true) throws {
        if verifying { try verify() }
        guard job.beginPhase(phase, totalCount: count) else { throw CancellationError() }
    }

    /// Ends a run asked to stop before its first step: it has nothing new to save.
    private func verify() throws {
        if job.isCancellationRequested || job.isStopRequested { throw CancellationError() }
    }

    private func report(_ step: NFKMLXTrainingStep) -> Bool {
        // The arrays of a failed evaluation read as zero, so its loss is no measurement.
        guard !NFKMLXErrorScope.hasFailed else { return false }
        completedSteps = step.index + 1
        job.reportStep(NFKTrainingStepReport(
            index: step.index, count: step.count, loss: Double(step.loss),
            learningRate: step.learningRate.map { NSNumber(value: $0) },
            gradientNorm: step.gradientNorm.map { NSNumber(value: $0) }, duration: step.duration))
        return !job.isCancellationRequested && !job.isStopRequested
    }

    // MARK: Files

    private func checkpoint<Net: Module>(for net: Net, save: @escaping (Net, URL) throws -> Void) -> NFKMLXTrainingCheckpoint {
        let directory = request.checkpointDirectoryURL
        // The hooks run on the run's own thread, inside the trainer's loop.
        nonisolated(unsafe) let output = { (url: URL) in try save(net, url) }
        return NFKMLXTrainingCheckpoint(
            directory: directory ?? request.outputURL,
            everySteps: request.checkpointInterval > 0 ? request.checkpointInterval : .max,
            hooks: .init(
                resume: { [self] model, optimizer, randomState in
                    guard let url = request.resumeCheckpointURL else { return 0 }
                    completedSteps = try resume(url, model: model, optimizer: optimizer, randomState: randomState)
                    return completedSteps
                },
                writes: { [self] due, ends in
                    directory != nil && (due || ends) && !NFKMLXErrorScope.hasFailed && !job.isCancellationRequested
                },
                write: { [self] model, optimizer, randomState, steps in
                    try write(model, optimizer: optimizer, randomState: randomState, completedSteps: steps, output: output)
                }))
    }

    private static let stateName = "training.safetensors"
    private static let optimizerName = "optimizer.safetensors"
    private static let modelPrefix = "model/"

    /// What a run changes in a network: the parameters it trains and every normalization's running statistics.
    private static func changing(_ model: Module) -> [(String, MLXArray)] {
        let trainable = Set(model.trainableParameters().flattened().map(\.0))
        return model.parameters().flattened().filter {
            trainable.contains($0.0) || $0.0.hasSuffix("running_mean") || $0.0.hasSuffix("running_var")
        }
    }

    private func write(_ model: Module, optimizer: Optimizer, randomState: MLXRandom.RandomState?, completedSteps: Int,
                       output: (URL) throws -> Void) throws {
        let checkpoint = try NFKTrainingCheckpoint.write(
            request: request, recipe: recipe, completedSteps: completedSteps,
            contents: { directory, outputURL, error in
                do {
                    try output(outputURL)
                    let arrays = Dictionary(uniqueKeysWithValues: Self.changing(model).map { (Self.modelPrefix + $0.0, $0.1) })
                    eval(Array(arrays.values))
                    try MLX.save(arrays: arrays, url: directory.appendingPathComponent(Self.stateName))
                    try NFKMLXOptimizerState.save(optimizer, randomState: randomState, completedSteps: completedSteps,
                                                  to: directory.appendingPathComponent(Self.optimizerName))
                    if let failure = NFKMLXErrorScope.failure { throw failure }
                    return true
                } catch let failure {
                    error?.pointee = failure as NSError
                    return false
                }
            })
        written.append(checkpoint)
        job.reportCheckpoint(checkpoint)
        while request.checkpointsToKeep > 0, written.count > request.checkpointsToKeep {
            try? FileManager.default.removeItem(at: written.removeFirst().directoryURL)
        }
    }

    private func resume(_ url: URL, model: Module, optimizer: Optimizer,
                        randomState: MLXRandom.RandomState?) throws -> Int {
        let checkpoint = try NFKTrainingCheckpoint(directoryURL: url)
        let state = try loadArrays(url: url.appendingPathComponent(Self.stateName))
        let (moments, recorded, random, _) = try NFKMLXOptimizerState.load(from: url.appendingPathComponent(Self.optimizerName))
        eval(Array(state.values) + Array(moments.values) + (random.map { [$0] } ?? []))
        if let failure = NFKMLXErrorScope.failure { throw failure }
        let own = Self.changing(model)
        let parameters = try own.map { path, value -> (String, MLXArray) in
            guard let stored = state[Self.modelPrefix + path], stored.shape == value.shape else {
                throw Self.error(.unreadableCheckpoint, "The checkpoint at \(url.path) does not hold the state of this model.")
            }
            return (path, stored)
        }
        guard recorded == checkpoint.completedSteps, state.keys.filter({ $0.hasPrefix(Self.modelPrefix) }).count == own.count else {
            throw Self.error(.unreadableCheckpoint, "The files of the checkpoint at \(url.path) do not belong together.")
        }
        model.update(parameters: ModuleParameters.unflattened(parameters))
        try NFKMLXOptimizerState.restore(moments, into: optimizer)
        NFKMLXOptimizerState.restore(random, into: randomState)
        return checkpoint.completedSteps
    }

    /// Writes the output beside its destination and moves it there, so a file at the output's name is whole.
    private func writeOutput(_ write: (URL) throws -> Void) throws {
        let files = FileManager.default
        let scratch = request.outputURL.deletingLastPathComponent()
            .appendingPathComponent(".\(UUID().uuidString).safetensors")
        do {
            try write(scratch)
            if let failure = NFKMLXErrorScope.failure { throw failure }
            _ = try files.replaceItemAt(request.outputURL, withItemAt: scratch)
        } catch {
            try? files.removeItem(at: scratch)
            throw Self.error(.unwritableOutput, "The output was not written to \(request.outputURL.path). "
                             + error.localizedDescription, underlying: error)
        }
    }

    // MARK: Errors

    private static func unusable(_ index: Int, code: String, key: String, underlying: Error) -> NSError {
        let message = "Item \(index) cannot be used. \(underlying.localizedDescription)"
        return error(.unusableItem, message, underlying: underlying,
                     problems: [NFKTrainingProblem(key: key, code: code, message: message, itemIndex: UInt(index))])
    }

    static func error(_ code: NFKTrainingError.Code, _ message: String, underlying: Error? = nil,
                      problems: [NFKTrainingProblem]? = nil) -> NSError {
        var userInfo: [String: Any] = [NSLocalizedDescriptionKey: message]
        userInfo[NSUnderlyingErrorKey] = underlying.map { $0 as NSError }
        userInfo[NFKTrainingProblemsKey] = problems
        return NSError(domain: NFKTrainingErrorDomain, code: code.rawValue, userInfo: userInfo)
    }

    /// `error` in the training domain.
    static func translated(_ error: Error) -> NSError {
        let nsError = error as NSError
        if nsError.domain == NFKTrainingErrorDomain { return nsError }
        if case .some(.trainingDiverged) = error as? NFKMLXError {
            return Self.error(.diverged, "The loss stopped being a finite number, so the run ended without an output. "
                              + "A lower learning rate usually prevents it.", underlying: error)
        }
        return Self.error(.engineFailure, error.localizedDescription, underlying: error)
    }
}
