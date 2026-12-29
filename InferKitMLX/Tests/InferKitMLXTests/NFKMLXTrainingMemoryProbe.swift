//
//  NFKMLXTrainingMemoryProbe.swift
//  InferKitMLXTests
//
//  What a training run of a released model needs, for the recipes' memory estimates.
//

import Darwin
import Foundation
import InferKit
@testable import InferKitMLX

enum NFKMLXTrainingMemoryProbe {
    /// The process's highest memory footprint since it started, as the kernel records it.
    static var footprintPeak: Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.ledger_phys_footprint_peak : -1
    }

    /// The steps a release's memory is measured over: IK_TRAINING_MEMORY_STEPS, or `count`. A few steps understate a
    /// long run's peak.
    static func steps(or count: Int) -> Int {
        ProcessInfo.processInfo.environment["IK_TRAINING_MEMORY_STEPS"].flatMap { Int($0) } ?? count
    }

    static func printPeaks(of name: String, _ job: NFKTrainingJob) {
        let seconds = job.stepReports.map(\.duration).sorted()
        print("MEMORY \(name): \(seconds.count) steps, process peak \(footprintPeak) bytes, MLX peak "
              + "\(NFKMLXGPU.peakMemory) bytes, seconds median \(seconds.isEmpty ? 0 : seconds[seconds.count / 2]), "
              + "longest \(seconds.last ?? 0)")
    }
}
