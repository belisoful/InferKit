//
//  NFKInferenceJobTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceResult.h>
#import <stdatomic.h>

/*! Reads its job's status when it is deallocated, then signals released. */
@interface NFKJobReaderOnRelease : NSObject
@property (nonatomic, strong) NFKInferenceJob *job;
@property (nonatomic, strong) dispatch_semaphore_t released;
@end

@implementation NFKJobReaderOnRelease

- (void)dealloc
{
	(void)_job.status;
	dispatch_semaphore_signal(_released);
}

@end

@interface NFKInferenceJobTests : XCTestCase
@end

@implementation NFKInferenceJobTests

- (void)testANewJobIsQueued
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	XCTAssertEqual(job.status, NFKInferenceJobStatusQueued);
	XCTAssertLessThan(job.progress, 0.0, @"progress is indeterminate until reported");
	XCTAssertNil(job.result);
	XCTAssertNil(job.error);
}

- (void)testReportingProgressMovesToRunning
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	[job reportProgress:0.5];
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning);
	XCTAssertEqual(job.progress, 0.5);
}

- (void)testReportingPartialResultsStreamsAndPersists
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	__block NSUInteger updates = 0;
	job.progressHandler = ^(NFKInferenceJob *j) { updates += 1; };

	[job reportProgress:0.3 partialResult:[NFKInferenceResult resultWithOutputs:@{ @"text": @"He" }]];
	XCTAssertEqualObjects([job.partialResult outputForKey:@"text"], @"He");

	[job reportProgress:0.6 partialResult:[NFKInferenceResult resultWithOutputs:@{ @"text": @"Hello" }]];
	XCTAssertEqualObjects([job.partialResult outputForKey:@"text"], @"Hello");

	// A plain progress report keeps the last partial rather than clearing it.
	[job reportProgress:0.7];
	XCTAssertEqualObjects([job.partialResult outputForKey:@"text"], @"Hello");
	XCTAssertEqual(updates, (NSUInteger)3);
}

- (void)testFinishingWithAResultSucceedsAndFiresCompletion
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	__block NFKInferenceJob *completed = nil;
	job.completionHandler = ^(NFKInferenceJob *j) { completed = j; };

	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{ @"image": @"out" }];
	[job finishWithResult:result];

	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result, result);
	XCTAssertEqual(job.progress, 1.0);
	XCTAssertEqual(completed, job);
}

- (void)testFinishingWithAnErrorFails
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	NSError *error = [NSError errorWithDomain:@"x" code:1 userInfo:nil];
	[job finishWithError:error];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqualObjects(job.error, error);
}

- (void)testCancelRunsTheCancellationHandlerAndCompletion
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	__block BOOL cancelled = NO;
	__block BOOL completed = NO;
	job.cancellationHandler = ^{ cancelled = YES; };
	job.completionHandler = ^(NFKInferenceJob *j) { completed = YES; };

	[job cancel];

	XCTAssertEqual(job.status, NFKInferenceJobStatusCancelled);
	XCTAssertTrue(cancelled);
	XCTAssertTrue(completed);
}

- (void)testTerminalStateIsFinal
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	[job finishWithResult:[NFKInferenceResult resultWithOutputs:@{}]];
	[job finishWithError:[NSError errorWithDomain:@"x" code:1 userInfo:nil]];
	[job cancel];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"later producer calls are ignored");
}

- (void)testCompletionSetAfterFinishFiresImmediately
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	[job finishWithResult:[NFKInferenceResult resultWithOutputs:@{}]];

	__block BOOL fired = NO;
	job.completionHandler = ^(NFKInferenceJob *j) { fired = YES; };
	XCTAssertTrue(fired, @"a completion set on an already-finished job fires at once");
}

- (void)testAReplacedCompletionHandlersReleaseMayReadTheJob
{
	dispatch_semaphore_t released = dispatch_semaphore_create(0);
	// On another queue, so a release under the job's lock fails the wait and leaves the test running.
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
		@autoreleasepool {
			NFKJobReaderOnRelease *reader = [[NFKJobReaderOnRelease alloc] init];
			reader.job = job;
			reader.released = released;
			job.completionHandler = ^(NFKInferenceJob *j) { (void)reader.job; };
		}
		job.completionHandler = nil;
	});
	XCTAssertEqual(dispatch_semaphore_wait(released, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)), 0);
}

- (void)testTheProgressHandlerIsReplaceableWhileProgressIsReported
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	NSUInteger rounds = 5000;
	dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t worker) {
		for (NSUInteger round = 0; round < rounds; round++) {
			if (worker == 0) {
				[job reportProgress:0.5];
				continue;
			}
			// The captured object puts each handler on the heap, freed when the next one replaces it.
			NSObject *captured = [[NSObject alloc] init];
			job.progressHandler = ^(NFKInferenceJob *j) { (void)captured.hash; };
			job.progressHandler = nil;
		}
	});
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning);
	XCTAssertNil(job.progressHandler);
}

- (void)testACancelDuringAReplacementRunsOneCancellationHandler
{
	NSUInteger rounds = 500;
	__block atomic_uint runs = 0;
	for (NSUInteger round = 0; round < rounds; round++) {
		NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
		job.cancellationHandler = ^{ atomic_fetch_add(&runs, 1); };
		dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t worker) {
			if (worker == 0) {
				[job cancel];
				return;
			}
			for (NSUInteger replacement = 0; replacement < 10; replacement++) {
				NSObject *captured = [[NSObject alloc] init];
				job.cancellationHandler = ^{
					(void)captured.hash;
					atomic_fetch_add(&runs, 1);
				};
			}
		});
	}
	XCTAssertEqual((NSUInteger)atomic_load(&runs), rounds);
}

@end
