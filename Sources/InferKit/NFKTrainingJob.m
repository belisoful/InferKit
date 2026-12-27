//
//  NFKTrainingJob.m
//  InferKit
//

#import "NFKTrainingJob.h"

#pragma mark - NFKTrainingStepReport

@implementation NFKTrainingStepReport

- (instancetype)initWithIndex:(NSInteger)index count:(NSInteger)count loss:(double)loss
				 learningRate:(nullable NSNumber *)learningRate gradientNorm:(nullable NSNumber *)gradientNorm
					 duration:(NSTimeInterval)duration
{
	self = [super init];
	if (self != nil) {
		_index = index;
		_count = count;
		_loss = loss;
		_learningRate = [learningRate copy];
		_gradientNorm = [gradientNorm copy];
		_duration = duration;
	}
	return self;
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

@end

#pragma mark - NFKTrainingResult

@implementation NFKTrainingResult

- (instancetype)initWithOutputURL:(NSURL *)outputURL outputKind:(NSString *)outputKind
				  modelIdentifier:(NSString *)modelIdentifier completedSteps:(NSInteger)completedSteps
					 stoppedEarly:(BOOL)stoppedEarly finalCheckpoint:(nullable NFKTrainingCheckpoint *)finalCheckpoint
{
	self = [super init];
	if (self != nil) {
		_outputURL = [outputURL copy];
		_outputKind = [outputKind copy];
		_modelIdentifier = [modelIdentifier copy];
		_completedSteps = completedSteps;
		_stoppedEarly = stoppedEarly;
		_finalCheckpoint = finalCheckpoint;
	}
	return self;
}

- (NSDictionary<NSString *, id> *)loadOptions
{
	return NFKTrainingLoadOptions(self.outputURL, self.outputKind);
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

@end

#pragma mark - NFKTrainingJob

typedef void (^NFKTrainingStepHandler)(NFKTrainingJob *, NFKTrainingStepReport *);
typedef void (^NFKTrainingCheckpointHandler)(NFKTrainingJob *, NFKTrainingCheckpoint *);
typedef void (^NFKTrainingJobHandler)(NFKTrainingJob *);

@implementation NFKTrainingJob
{
	NSLock *_lock;
	dispatch_queue_t _handlerQueue;
	NFKInferenceJobStatus _status;
	NFKTrainingPhase _phase;
	NSInteger _phaseCompletedCount;
	NSInteger _phaseTotalCount;
	double _progress;
	NSInteger _preparedItemsByteCount;
	NFKTrainingResult *_result;
	NSError *_error;
	BOOL _cancellationRequested;
	BOOL _stopRequested;

	// Steps and checkpoints in the order the run reported them. Each handler reads the list from a
	// position of its own, which is how a handler set late receives the earlier reports.
	NSMutableArray *_reports;
	NSUInteger _stepPosition;
	NSUInteger _checkpointPosition;
	BOOL _progressChanged;
	BOOL _completionDelivered;
	NFKTrainingStepHandler _stepHandler;
	NFKTrainingCheckpointHandler _checkpointHandler;
	NFKTrainingJobHandler _progressHandler;
	NFKTrainingJobHandler _completionHandler;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_lock = [[NSLock alloc] init];
		dispatch_queue_attr_t attributes = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
																				   QOS_CLASS_USER_INITIATED, 0);
		_handlerQueue = dispatch_queue_create("InferKit.training.handlers", attributes);
		_reports = [NSMutableArray array];
		_status = NFKInferenceJobStatusQueued;
		_progress = -1;
	}
	return self;
}

#pragma mark Reads

- (id)locked:(NS_NOESCAPE id (^)(void))read
{
	[_lock lock];
	id value = read();
	[_lock unlock];
	return value;
}

- (NFKInferenceJobStatus)status
{
	return [[self locked:^id { return @(self->_status); }] integerValue];
}

- (NFKTrainingPhase)phase
{
	return [[self locked:^id { return @(self->_phase); }] integerValue];
}

- (NSInteger)phaseCompletedCount
{
	return [[self locked:^id { return @(self->_phaseCompletedCount); }] integerValue];
}

- (NSInteger)phaseTotalCount
{
	return [[self locked:^id { return @(self->_phaseTotalCount); }] integerValue];
}

- (double)progress
{
	return [[self locked:^id { return @(self->_progress); }] doubleValue];
}

- (NSInteger)preparedItemsByteCount
{
	return [[self locked:^id { return @(self->_preparedItemsByteCount); }] integerValue];
}

- (BOOL)isCancellationRequested
{
	return [[self locked:^id { return @(self->_cancellationRequested); }] boolValue];
}

- (BOOL)isStopRequested
{
	return [[self locked:^id { return @(self->_stopRequested); }] boolValue];
}

- (NSArray *)reportsOfClass:(Class)reportClass
{
	NSArray *reports = [self locked:^id { return [self->_reports copy]; }];
	NSIndexSet *indexes = [reports indexesOfObjectsPassingTest:^BOOL(id report, NSUInteger index, BOOL *stop) {
		return [report isKindOfClass:reportClass];
	}];
	return [reports objectsAtIndexes:indexes];
}

- (NSArray<NFKTrainingStepReport *> *)stepReports
{
	return [self reportsOfClass:NFKTrainingStepReport.class];
}

- (NSArray<NFKTrainingCheckpoint *> *)checkpoints
{
	return [self reportsOfClass:NFKTrainingCheckpoint.class];
}

- (nullable NFKTrainingResult *)result
{
	[_lock lock];
	NFKTrainingResult *result = _result;
	[_lock unlock];
	return result;
}

- (nullable NSError *)error
{
	[_lock lock];
	NSError *error = _error;
	[_lock unlock];
	return error;
}

// Read with the lock held.
- (BOOL)isTerminal
{
	return _status == NFKInferenceJobStatusSucceeded || _status == NFKInferenceJobStatusFailed
		|| _status == NFKInferenceJobStatusCancelled;
}

#pragma mark Handlers

// Each setter releases the replaced block after unlocking: the release can run a captured object's
// dealloc, which may call back into the job.

- (void)setStepHandler:(nullable void (^)(NFKTrainingJob *, NFKTrainingStepReport *))stepHandler
{
	NFKTrainingStepHandler handler = [stepHandler copy];
	[_lock lock];
	NS_VALID_UNTIL_END_OF_SCOPE NFKTrainingStepHandler replaced = _stepHandler;
	_stepHandler = handler;
	[_lock unlock];
	[self deliver];
}

- (nullable void (^)(NFKTrainingJob *, NFKTrainingStepReport *))stepHandler
{
	[_lock lock];
	NFKTrainingStepHandler handler = _stepHandler;
	[_lock unlock];
	return handler;
}

- (void)setCheckpointHandler:(nullable void (^)(NFKTrainingJob *, NFKTrainingCheckpoint *))checkpointHandler
{
	NFKTrainingCheckpointHandler handler = [checkpointHandler copy];
	[_lock lock];
	NS_VALID_UNTIL_END_OF_SCOPE NFKTrainingCheckpointHandler replaced = _checkpointHandler;
	_checkpointHandler = handler;
	[_lock unlock];
	[self deliver];
}

- (nullable void (^)(NFKTrainingJob *, NFKTrainingCheckpoint *))checkpointHandler
{
	[_lock lock];
	NFKTrainingCheckpointHandler handler = _checkpointHandler;
	[_lock unlock];
	return handler;
}

- (void)setProgressHandler:(nullable void (^)(NFKTrainingJob *))progressHandler
{
	NFKTrainingJobHandler handler = [progressHandler copy];
	[_lock lock];
	NS_VALID_UNTIL_END_OF_SCOPE NFKTrainingJobHandler replaced = _progressHandler;
	_progressHandler = handler;
	[_lock unlock];
	[self deliver];
}

- (nullable void (^)(NFKTrainingJob *))progressHandler
{
	[_lock lock];
	NFKTrainingJobHandler handler = _progressHandler;
	[_lock unlock];
	return handler;
}

- (void)setCompletionHandler:(nullable void (^)(NFKTrainingJob *))completionHandler
{
	NFKTrainingJobHandler handler = [completionHandler copy];
	[_lock lock];
	NS_VALID_UNTIL_END_OF_SCOPE NFKTrainingJobHandler replaced = _completionHandler;
	_completionHandler = handler;
	_completionDelivered = NO;
	[_lock unlock];
	[self deliver];
}

- (nullable void (^)(NFKTrainingJob *))completionHandler
{
	[_lock lock];
	NFKTrainingJobHandler handler = _completionHandler;
	[_lock unlock];
	return handler;
}

- (void)deliver
{
	dispatch_async(_handlerQueue, ^{
		dispatch_block_t call = [self nextCall];
		while (call != nil) {
			call();
			call = [self nextCall];
		}
	});
}

// The next handler to call, or nil when every handler is up to date.
- (nullable dispatch_block_t)nextCall
{
	[_lock lock];
	dispatch_block_t call = [self nextReportCall] ?: [self nextStateCall];
	[_lock unlock];
	return call;
}

// Called with the lock held.
- (nullable dispatch_block_t)nextReportCall
{
	while (_stepPosition < _reports.count && ![_reports[_stepPosition] isKindOfClass:NFKTrainingStepReport.class]) {
		_stepPosition += 1;
	}
	while (_checkpointPosition < _reports.count
		   && ![_reports[_checkpointPosition] isKindOfClass:NFKTrainingCheckpoint.class]) {
		_checkpointPosition += 1;
	}
	BOOL stepWaits = _stepHandler != nil && _stepPosition < _reports.count;
	BOOL checkpointWaits = _checkpointHandler != nil && _checkpointPosition < _reports.count;
	if (stepWaits && (!checkpointWaits || _stepPosition < _checkpointPosition)) {
		NFKTrainingStepHandler handler = _stepHandler;
		NFKTrainingStepReport *report = _reports[_stepPosition];
		_stepPosition += 1;
		return ^{ handler(self, report); };
	}
	if (checkpointWaits) {
		NFKTrainingCheckpointHandler handler = _checkpointHandler;
		NFKTrainingCheckpoint *checkpoint = _reports[_checkpointPosition];
		_checkpointPosition += 1;
		return ^{ handler(self, checkpoint); };
	}
	return nil;
}

// Called with the lock held.
- (nullable dispatch_block_t)nextStateCall
{
	if (_progressHandler != nil && _progressChanged) {
		NFKTrainingJobHandler handler = _progressHandler;
		_progressChanged = NO;
		return ^{ handler(self); };
	}
	if (_completionHandler != nil && !_completionDelivered && [self isTerminal]) {
		NFKTrainingJobHandler handler = _completionHandler;
		_completionDelivered = YES;
		return ^{ handler(self); };
	}
	return nil;
}

#pragma mark Stopping

// A waiting job holds nothing, so it ends here, in the same critical section that finds it waiting: the
// engine's beginPhase: then finds it terminal.
- (void)requestEnd:(NS_NOESCAPE void (^)(void))record
{
	[self change:^{
		if (self->_status == NFKInferenceJobStatusQueued) {
			self->_status = NFKInferenceJobStatusCancelled;
		} else {
			record();
		}
	}];
}

- (void)cancel
{
	[self requestEnd:^{ self->_cancellationRequested = YES; }];
}

- (void)stopAndSave
{
	[self requestEnd:^{ self->_stopRequested = YES; }];
}

#pragma mark Producer

// Applies a change unless the job is terminal, then delivers what it reported.
- (BOOL)change:(NS_NOESCAPE void (^)(void))change
{
	[_lock lock];
	BOOL terminal = [self isTerminal];
	if (!terminal) {
		change();
	}
	[_lock unlock];
	if (!terminal) {
		[self deliver];
	}
	return !terminal;
}

- (BOOL)beginPhase:(NFKTrainingPhase)phase totalCount:(NSInteger)totalCount
{
	return [self change:^{
		self->_status = NFKInferenceJobStatusRunning;
		self->_phase = phase;
		self->_phaseCompletedCount = 0;
		self->_phaseTotalCount = totalCount;
		if (phase == NFKTrainingPhaseTraining && self->_progress < 0) {
			self->_progress = 0;
		}
		self->_progressChanged = YES;
	}];
}

- (void)reportCompletedCount:(NSInteger)completedCount
{
	[self change:^{ [self recordCompletedCount:completedCount]; }];
}

// Called with the lock held.
- (void)recordCompletedCount:(NSInteger)completedCount
{
	_phaseCompletedCount = completedCount;
	if (_phase == NFKTrainingPhaseTraining && _phaseTotalCount > 0) {
		_progress = (double)completedCount / (double)_phaseTotalCount;
	}
	_progressChanged = YES;
}

- (void)reportPreparedItemsByteCount:(NSInteger)byteCount
{
	[self change:^{
		self->_preparedItemsByteCount = byteCount;
		self->_progressChanged = YES;
	}];
}

- (void)reportStep:(NFKTrainingStepReport *)report
{
	[self change:^{
		[self->_reports addObject:report];
		[self recordCompletedCount:report.index + 1];
	}];
}

- (void)reportCheckpoint:(NFKTrainingCheckpoint *)checkpoint
{
	[self change:^{ [self->_reports addObject:checkpoint]; }];
}

- (void)finishWithResult:(NFKTrainingResult *)result
{
	[self change:^{
		self->_status = NFKInferenceJobStatusSucceeded;
		self->_result = result;
	}];
}

- (void)finishWithError:(NSError *)error
{
	[self change:^{
		self->_status = NFKInferenceJobStatusFailed;
		self->_error = error;
	}];
}

- (void)finishCancelled
{
	[self change:^{ self->_status = NFKInferenceJobStatusCancelled; }];
}

@end
