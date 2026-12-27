//
//  NFKTrainingItem.m
//  InferKit
//

#import "NFKTrainingItem.h"
#import "NFKTrainingRequest.h"

@implementation NFKTrainingItem

- (instancetype)initWithInputs:(NSDictionary<NSString *, id> *)inputs outputs:(NSDictionary<NSString *, id> *)outputs
{
	self = [super init];
	if (self != nil) {
		_inputs = [inputs copy];
		_outputs = [outputs copy];
	}
	return self;
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

@end

@implementation NFKTrainingItemList

- (instancetype)initWithItems:(NSArray<NFKTrainingItem *> *)items
{
	self = [super init];
	if (self != nil) {
		_items = [items copy];
	}
	return self;
}

- (NSUInteger)trainingItemCount
{
	return self.items.count;
}

- (nullable NFKTrainingItem *)trainingItemAtIndex:(NSUInteger)index error:(NSError **)error
{
	if (index < self.items.count) {
		return self.items[index];
	}
	if (error != NULL) {
		*error = [NSError errorWithDomain:NFKTrainingErrorDomain code:NFKTrainingErrorUnusableItem userInfo:@{
			NSLocalizedDescriptionKey: [NSString stringWithFormat:@"The list holds %lu items and has none at index %lu.",
										(unsigned long)self.items.count, (unsigned long)index] }];
	}
	return nil;
}

@end
