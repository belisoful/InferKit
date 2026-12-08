//
//  NFKClassification.h
//  InferKit
//

#ifndef NFKClassification_h
#define NFKClassification_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKClassification
	@abstract   One predicted class: a label and a confidence.
	@discussion A classification or tagging backend (audio tagging, image
				classification) returns an NSArray<NFKClassification *> under NFKOutputClassifications,
				ordered most-confident first. classIndex is the model's raw class id; label is the
				human-readable name when the backend has a class list, nil when it returns indices only.
				An engine that names its classes by label alone and publishes no index for them reports
				a classIndex of -1: Vision's image classifier and SoundAnalysis's sound classifier.

				The type archives: a consumer that records a result per frame writes an array of them
				through NSKeyedArchiver with secure coding on, and reads it back with
				unarchivedObjectOfClasses:. Conformance introduced in InferKit 0.4.0.
*/
@interface NFKClassification : NSObject <NSCopying, NSSecureCoding>

/*! The class name, or nil when the backend returns a class index only. */
@property (nonatomic, readonly, nullable, copy) NSString *label;

/*! The model's class index, or -1 where the engine names a class by label alone. */
@property (nonatomic, readonly) NSInteger classIndex;

/*! The confidence in 0...1. */
@property (nonatomic, readonly) double confidence;

+ (instancetype)classificationWithLabel:(nullable NSString *)label
							 classIndex:(NSInteger)classIndex
							 confidence:(double)confidence;

- (instancetype)initWithLabel:(nullable NSString *)label
				   classIndex:(NSInteger)classIndex
				   confidence:(double)confidence NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKClassification_h */
