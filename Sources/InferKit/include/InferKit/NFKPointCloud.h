//
//  NFKPointCloud.h
//  InferKit
//

#ifndef NFKPointCloud_h
#define NFKPointCloud_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKMesh.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKPointCloud
	@abstract   A set of points, each with a position and an optional normal and color.
	@discussion A 3D-generation backend that samples points before it builds a surface returns them
				under NFKOutputPointCloud, and one that conditions on points reads them under
				NFKInputPointCloud. Positions share NFKMesh's frame: right-handed, y up, an object
				reconstructed from a picture facing +z.
				Each attribute is one packed little-endian float32 array in point order: three floats a
				position, three a normal, three a color in 0...1 (red, green, blue). Colors are
				sRGB-encoded, as NFKMesh's vertex colors are.
				The cloud writes itself as a binary little-endian PLY with one vertex element: properties
				x, y, z, then nx, ny, nz when it has normals, then red, green, blue as float when it has
				colors. Writing the colors as float keeps them exact, so a cloud read back from its own
				PLY equals the one written. The reader takes the vertices of any PLY that
				NFKMesh's reader takes, in its text or either binary form, with 8-bit colors scaled to
				0...1. The type archives with secure coding.
				Introduced in InferKit 0.4.0.
*/
@interface NFKPointCloud : NSObject <NSCopying, NSSecureCoding>

/*! The number of points. */
@property (nonatomic, readonly) NSUInteger count;

/*! Three float32 a point: its position. */
@property (nonatomic, readonly, copy) NSData *positions;

/*! Three float32 a point: its normal, or nil when the cloud has none. */
@property (nonatomic, readonly, copy, nullable) NSData *normals;

/*! Three float32 a point: its sRGB color in 0...1, or nil when the cloud has none. */
@property (nonatomic, readonly, copy, nullable) NSData *colors;

/*!
	@method     initWithPositions:normals:colors:error:
	@abstract   A cloud from packed attribute arrays.
	@discussion Returns nil and fills error with kNFKError_InferenceUnsupported in
				NFKInferenceErrorDomain when an array is not a whole number of elements or a present
				attribute's point count differs from the positions'.
*/
- (nullable instancetype)initWithPositions:(NSData *)positions
								   normals:(nullable NSData *)normals
									colors:(nullable NSData *)colors
									 error:(NSError **)error NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;

/*! The position of point index, or zero past the last point. */
- (NFKMeshVector)positionAtIndex:(NSUInteger)index;

/*! The normal of point index, or zero past the last point or in a cloud without normals. */
- (NFKMeshVector)normalAtIndex:(NSUInteger)index;

/*! The color of point index, or zero past the last point or in a cloud without colors. */
- (NFKMeshVector)colorAtIndex:(NSUInteger)index;

/*! The cloud as a binary little-endian PLY file. */
- (NSData *)PLYData;

/*! Writes the PLY file to url. Returns NO and fills error for a failed write. */
- (BOOL)writeToURL:(NSURL *)url error:(NSError **)error;

/*! Reads the vertex element of a PLY file. A malformed file fails with NSFileReadCorruptFileError in
	NSCocoaErrorDomain. */
+ (nullable instancetype)pointCloudWithPLYData:(NSData *)data error:(NSError **)error;

/*! Reads the PLY file at url. */
+ (nullable instancetype)pointCloudWithContentsOfURL:(NSURL *)url error:(NSError **)error;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKPointCloud_h */
