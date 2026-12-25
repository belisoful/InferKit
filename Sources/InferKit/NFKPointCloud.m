//
//  NFKPointCloud.m
//  InferKit
//

#import "NFKPointCloud.h"
#import "NFKErrors.h"

static BOOL NFKPointCloudInvalid(NSError **error, NSString *reason)
{
	if (error != NULL) {
		NSString *description = [NSString stringWithFormat:@"The point cloud is not well formed: %@.", reason];
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceUnsupported
								 userInfo:@{ NSLocalizedDescriptionKey: description }];
	}
	return NO;
}

static NFKMeshVector NFKPointCloudVector(NSData *_Nullable data, NSUInteger index)
{
	if (data == nil || index >= data.length / (3 * sizeof(float))) {
		return NFKMeshVectorMake(0, 0, 0);
	}
	const float *values = (const float *)data.bytes + index * 3;
	return NFKMeshVectorMake(values[0], values[1], values[2]);
}

@interface NFKPointCloud ()
@property (nonatomic, readwrite) NSUInteger count;
@property (nonatomic, readwrite, copy) NSData *positions;
@property (nonatomic, readwrite, copy, nullable) NSData *normals;
@property (nonatomic, readwrite, copy, nullable) NSData *colors;
@end

@implementation NFKPointCloud

- (nullable instancetype)initWithPositions:(NSData *)positions
								   normals:(nullable NSData *)normals
									colors:(nullable NSData *)colors
									 error:(NSError **)error
{
	NSUInteger stride = 3 * sizeof(float);
	if (positions.length % stride != 0) {
		NFKPointCloudInvalid(error, @"the positions are not three floats a point");
		return nil;
	}
	NSUInteger count = positions.length / stride;
	if (normals != nil && normals.length != positions.length) {
		NFKPointCloudInvalid(error, [NSString stringWithFormat:@"the normals do not hold three floats for each of %lu points", (unsigned long)count]);
		return nil;
	}
	if (colors != nil && colors.length != positions.length) {
		NFKPointCloudInvalid(error, [NSString stringWithFormat:@"the colors do not hold three floats for each of %lu points", (unsigned long)count]);
		return nil;
	}
	self = [super init];
	if (self != nil) {
		self.count = count;
		self.positions = positions;
		self.normals = normals;
		self.colors = colors;
	}
	return self;
}

#pragma mark - Access

- (NFKMeshVector)positionAtIndex:(NSUInteger)index
{
	return NFKPointCloudVector(self.positions, index);
}

- (NFKMeshVector)normalAtIndex:(NSUInteger)index
{
	return NFKPointCloudVector(self.normals, index);
}

- (NFKMeshVector)colorAtIndex:(NSUInteger)index
{
	return NFKPointCloudVector(self.colors, index);
}

#pragma mark - Identity

- (id)copyWithZone:(NSZone *)zone
{
	// Immutable.
	return self;
}

static BOOL NFKPointCloudOptionalDataEqual(NSData *_Nullable a, NSData *_Nullable b)
{
	return a == b || [a isEqualToData:b];
}

- (BOOL)isEqual:(id)object
{
	if (self == object) {
		return YES;
	}
	if (![object isKindOfClass:NFKPointCloud.class]) {
		return NO;
	}
	NFKPointCloud *other = object;
	return [self.positions isEqualToData:other.positions] && NFKPointCloudOptionalDataEqual(self.normals, other.normals)
		&& NFKPointCloudOptionalDataEqual(self.colors, other.colors);
}

- (NSUInteger)hash
{
	return self.positions.hash ^ self.colors.hash;
}

- (NSString *)description
{
	return [NSString stringWithFormat:@"<%@ %lu points>", NSStringFromClass(self.class), (unsigned long)self.count];
}

#pragma mark - PLY

- (NSData *)PLYData
{
	BOOL normals = self.normals != nil, colors = self.colors != nil;
	NSMutableString *header = [NSMutableString stringWithFormat:@"ply\nformat binary_little_endian 1.0\ncomment written by InferKit\n"
								"element vertex %lu\nproperty float x\nproperty float y\nproperty float z\n", (unsigned long)self.count];
	if (normals) {
		[header appendString:@"property float nx\nproperty float ny\nproperty float nz\n"];
	}
	if (colors) {
		[header appendString:@"property float red\nproperty float green\nproperty float blue\n"];
	}
	[header appendString:@"end_header\n"];
	NSMutableData *data = [[header dataUsingEncoding:NSASCIIStringEncoding] mutableCopy];
	NSUInteger width = 3 + (normals ? 3 : 0) + (colors ? 3 : 0);
	NSMutableData *body = [NSMutableData dataWithLength:self.count * width * sizeof(float)];
	float *row = body.mutableBytes;
	const float *position = self.positions.bytes, *normal = self.normals.bytes, *color = self.colors.bytes;
	for (NSUInteger index = 0; index < self.count; index++) {
		memcpy(row, position + index * 3, 3 * sizeof(float));
		row += 3;
		if (normals) {
			memcpy(row, normal + index * 3, 3 * sizeof(float));
			row += 3;
		}
		if (colors) {
			memcpy(row, color + index * 3, 3 * sizeof(float));
			row += 3;
		}
	}
	// The format is little-endian, as every supported platform is.
	[data appendData:body];
	return data;
}

- (BOOL)writeToURL:(NSURL *)url error:(NSError **)error
{
	return [self.PLYData writeToURL:url options:NSDataWritingAtomic error:error];
}

+ (nullable instancetype)pointCloudWithContentsOfURL:(NSURL *)url error:(NSError **)error
{
	NSData *data = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:error];
	return data != nil ? [self pointCloudWithPLYData:data error:error] : nil;
}

+ (nullable instancetype)pointCloudWithPLYData:(NSData *)data error:(NSError **)error
{
	NFKMesh *vertices = [NFKMesh meshWithPLYData:data error:error];
	if (vertices == nil) {
		return nil;
	}
	return [[self alloc] initWithPositions:vertices.positions normals:vertices.normals colors:vertices.colors error:error];
}

#pragma mark - NSSecureCoding

+ (BOOL)supportsSecureCoding
{
	return YES;
}

- (void)encodeWithCoder:(NSCoder *)coder
{
	[coder encodeObject:self.positions forKey:@"positions"];
	[coder encodeObject:self.normals forKey:@"normals"];
	[coder encodeObject:self.colors forKey:@"colors"];
}

- (nullable instancetype)initWithCoder:(NSCoder *)coder
{
	NSData *positions = [coder decodeObjectOfClass:NSData.class forKey:@"positions"] ?: [NSData data];
	return [self initWithPositions:positions normals:[coder decodeObjectOfClass:NSData.class forKey:@"normals"]
							colors:[coder decodeObjectOfClass:NSData.class forKey:@"colors"] error:NULL];
}

@end
