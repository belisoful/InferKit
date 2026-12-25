//
//  NFKPointCloudTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
#import "../../Sources/InferKit/NFKInferenceWireCoding.h"

static NSData *NFKCloudFloats(NSArray<NSNumber *> *values)
{
	NSMutableData *data = [NSMutableData dataWithLength:values.count * sizeof(float)];
	float *out = data.mutableBytes;
	for (NSUInteger index = 0; index < values.count; index++) {
		out[index] = values[index].floatValue;
	}
	return data;
}

@interface NFKPointCloudTests : XCTestCase
@end

@implementation NFKPointCloudTests

/*! Three points with normals and colors whose float values 8 bits cannot hold. */
- (NFKPointCloud *)triple
{
	NSError *error = nil;
	NFKPointCloud *cloud = [[NFKPointCloud alloc] initWithPositions:NFKCloudFloats(@[ @1, @2, @3, @-0.25, @0.5, @0, @0.1, @0.2, @0.3 ])
															normals:NFKCloudFloats(@[ @0, @0, @1, @0, @1, @0, @1, @0, @0 ])
															 colors:NFKCloudFloats(@[ @0.1, @0.2, @0.3, @(1.0 / 3), @0.5, @0.999, @0, @1, @0.0001 ])
															  error:&error];
	XCTAssertNotNil(cloud, @"%@", error);
	return cloud;
}

- (NSURL *)temporaryDirectory
{
	NSURL *directory = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	[NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:NULL];
	[self addTeardownBlock:^{
		[NSFileManager.defaultManager removeItemAtURL:directory error:NULL];
	}];
	return directory;
}

- (void)testThePLYRoundTripsEveryAttributeExactly
{
	NFKPointCloud *cloud = self.triple;
	NSError *error = nil;
	NFKPointCloud *read = [NFKPointCloud pointCloudWithPLYData:cloud.PLYData error:&error];
	XCTAssertEqualObjects(read, cloud, @"%@", error);
	XCTAssertEqual(read.count, (NSUInteger)3);

	NFKPointCloud *bare = [[NFKPointCloud alloc] initWithPositions:cloud.positions normals:nil colors:nil error:&error];
	NFKPointCloud *readBare = [NFKPointCloud pointCloudWithPLYData:bare.PLYData error:&error];
	XCTAssertEqualObjects(readBare, bare, @"%@", error);
	XCTAssertNil(readBare.normals);
	XCTAssertNil(readBare.colors);
}

- (void)testThePLYListsOneVertexElementWithFloatColors
{
	NSData *ply = self.triple.PLYData;
	NSRange end = [ply rangeOfData:[@"end_header\n" dataUsingEncoding:NSASCIIStringEncoding] options:0 range:NSMakeRange(0, ply.length)];
	XCTAssertNotEqual(end.location, (NSUInteger)NSNotFound);
	NSString *header = [[NSString alloc] initWithData:[ply subdataWithRange:NSMakeRange(0, NSMaxRange(end))] encoding:NSASCIIStringEncoding];
	NSString *expected = @"ply\nformat binary_little_endian 1.0\ncomment written by InferKit\nelement vertex 3\n"
						 "property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
						 "property float red\nproperty float green\nproperty float blue\nend_header\n";
	XCTAssertEqualObjects(header, expected);
	XCTAssertEqual(ply.length - NSMaxRange(end), (NSUInteger)(3 * 9 * sizeof(float)));
}

- (void)testAMeshPLYReadsAsItsVerticesWithEightBitColorsScaled
{
	float positions[9] = { 0, 0, 0, 1, 0, 0, 0, 1, 0 };
	float colors[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
	uint32_t indices[3] = { 0, 1, 2 };
	NSError *error = nil;
	NFKMesh *mesh = [[NFKMesh alloc] initWithPositions:[NSData dataWithBytes:positions length:sizeof positions] normals:nil
												colors:[NSData dataWithBytes:colors length:sizeof colors] textureCoordinates:nil
											   indices:[NSData dataWithBytes:indices length:sizeof indices] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	NFKPointCloud *cloud = [NFKPointCloud pointCloudWithPLYData:mesh.PLYData error:&error];
	XCTAssertNotNil(cloud, @"%@", error);
	XCTAssertEqualObjects(cloud.positions, mesh.positions);
	XCTAssertEqualObjects(cloud.colors, mesh.colors);
	XCTAssertNil(cloud.normals);
}

- (void)testATextPLYIsRead
{
	NSString *text = @"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
					 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n0 0 0 255 0 51\n1 2 3 0 255 0\n";
	NSError *error = nil;
	NFKPointCloud *cloud = [NFKPointCloud pointCloudWithPLYData:[text dataUsingEncoding:NSASCIIStringEncoding] error:&error];
	XCTAssertEqual(cloud.count, (NSUInteger)2, @"%@", error);
	NFKMeshVector position = [cloud positionAtIndex:1], color = [cloud colorAtIndex:0];
	XCTAssertTrue(position.x == 1 && position.y == 2 && position.z == 3);
	XCTAssertEqualWithAccuracy(color.x, 1.0f, 1e-7);
	XCTAssertEqualWithAccuracy(color.z, 0.2f, 1e-7);
}

- (void)testMismatchedLengthsAndMalformedFilesAreRefused
{
	NSError *error = nil;
	XCTAssertNil([[NFKPointCloud alloc] initWithPositions:NFKCloudFloats(@[ @0, @0 ]) normals:nil colors:nil error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);

	error = nil;
	XCTAssertNil([[NFKPointCloud alloc] initWithPositions:NFKCloudFloats(@[ @0, @0, @0 ]) normals:NFKCloudFloats(@[ @0, @0, @1, @0 ])
												   colors:nil error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);

	error = nil;
	XCTAssertNil([[NFKPointCloud alloc] initWithPositions:NFKCloudFloats(@[ @0, @0, @0 ]) normals:nil
												   colors:NFKCloudFloats(@[ @0, @0, @1, @0, @0, @1 ]) error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);

	error = nil;
	XCTAssertNil([NFKPointCloud pointCloudWithPLYData:[@"not a ply" dataUsingEncoding:NSASCIIStringEncoding] error:&error]);
	XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);

	NSMutableData *truncated = [self.triple.PLYData mutableCopy];
	truncated.length -= 4;
	error = nil;
	XCTAssertNil([NFKPointCloud pointCloudWithPLYData:truncated error:&error]);
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);
}

- (void)testAnIndexPastTheEndOrAnAbsentAttributeReadsAsZero
{
	NFKPointCloud *cloud = self.triple;
	NSUInteger indices[3] = { 3, NSNotFound, NSUIntegerMax };
	for (NSUInteger i = 0; i < 3; i++) {
		NFKMeshVector position = [cloud positionAtIndex:indices[i]], normal = [cloud normalAtIndex:indices[i]];
		NFKMeshVector color = [cloud colorAtIndex:indices[i]];
		XCTAssertTrue(position.x == 0 && position.y == 0 && position.z == 0);
		XCTAssertTrue(normal.x == 0 && normal.y == 0 && normal.z == 0);
		XCTAssertTrue(color.x == 0 && color.y == 0 && color.z == 0);
	}
	NSError *error = nil;
	NFKPointCloud *bare = [[NFKPointCloud alloc] initWithPositions:cloud.positions normals:nil colors:nil error:&error];
	NFKMeshVector normal = [bare normalAtIndex:0], color = [bare colorAtIndex:0];
	XCTAssertTrue(normal.x == 0 && normal.y == 0 && normal.z == 0, @"%@", error);
	XCTAssertTrue(color.x == 0 && color.y == 0 && color.z == 0);
}

- (void)testTheCloudArchivesAndComparesByValue
{
	NFKPointCloud *cloud = self.triple;
	NSError *error = nil;
	NSData *archive = [NSKeyedArchiver archivedDataWithRootObject:cloud requiringSecureCoding:YES error:&error];
	XCTAssertNotNil(archive, @"%@", error);
	NFKPointCloud *restored = [NSKeyedUnarchiver unarchivedObjectOfClass:NFKPointCloud.class fromData:archive error:&error];
	XCTAssertEqualObjects(restored, cloud, @"%@", error);
	XCTAssertEqual(restored.hash, cloud.hash);
	XCTAssertEqual([cloud copy], cloud);

	NFKPointCloud *bare = [[NFKPointCloud alloc] initWithPositions:cloud.positions normals:nil colors:cloud.colors error:&error];
	XCTAssertNotEqualObjects(bare, cloud);
	NSData *bareArchive = [NSKeyedArchiver archivedDataWithRootObject:bare requiringSecureCoding:YES error:&error];
	NFKPointCloud *restoredBare = [NSKeyedUnarchiver unarchivedObjectOfClass:NFKPointCloud.class fromData:bareArchive error:&error];
	XCTAssertEqualObjects(restoredBare, bare, @"%@", error);
	XCTAssertNil(restoredBare.normals);
}

- (void)testTheKeysHaveTheirValueTypeAndTheResultItsConvenience
{
	XCTAssertEqualObjects(NFKModelValueTypeForKey(NFKInputPointCloud), NFKModelValueTypePointCloud);
	XCTAssertEqualObjects(NFKModelValueTypeForOutputKey(NFKOutputPointCloud), NFKModelValueTypePointCloud);
	NFKPointCloud *cloud = self.triple;
	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{ NFKOutputPointCloud: cloud }];
	XCTAssertEqualObjects(result.pointCloud, cloud);
	NFKInferenceResult *other = [NFKInferenceResult resultWithOutputs:@{ NFKOutputPointCloud: @"not points" }];
	XCTAssertNil(other.pointCloud);
}

- (void)testValueCodingReadsThePLYAndCarriesTheCloudAsJSON
{
	NFKPointCloud *cloud = self.triple;
	NSError *error = nil;
	NSURL *directory = self.temporaryDirectory;
	NSURL *file = [directory URLByAppendingPathComponent:@"points.ply"];
	XCTAssertTrue([cloud writeToURL:file error:&error], @"%@", error);
	NFKValueCoding *coding = [[NFKValueCoding alloc] init];
	XCTAssertEqualObjects([coding valueOfType:NFKModelValueTypePointCloud fromFileURL:file error:&error], cloud, @"%@", error);

	id entry = [coding JSONValueForValue:cloud key:NFKOutputPointCloud error:&error];
	XCTAssertNotNil(entry, @"%@", error);
	XCTAssertTrue([NSJSONSerialization isValidJSONObject:entry]);
	XCTAssertEqualObjects(entry[@"$nfk"], @"pointCloud");
	XCTAssertEqualObjects(entry[@"count"], @3);
	XCTAssertEqualObjects(entry[@"normals"], @YES);
	XCTAssertEqualObjects(entry[@"colors"], @YES);
	XCTAssertEqualObjects([coding valueFromJSONValue:entry key:NFKOutputPointCloud error:&error], cloud, @"%@", error);
	XCTAssertEqualObjects([coding valueOfType:NFKModelValueTypePointCloud fromJSONValue:entry error:&error], cloud, @"%@", error);
}

- (void)testTheFileFormWritesTheCloudAsAPLYBesideItsObject
{
	NFKPointCloud *cloud = self.triple;
	NSError *error = nil;
	NSURL *directory = self.temporaryDirectory;
	NFKValueCoding *coding = [[NFKValueCoding alloc] initWithDirectoryURL:directory];
	NSDictionary *entry = [coding JSONValueForValue:cloud key:NFKOutputPointCloud error:&error];
	XCTAssertEqualObjects(entry[@"$nfk"], @"pointCloud", @"%@", error);
	XCTAssertNil(entry[@"ply"]);
	XCTAssertEqualObjects([entry[@"path"] pathExtension], @"ply");
	NSData *written = [NSData dataWithContentsOfURL:[directory URLByAppendingPathComponent:entry[@"path"]]];
	XCTAssertEqualObjects(written, cloud.PLYData);
	XCTAssertEqualObjects([coding valueFromJSONValue:entry key:NFKOutputPointCloud error:&error], cloud, @"%@", error);
}

- (void)testTheWireCarriesTheCloudAsAnArchiveOrAsJSON
{
	NFKPointCloud *cloud = self.triple;
	NSError *error = nil;
	NFKInferenceWireCoding *coder = [[NFKInferenceWireCoding alloc] initWithTemporaryDirectory:nil];
	id archived = [coder JSONValueForValue:cloud key:NFKOutputPointCloud error:&error];
	XCTAssertNotNil(archived, @"%@", error);
	XCTAssertEqualObjects([coder valueFromJSONValue:archived key:NFKOutputPointCloud error:&error], cloud, @"%@", error);

	coder.encodesValueObjectsAsJSON = YES;
	NSDictionary *object = [coder JSONValueForValue:cloud key:NFKOutputPointCloud error:&error];
	XCTAssertEqualObjects(object[@"$nfk"], @"pointCloud", @"%@", error);
	XCTAssertNotNil(object[@"ply"]);
	XCTAssertEqualObjects([coder valueFromJSONValue:object key:NFKOutputPointCloud error:&error], cloud, @"%@", error);

	NSDictionary *missing = @{ @"$nfk": @"pointCloud", @"count": @3 };
	XCTAssertNil([coder valueFromJSONValue:missing key:NFKOutputPointCloud error:&error]);
	XCTAssertTrue([error.localizedDescription containsString:@"PLY bytes under ply"], @"%@", error);
}

@end
