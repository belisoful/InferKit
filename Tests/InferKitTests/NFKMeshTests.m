//
//  NFKMeshTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKMesh.h>
#import <InferKit/NFKMeshMaterial.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKModelVocabulary.h>
#import <InferKit/NFKValueCoding.h>
#import <InferKit/NFKErrors.h>

static BOOL NFKVectorEqual(NFKMeshVector a, NFKMeshVector b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
static BOOL NFKUVEqual(NFKMeshTextureCoordinate a, NFKMeshTextureCoordinate b) { return a.u == b.u && a.v == b.v; }
static BOOL NFKTriangleEqual(NFKMeshTriangle a, NFKMeshTriangle b) { return a.a == b.a && a.b == b.b && a.c == b.c; }
static NFKMeshTextureCoordinate NFKUV(float u, float v) { NFKMeshTextureCoordinate t = { u, v }; return t; }
static NFKMeshTriangle NFKTri(uint32_t a, uint32_t b, uint32_t c) { NFKMeshTriangle t = { a, b, c }; return t; }
static float NFKVectorMaxDifference(NFKMeshVector a, NFKMeshVector b)
{
	return MAX(fabsf(a.x - b.x), MAX(fabsf(a.y - b.y), fabsf(a.z - b.z)));
}

@interface NFKMeshTests : XCTestCase
@end

@implementation NFKMeshTests

/*! A tetrahedron with every attribute: four vertices, four faces. */
- (NFKMesh *)tetrahedron
{
	float positions[12] = { 0, 0, 0,  1, 0, 0,  0, 1, 0,  0, 0, 1 };
	float normals[12] = { -0.577f, -0.577f, -0.577f,  1, 0, 0,  0, 1, 0,  0, 0, 1 };
	float colors[12] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  0.5f, 0.25f, 0.75f };
	float textures[8] = { 0, 0,  1, 0,  0, 1,  0.5f, 0.5f };
	uint32_t indices[12] = { 0, 2, 1,  0, 1, 3,  0, 3, 2,  1, 2, 3 };
	NSError *error = nil;
	NFKMesh *mesh = [[NFKMesh alloc] initWithPositions:[NSData dataWithBytes:positions length:sizeof positions]
											  normals:[NSData dataWithBytes:normals length:sizeof normals]
											   colors:[NSData dataWithBytes:colors length:sizeof colors]
								   textureCoordinates:[NSData dataWithBytes:textures length:sizeof textures]
											  indices:[NSData dataWithBytes:indices length:sizeof indices]
												error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	return mesh;
}

- (NFKMesh *)bareTriangle
{
	float positions[9] = { 0, 0, 0,  1, 0, 0,  0, 1, 0 };
	uint32_t indices[3] = { 0, 1, 2 };
	NSError *error = nil;
	NFKMesh *mesh = [NFKMesh meshWithPositions:[NSData dataWithBytes:positions length:sizeof positions]
									   indices:[NSData dataWithBytes:indices length:sizeof indices] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	return mesh;
}

static void NFKAssertMeshesClose(XCTestCase *test, NFKMesh *a, NFKMesh *b, float colorTolerance)
{
	XCTAssertEqual(a.vertexCount, b.vertexCount);
	XCTAssertEqual(a.faceCount, b.faceCount);
	XCTAssertEqual(a.normals != nil, b.normals != nil);
	XCTAssertEqual(a.colors != nil, b.colors != nil);
	XCTAssertEqual(a.textureCoordinates != nil, b.textureCoordinates != nil);
	for (NSUInteger i = 0; i < MIN(a.vertexCount, b.vertexCount); i++) {
		XCTAssertTrue(NFKVectorEqual([a positionAtIndex:i], [b positionAtIndex:i]), @"position %lu", (unsigned long)i);
		XCTAssertTrue(NFKVectorEqual([a normalAtIndex:i], [b normalAtIndex:i]), @"normal %lu", (unsigned long)i);
		XCTAssertTrue(NFKUVEqual([a textureCoordinateAtIndex:i], [b textureCoordinateAtIndex:i]), @"texture coordinate %lu", (unsigned long)i);
		XCTAssertLessThanOrEqual(NFKVectorMaxDifference([a colorAtIndex:i], [b colorAtIndex:i]), colorTolerance, @"color %lu", (unsigned long)i);
	}
	for (NSUInteger i = 0; i < MIN(a.faceCount, b.faceCount); i++) {
		XCTAssertTrue(NFKTriangleEqual([a faceAtIndex:i], [b faceAtIndex:i]), @"face %lu", (unsigned long)i);
	}
}

#pragma mark - Construction

- (void)testCountsAttributesAndBoundsReadBack
{
	NFKMesh *mesh = self.tetrahedron;
	XCTAssertEqual(mesh.vertexCount, 4u);
	XCTAssertEqual(mesh.faceCount, 4u);
	XCTAssertTrue(NFKVectorEqual([mesh positionAtIndex:3], NFKMeshVectorMake(0, 0, 1)));
	XCTAssertTrue(NFKVectorEqual([mesh colorAtIndex:3], NFKMeshVectorMake(0.5f, 0.25f, 0.75f)));
	XCTAssertTrue(NFKUVEqual([mesh textureCoordinateAtIndex:1], NFKUV(1, 0)));
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:1], NFKTri(0, 1, 3)));
	XCTAssertTrue(NFKVectorEqual(mesh.boundingBoxMinimum, NFKMeshVectorMake(0, 0, 0)));
	XCTAssertTrue(NFKVectorEqual(mesh.boundingBoxMaximum, NFKMeshVectorMake(1, 1, 1)));

	NFKMesh *bare = self.bareTriangle;
	XCTAssertNil(bare.normals);
	XCTAssertNil(bare.colors);
	XCTAssertTrue(NFKVectorEqual([bare normalAtIndex:0], NFKMeshVectorMake(0, 0, 0)));
	XCTAssertTrue(NFKVectorEqual([bare positionAtIndex:99], NFKMeshVectorMake(0, 0, 0)), @"an index past the end reads as zero");
}

- (void)testAnIndexOfNotFoundReadsAsZero
{
	NFKMesh *mesh = self.tetrahedron;
	// (NSUIntegerMax + 1) * stride wraps to zero.
	NSUInteger indices[2] = { NSNotFound, NSUIntegerMax };
	for (NSUInteger i = 0; i < 2; i++) {
		XCTAssertTrue(NFKVectorEqual([mesh positionAtIndex:indices[i]], NFKMeshVectorMake(0, 0, 0)));
		XCTAssertTrue(NFKVectorEqual([mesh normalAtIndex:indices[i]], NFKMeshVectorMake(0, 0, 0)));
		XCTAssertTrue(NFKVectorEqual([mesh colorAtIndex:indices[i]], NFKMeshVectorMake(0, 0, 0)));
		XCTAssertTrue(NFKUVEqual([mesh textureCoordinateAtIndex:indices[i]], NFKUV(0, 0)));
		XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:indices[i]], NFKTri(0, 0, 0)));
	}
}

- (void)testMalformedArraysAreRefused
{
	float positions[9] = { 0, 0, 0,  1, 0, 0,  0, 1, 0 };
	uint32_t indices[3] = { 0, 1, 2 };
	uint32_t outOfRange[3] = { 0, 1, 3 };
	NSData *positionData = [NSData dataWithBytes:positions length:sizeof positions];
	NSData *indexData = [NSData dataWithBytes:indices length:sizeof indices];
	NSError *error = nil;

	XCTAssertNil([NFKMesh meshWithPositions:[positionData subdataWithRange:NSMakeRange(0, 10)] indices:indexData error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);
	XCTAssertNil([NFKMesh meshWithPositions:positionData indices:[indexData subdataWithRange:NSMakeRange(0, 8)] error:NULL]);
	XCTAssertNil([NFKMesh meshWithPositions:positionData indices:[NSData dataWithBytes:outOfRange length:sizeof outOfRange] error:NULL]);
	XCTAssertNil([[NFKMesh alloc] initWithPositions:positionData normals:[positionData subdataWithRange:NSMakeRange(0, 24)] colors:nil
								 textureCoordinates:nil indices:indexData error:NULL]);
	XCTAssertNil([[NFKMesh alloc] initWithPositions:positionData normals:nil colors:nil
								 textureCoordinates:[positionData subdataWithRange:NSMakeRange(0, 16)] indices:indexData error:NULL]);
	XCTAssertNotNil([NFKMesh meshWithPositions:[NSData data] indices:[NSData data] error:NULL], @"an empty mesh is well formed");
}

- (void)testEqualityCopyingAndArchiving
{
	NFKMesh *mesh = self.tetrahedron;
	XCTAssertEqualObjects(mesh, self.tetrahedron);
	XCTAssertEqual(mesh.hash, self.tetrahedron.hash);
	XCTAssertNotEqualObjects(mesh, self.bareTriangle);
	XCTAssertEqual([mesh copy], mesh);

	NSError *error = nil;
	NSData *archive = [NSKeyedArchiver archivedDataWithRootObject:mesh requiringSecureCoding:YES error:&error];
	XCTAssertNotNil(archive, @"%@", error);
	NFKMesh *restored = [NSKeyedUnarchiver unarchivedObjectOfClass:NFKMesh.class fromData:archive error:&error];
	XCTAssertEqualObjects(restored, mesh, @"%@", error);
}

- (void)testTheResultConvenienceAndTheVocabularyNameTheMesh
{
	NFKMesh *mesh = self.bareTriangle;
	NFKInferenceResult *result = [[NFKInferenceResult alloc] initWithOutputs:@{ NFKOutputMesh: mesh }];
	XCTAssertEqualObjects(result.mesh, mesh);
	XCTAssertNil([[NFKInferenceResult alloc] initWithOutputs:@{ NFKOutputMesh: @"not a mesh" }].mesh);
	XCTAssertEqualObjects(NFKModelValueTypeForOutputKey(NFKOutputMesh), NFKModelValueTypeMesh);
	XCTAssertEqualObjects(NFKModelTaskImageTo3D, @"image-to-3d");
}

- (void)testTheSceneKeyHoldsOneMeshAnObject
{
	NSArray<NFKMesh *> *scene = @[ self.bareTriangle, self.tetrahedron ];
	NFKInferenceResult *result = [[NFKInferenceResult alloc] initWithOutputs:@{ NFKOutputMeshes: scene }];
	XCTAssertEqualObjects(result.meshes, scene);
	NSArray *mixed = @[ self.bareTriangle, @"not a mesh" ];
	XCTAssertNil([[NFKInferenceResult alloc] initWithOutputs:@{ NFKOutputMeshes: mixed }].meshes);
	XCTAssertNil([[NFKInferenceResult alloc] initWithOutputs:@{ NFKOutputMeshes: self.bareTriangle }].meshes);
	XCTAssertEqualObjects(NFKModelValueTypeForOutputKey(NFKOutputMeshes), NFKModelValueTypeMeshes);
}

- (void)testTheSceneCarriesEachMeshInItsOwnFile
{
	NSArray<NFKMesh *> *scene = @[ self.tetrahedron, self.tetrahedron ];
	NSError *error = nil;
	NSURL *directory = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	XCTAssertTrue([NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:&error], @"%@", error);
	NFKValueCoding *files = [[NFKValueCoding alloc] initWithDirectoryURL:directory];
	NSArray<NSDictionary *> *entries = [files JSONValueForValue:scene key:NFKOutputMeshes error:&error];
	XCTAssertEqual(entries.count, 2u, @"%@", error);
	XCTAssertNotEqualObjects(entries.firstObject[@"path"], entries.lastObject[@"path"]);
	NSArray<NFKMesh *> *decoded = [files valueOfType:NFKModelValueTypeMeshes fromJSONValue:entries error:&error];
	XCTAssertEqual(decoded.count, 2u, @"%@", error);
	for (NFKMesh *mesh in decoded) {
		NFKAssertMeshesClose(self, scene.firstObject, mesh, 0.5f / 255 + 1e-6f);
	}

	NSURL *obj = [directory URLByAppendingPathComponent:@"object.obj"];
	XCTAssertTrue([scene.firstObject writeToURL:obj error:&error], @"%@", error);
	NSArray<NFKMesh *> *fromFile = [files valueOfType:NFKModelValueTypeMeshes fromFileURL:obj error:&error];
	XCTAssertEqual(fromFile.count, 1u, @"a single file reads as a scene of one object: %@", error);
	[NSFileManager.defaultManager removeItemAtURL:directory error:NULL];
}

#pragma mark - Files

- (void)testOBJRoundTripKeepsEveryAttribute
{
	NFKMesh *mesh = self.tetrahedron;
	NSError *error = nil;
	NFKMesh *read = [NFKMesh meshWithOBJData:mesh.OBJData error:&error];
	XCTAssertNotNil(read, @"%@", error);
	NFKAssertMeshesClose(self, mesh, read, 1e-6f);

	NSString *text = [[NSString alloc] initWithData:mesh.OBJData encoding:NSUTF8StringEncoding];
	XCTAssertTrue([text containsString:@"\nv 0 0 1 0.5 0.25 0.75\n"], @"vertex colors ride on the v line");
	XCTAssertTrue([text containsString:@"\nf 1/1/1 3/3/3 2/2/2\n"], @"faces index 1-based with texture and normal");

	read = [NFKMesh meshWithOBJData:self.bareTriangle.OBJData error:&error];
	XCTAssertEqualObjects(read, self.bareTriangle, @"%@", error);
}

- (void)testOBJReadingResolvesPerFaceAttributeIndicesAndFansPolygons
{
	NSString *text = @"# a quad whose corners share positions but not texture coordinates\n"
		"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
		"vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.5 0.5\n"
		"vn 0 0 1\n"
		"f 1/1/1 2/2/1 3/3/1 4/4/1\n"
		"f -4/5/1 -3/5/1 -2/5/1\n";
	NSError *error = nil;
	NFKMesh *mesh = [NFKMesh meshWithOBJData:[text dataUsingEncoding:NSUTF8StringEncoding] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	XCTAssertEqual(mesh.faceCount, 3u, @"the quad fans into two triangles");
	XCTAssertEqual(mesh.vertexCount, 7u, @"the second face's corners carry a fifth texture coordinate, so they are new vertices");
	XCTAssertNotNil(mesh.normals);
	XCTAssertNil(mesh.colors);
	XCTAssertTrue(NFKUVEqual([mesh textureCoordinateAtIndex:6], NFKUV(0.5f, 0.5f)));
	XCTAssertTrue(NFKVectorEqual([mesh positionAtIndex:6], NFKMeshVectorMake(1, 1, 0)));

	XCTAssertNil([NFKMesh meshWithOBJData:[@"v 0 0 0\nf 1 2 3\n" dataUsingEncoding:NSUTF8StringEncoding] error:&error]);
	XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);
}

- (void)testPLYRoundTripQuantizesColorsToEightBits
{
	NFKMesh *mesh = self.tetrahedron;
	NSError *error = nil;
	NFKMesh *read = [NFKMesh meshWithPLYData:mesh.PLYData error:&error];
	XCTAssertNotNil(read, @"%@", error);
	NFKAssertMeshesClose(self, mesh, read, 0.5f / 255 + 1e-6f);

	NSString *header = [[NSString alloc] initWithData:[mesh.PLYData subdataWithRange:NSMakeRange(0, 60)] encoding:NSASCIIStringEncoding];
	XCTAssertTrue([header hasPrefix:@"ply\nformat binary_little_endian 1.0\n"]);
	XCTAssertEqualObjects([NFKMesh meshWithPLYData:self.bareTriangle.PLYData error:&error], self.bareTriangle, @"%@", error);
}

- (void)testPLYReadsTextAndBigEndianFormsWithOtherPropertyNames
{
	NSString *text = @"ply\nformat ascii 1.0\ncomment made by hand\n"
		"element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
		"property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
		"property float u\nproperty float v\n"
		"element face 1\nproperty list uchar int vertex_index\n"
		"element edge 1\nproperty int vertex1\nproperty int vertex2\n"
		"end_header\n"
		"0 0 0 255 0 0 255 0 0\n1 0 0 0 255 0 255 1 0\n0 1 0 0 0 255 128 0 1\n"
		"3 0 1 2\n"
		"0 1\n";
	NSError *error = nil;
	NFKMesh *mesh = [NFKMesh meshWithPLYData:[text dataUsingEncoding:NSASCIIStringEncoding] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	XCTAssertEqual(mesh.vertexCount, 3u);
	XCTAssertEqual(mesh.faceCount, 1u);
	XCTAssertNil(mesh.normals);
	XCTAssertTrue(NFKVectorEqual([mesh colorAtIndex:2], NFKMeshVectorMake(0, 0, 1)));
	XCTAssertTrue(NFKUVEqual([mesh textureCoordinateAtIndex:1], NFKUV(1, 0)));
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:0], NFKTri(0, 1, 2)));

	// The same triangle, binary big-endian, with double positions and a quad face.
	NSMutableData *big = [[@"ply\nformat binary_big_endian 1.0\nelement vertex 4\nproperty double x\nproperty double y\nproperty double z\n"
							"element face 1\nproperty list uchar uint vertex_indices\nend_header\n" dataUsingEncoding:NSASCIIStringEncoding] mutableCopy];
	double corners[12] = { 0, 0, 0,  1, 0, 0,  1, 1, 0,  0, 1, 0 };
	for (int i = 0; i < 12; i++) {
		uint64_t bits;
		memcpy(&bits, &corners[i], 8);
		bits = CFSwapInt64HostToBig(bits);
		[big appendBytes:&bits length:8];
	}
	uint8_t four = 4;
	[big appendBytes:&four length:1];
	for (uint32_t index = 0; index < 4; index++) {
		uint32_t swapped = CFSwapInt32HostToBig(index);
		[big appendBytes:&swapped length:4];
	}
	mesh = [NFKMesh meshWithPLYData:big error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	XCTAssertEqual(mesh.faceCount, 2u, @"the quad fans");
	XCTAssertTrue(NFKVectorEqual([mesh positionAtIndex:2], NFKMeshVectorMake(1, 1, 0)));
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:1], NFKTri(0, 2, 3)));

	XCTAssertNil([NFKMesh meshWithPLYData:[big subdataWithRange:NSMakeRange(0, big.length - 3)] error:&error], @"a truncated body is refused");
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);
	XCTAssertNil([NFKMesh meshWithPLYData:[@"not a ply" dataUsingEncoding:NSASCIIStringEncoding] error:&error]);
}

- (void)testAPLYListCountPastTheBodyIsRefused
{
	NSMutableData *binary = [[@"ply\nformat binary_little_endian 1.0\nelement face 1\n"
							   "property list uint uint vertex_indices\nend_header\n" dataUsingEncoding:NSASCIIStringEncoding] mutableCopy];
	uint32_t body[4] = { 0xFFFFFFFF, 0, 1, 2 };
	[binary appendBytes:body length:sizeof body];
	NSString *text = @"ply\nformat ascii 1.0\nelement face 1\nproperty list uint uint vertex_indices\nend_header\n100000000 0 1 2\n";
	NSData *ascii = [text dataUsingEncoding:NSASCIIStringEncoding];
	for (NSData *file in @[ binary, ascii ]) {
		NSError *error = nil;
		XCTAssertNil([NFKMesh meshWithPLYData:file error:&error]);
		XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
		XCTAssertEqual(error.code, NSFileReadCorruptFileError);
	}
}

- (void)testANegativePLYFaceIndexIsRefusedAndANegativeValueInAnotherListIsNot
{
	NSString *header = @"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
		"element face 1\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\nend_header\n"
		"0 0 0\n1 0 0\n0 1 0\n";
	NSError *error = nil;
	NSString *negativeIndex = [header stringByAppendingString:@"3 0 1 -1 0\n"];
	XCTAssertNil([NFKMesh meshWithPLYData:[negativeIndex dataUsingEncoding:NSASCIIStringEncoding] error:&error]);
	XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);

	NSString *negativeCoordinate = [header stringByAppendingString:@"3 0 1 2 2 -0.5 0.5\n"];
	NFKMesh *mesh = [NFKMesh meshWithPLYData:[negativeCoordinate dataUsingEncoding:NSASCIIStringEncoding] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:0], NFKTri(0, 1, 2)));
}

- (void)testAPLYElementCountPastTheBodyIsRefusedAndAnElementWithoutPropertiesIsSkipped
{
	NSString *vertices = @"property float x\nproperty float y\nproperty float z\n";
	NSString *body = @"0 0 0\n1 0 0\n0 1 0\n";
	NSError *error = nil;
	NSString *empty = [NSString stringWithFormat:@"ply\nformat ascii 1.0\nelement foo 9000000000000000000\nelement vertex 3\n%@end_header\n%@",
					   vertices, body];
	NFKMesh *mesh = [NFKMesh meshWithPLYData:[empty dataUsingEncoding:NSASCIIStringEncoding] error:&error];
	XCTAssertNotNil(mesh, @"%@", error);
	XCTAssertEqual(mesh.vertexCount, 3u);

	for (NSString *format in @[ @"ascii", @"binary_little_endian" ]) {
		NSString *huge = [NSString stringWithFormat:@"ply\nformat %@ 1.0\nelement vertex 9000000000000000000\n%@end_header\n%@",
						  format, vertices, body];
		error = nil;
		XCTAssertNil([NFKMesh meshWithPLYData:[huge dataUsingEncoding:NSASCIIStringEncoding] error:&error], @"%@", format);
		XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
		XCTAssertEqual(error.code, NSFileReadCorruptFileError);
	}
}

/*! The bare triangle's GLB file with its JSON document changed by edit. */
- (NSData *)triangleGLBWithDocument:(void (^)(NSMutableDictionary *document))edit
{
	return [self GLBOfMesh:self.bareTriangle withDocument:edit];
}

/*! mesh's GLB file with its JSON document changed by edit. */
- (NSData *)GLBOfMesh:(NFKMesh *)mesh withDocument:(void (^)(NSMutableDictionary *document))edit
{
	NSData *glb = mesh.GLBData;
	uint32_t jsonLength = 0;
	[glb getBytes:&jsonLength range:NSMakeRange(12, 4)];
	jsonLength = CFSwapInt32LittleToHost(jsonLength);
	NSMutableDictionary *document = [NSJSONSerialization JSONObjectWithData:[glb subdataWithRange:NSMakeRange(20, jsonLength)]
																   options:NSJSONReadingMutableContainers error:NULL];
	edit(document);
	NSMutableData *json = [[NSJSONSerialization dataWithJSONObject:document options:0 error:NULL] mutableCopy];
	while (json.length % 4 != 0) {
		[json appendBytes:" " length:1];
	}
	NSData *binaryChunk = [glb subdataWithRange:NSMakeRange(20 + jsonLength, glb.length - 20 - jsonLength)];
	uint32_t fileLength = CFSwapInt32HostToLittle((uint32_t)(20 + json.length + binaryChunk.length));
	uint32_t newLength = CFSwapInt32HostToLittle((uint32_t)json.length);
	NSMutableData *file = [[glb subdataWithRange:NSMakeRange(0, 20)] mutableCopy];
	[file replaceBytesInRange:NSMakeRange(8, 4) withBytes:&fileLength];
	[file replaceBytesInRange:NSMakeRange(12, 4) withBytes:&newLength];
	[file appendData:json];
	[file appendData:binaryChunk];
	return file;
}

- (void)testMalformedGLBDocumentValuesAreRefused
{
	NSError *error = nil;
	NSData *unchanged = [self triangleGLBWithDocument:^(NSMutableDictionary *document) {}];
	XCTAssertEqualObjects([NFKMesh meshWithGLBData:unchanged error:&error], self.bareTriangle, @"%@", error);

	NSDictionary<NSString *, void (^)(NSMutableDictionary *)> *edits = @{
		@"a null buffer view": ^(NSMutableDictionary *document) { document[@"accessors"][0][@"bufferView"] = NSNull.null; },
		@"a mesh that is a number": ^(NSMutableDictionary *document) { document[@"meshes"] = @[ @1 ]; },
		@"a primitive that is a number": ^(NSMutableDictionary *document) { document[@"meshes"][0][@"primitives"] = @[ @1 ]; },
		@"attributes that are an array": ^(NSMutableDictionary *document) { document[@"meshes"][0][@"primitives"][0][@"attributes"] = @[]; },
		@"a null accessor index": ^(NSMutableDictionary *document) { document[@"meshes"][0][@"primitives"][0][@"indices"] = NSNull.null; },
		@"a null mode": ^(NSMutableDictionary *document) { document[@"meshes"][0][@"primitives"][0][@"mode"] = NSNull.null; },
		@"a null normalized flag": ^(NSMutableDictionary *document) { document[@"accessors"][0][@"normalized"] = NSNull.null; },
		@"a negative view offset": ^(NSMutableDictionary *document) { document[@"bufferViews"][0][@"byteOffset"] = @-8; },
		@"a negative accessor offset": ^(NSMutableDictionary *document) { document[@"accessors"][0][@"byteOffset"] = @-8; },
		// (count - 1) * 2^32 is 2^64, which wraps to zero.
		@"a count whose product wraps": ^(NSMutableDictionary *document) {
			document[@"accessors"][0][@"count"] = @4294967297;
			document[@"bufferViews"][0][@"byteStride"] = @4294967296;
		},
	};
	for (NSString *name in edits) {
		error = nil;
		XCTAssertNil([NFKMesh meshWithGLBData:[self triangleGLBWithDocument:edits[name]] error:&error], @"%@", name);
		XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain, @"%@", name);
		XCTAssertEqual(error.code, NSFileReadCorruptFileError, @"%@", name);
	}
}

/*! A GLB file of two primitives that each hold the bare triangle's three vertices, with the second
	primitive's indices replaced by the bytes of indices, read as componentType. */
- (NSData *)twoPrimitiveGLBWithSecondIndices:(NSData *)indices componentType:(NSNumber *)componentType
{
	float positions[9] = { 0, 0, 0,  1, 0, 0,  0, 1, 0 };
	uint32_t faces[6] = { 0, 1, 2,  0, 1, 2 };
	NFKMesh *mesh = [NFKMesh meshWithPositions:[NSData dataWithBytes:positions length:sizeof positions]
									   indices:[NSData dataWithBytes:faces length:sizeof faces] error:NULL];
	__block NSUInteger fromEnd = 0;
	NSMutableData *file = [[self GLBOfMesh:mesh withDocument:^(NSMutableDictionary *document) {
		NSMutableDictionary *first = document[@"meshes"][0][@"primitives"][0];
		NSMutableDictionary *firstIndices = document[@"accessors"][[first[@"indices"] unsignedIntegerValue]];
		firstIndices[@"count"] = @3;
		NSMutableDictionary *secondIndices = [firstIndices mutableCopy];
		secondIndices[@"byteOffset"] = @12;
		secondIndices[@"componentType"] = componentType;
		[document[@"accessors"] addObject:secondIndices];
		NSMutableDictionary *second = [first mutableCopy];
		second[@"indices"] = @([document[@"accessors"] count] - 1);
		[document[@"meshes"][0][@"primitives"] addObject:second];
		NSDictionary *view = document[@"bufferViews"][[firstIndices[@"bufferView"] unsignedIntegerValue]];
		fromEnd = [document[@"buffers"][0][@"byteLength"] unsignedIntegerValue] - [view[@"byteOffset"] unsignedIntegerValue] - 12;
	}] mutableCopy];
	[file replaceBytesInRange:NSMakeRange(file.length - fromEnd, indices.length) withBytes:indices.bytes];
	return file;
}

- (void)testAGLBIndexOutsideItsOwnPrimitiveIsRefused
{
	uint32_t valid[3] = { 2, 1, 0 };
	NSError *error = nil;
	NFKMesh *mesh = [NFKMesh meshWithGLBData:[self twoPrimitiveGLBWithSecondIndices:[NSData dataWithBytes:valid length:sizeof valid]
																	  componentType:@5125] error:&error];
	XCTAssertEqual(mesh.vertexCount, 6u, @"%@", error);
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:0], NFKTri(0, 1, 2)));
	XCTAssertTrue(NFKTriangleEqual([mesh faceAtIndex:1], NFKTri(5, 4, 3)));

	// Three vertices precede the second primitive, so each wrapped index lands on one of them.
	uint32_t wrapping[3] = { 0xFFFFFFFF, 1, 0 };
	int8_t negative[3] = { -1, 1, 0 };
	NSData *pastTheFirst = [self GLBOfMesh:self.bareTriangle withDocument:^(NSMutableDictionary *document) {
		NSMutableDictionary *first = document[@"meshes"][0][@"primitives"][0];
		NSMutableDictionary *shorter = [document[@"accessors"][[first[@"attributes"][@"POSITION"] unsignedIntegerValue]] mutableCopy];
		shorter[@"count"] = @2;
		[document[@"accessors"] addObject:shorter];
		[document[@"meshes"][0][@"primitives"] addObject:@{ @"attributes": [first[@"attributes"] copy], @"indices": first[@"indices"] }];
		first[@"attributes"] = @{ @"POSITION": @([document[@"accessors"] count] - 1) };
	}];
	NSDictionary<NSString *, NSData *> *files = @{
		@"a 32-bit index that wraps": [self twoPrimitiveGLBWithSecondIndices:[NSData dataWithBytes:wrapping length:sizeof wrapping] componentType:@5125],
		@"a negative index": [self twoPrimitiveGLBWithSecondIndices:[NSData dataWithBytes:negative length:sizeof negative] componentType:@5120],
		@"an index into the next primitive": pastTheFirst,
	};
	for (NSString *name in files) {
		error = nil;
		XCTAssertNil([NFKMesh meshWithGLBData:files[name] error:&error], @"%@", name);
		XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain, @"%@", name);
		XCTAssertEqual(error.code, NSFileReadCorruptFileError, @"%@", name);
	}
}

- (void)testAGLBAttributeThatDoesNotNumberOnePerPositionIsRefused
{
	for (NSString *attribute in @[ @"NORMAL", @"COLOR_0", @"TEXCOORD_0" ]) {
		NSData *file = [self GLBOfMesh:self.tetrahedron withDocument:^(NSMutableDictionary *document) {
			NSNumber *accessor = document[@"meshes"][0][@"primitives"][0][@"attributes"][attribute];
			document[@"accessors"][accessor.unsignedIntegerValue][@"count"] = @3;
		}];
		NSError *error = nil;
		XCTAssertNil([NFKMesh meshWithGLBData:file error:&error], @"%@", attribute);
		XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain, @"%@", attribute);
		XCTAssertEqual(error.code, NSFileReadCorruptFileError, @"%@", attribute);
	}
}

- (void)testAGLBTextureViewOutsideTheBinaryChunkLeavesTheTextureOut
{
	NSArray *offsets = @[ @-8, NSNull.null, @1e18 ];
	for (id offset in offsets) {
		NSData *file = [self triangleGLBWithDocument:^(NSMutableDictionary *document) {
			[document[@"bufferViews"] addObject:@{ @"buffer": @0, @"byteOffset": offset, @"byteLength": @16 }];
			document[@"images"] = @[ @{ @"bufferView": @([document[@"bufferViews"] count] - 1), @"mimeType": @"image/png" } ];
			document[@"textures"] = @[ @{ @"source": @0 } ];
			document[@"materials"] = @[ @{ @"normalTexture": @{ @"index": @0 } } ];
			document[@"meshes"][0][@"primitives"][0][@"material"] = @0;
		}];
		NSError *error = nil;
		NFKMesh *mesh = [NFKMesh meshWithGLBData:file error:&error];
		XCTAssertNotNil(mesh, @"%@", error);
		XCTAssertNotNil(mesh.material);
		XCTAssertNil(mesh.material.normalTexture, @"byteOffset %@", offset);
	}
}

- (void)testAGLBFileOfANonFinitePositionIsRefused
{
	float values[2] = { INFINITY, NAN };
	for (NSUInteger i = 0; i < 2; i++) {
		// The bounds of these positions are finite when the value is NaN.
		float positions[9] = { 0, 0, 0,  1, values[i], 0,  0, 1, 0 };
		NFKMesh *mesh = [NFKMesh meshWithPositions:[NSData dataWithBytes:positions length:sizeof positions] indices:[NSData data] error:NULL];
		XCTAssertNotNil(mesh);
		XCTAssertEqual(mesh.GLBData.length, 0u);
		NSString *name = [NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"glb"];
		NSURL *url = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:name];
		NSError *error = nil;
		XCTAssertFalse([mesh writeToURL:url error:&error]);
		XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
		XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);
		XCTAssertFalse([NSFileManager.defaultManager fileExistsAtPath:url.path]);
	}
}

- (void)testGLBRoundTripAndLayout
{
	NFKMesh *mesh = self.tetrahedron;
	NSData *glb = mesh.GLBData;
	const uint8_t *bytes = glb.bytes;
	XCTAssertEqual(memcmp(bytes, "glTF", 4), 0);
	uint32_t length;
	memcpy(&length, bytes + 8, 4);
	XCTAssertEqual(CFSwapInt32LittleToHost(length), (uint32_t)glb.length);
	XCTAssertEqual(glb.length % 4, 0u);

	uint32_t jsonLength;
	memcpy(&jsonLength, bytes + 12, 4);
	NSError *error = nil;
	NSDictionary *document = [NSJSONSerialization JSONObjectWithData:[glb subdataWithRange:NSMakeRange(20, CFSwapInt32LittleToHost(jsonLength))]
															options:0 error:&error];
	XCTAssertNotNil(document, @"%@", error);
	XCTAssertEqualObjects(document[@"asset"][@"version"], @"2.0");
	NSDictionary *primitive = document[@"meshes"][0][@"primitives"][0];
	XCTAssertEqualObjects([NSSet setWithArray:[primitive[@"attributes"] allKeys]],
						  ([NSSet setWithArray:@[ @"POSITION", @"NORMAL", @"COLOR_0", @"TEXCOORD_0" ]]));
	NSDictionary *positions = document[@"accessors"][[primitive[@"attributes"][@"POSITION"] unsignedIntegerValue]];
	XCTAssertEqualObjects(positions[@"max"], (@[ @1, @1, @1 ]));
	XCTAssertEqualObjects(positions[@"componentType"], @5126);
	NSDictionary *indices = document[@"accessors"][[primitive[@"indices"] unsignedIntegerValue]];
	XCTAssertEqualObjects(indices[@"count"], @12);
	XCTAssertEqualObjects(indices[@"componentType"], @5125);

	NFKMesh *read = [NFKMesh meshWithGLBData:glb error:&error];
	XCTAssertNotNil(read, @"%@", error);
	NFKAssertMeshesClose(self, mesh, read, 1e-6f);
	XCTAssertEqualObjects([NFKMesh meshWithGLBData:self.bareTriangle.GLBData error:&error], self.bareTriangle, @"%@", error);

	XCTAssertNil([NFKMesh meshWithGLBData:[glb subdataWithRange:NSMakeRange(0, 20 + CFSwapInt32LittleToHost(jsonLength))] error:&error],
				 @"a file with no binary chunk is refused");
	XCTAssertEqual(error.code, NSFileReadCorruptFileError);
}

- (void)testGLBColorsAreLinearAndReadBackAsSRGB
{
	NFKMesh *mesh = self.tetrahedron;
	NSData *glb = mesh.GLBData;
	uint32_t jsonLength = 0;
	[glb getBytes:&jsonLength range:NSMakeRange(12, 4)];
	jsonLength = CFSwapInt32LittleToHost(jsonLength);
	NSDictionary *document = [NSJSONSerialization JSONObjectWithData:[glb subdataWithRange:NSMakeRange(20, jsonLength)] options:0 error:NULL];
	NSDictionary *accessor = document[@"accessors"][[document[@"meshes"][0][@"primitives"][0][@"attributes"][@"COLOR_0"] unsignedIntegerValue]];
	NSDictionary *view = document[@"bufferViews"][[accessor[@"bufferView"] unsignedIntegerValue]];
	float linear[12];
	[glb getBytes:linear range:NSMakeRange(20 + jsonLength + 8 + [view[@"byteOffset"] unsignedIntegerValue], sizeof linear)];
	float expected[12] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  0.21404114f, 0.050876088f, 0.52252155f };
	for (NSUInteger i = 0; i < 12; i++) {
		XCTAssertEqualWithAccuracy(linear[i], expected[i], 1e-7f, @"COLOR_0 component %lu is linear, as glTF defines it", (unsigned long)i);
	}

	NSError *error = nil;
	NFKMesh *read = [NFKMesh meshWithGLBData:glb error:&error];
	XCTAssertNotNil(read, @"%@", error);
	for (NSUInteger i = 0; i < mesh.vertexCount; i++) {
		XCTAssertLessThanOrEqual(NFKVectorMaxDifference([read colorAtIndex:i], [mesh colorAtIndex:i]), 3e-8f, @"color %lu reads back as sRGB", (unsigned long)i);
	}
}

- (void)testWritingAndReadingByExtension
{
	NFKMesh *mesh = self.tetrahedron;
	NSURL *directory = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	NSError *error = nil;
	XCTAssertTrue([NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:&error], @"%@", error);
	for (NSString *extension in @[ @"obj", @"ply", @"glb" ]) {
		NSURL *url = [directory URLByAppendingPathComponent:[@"object." stringByAppendingString:extension]];
		XCTAssertTrue([mesh writeToURL:url error:&error], @"%@", error);
		NFKMesh *read = [NFKMesh meshWithContentsOfURL:url error:&error];
		XCTAssertNotNil(read, @"%@", error);
		XCTAssertEqual(read.vertexCount, 4u, @"%@", extension);
		XCTAssertEqual(read.faceCount, 4u, @"%@", extension);
	}
	NSURL *other = [directory URLByAppendingPathComponent:@"object.stl"];
	XCTAssertFalse([mesh writeToURL:other error:&error]);
	XCTAssertEqualObjects(error.domain, NSCocoaErrorDomain);
	XCTAssertNil([NFKMesh meshWithContentsOfURL:other error:&error]);
	[NSFileManager.defaultManager removeItemAtURL:directory error:NULL];
}

#pragma mark - Wire and value coding

- (void)testTheInlineFormCarriesThePLYAndTheFileFormWritesIt
{
	NFKMesh *mesh = self.tetrahedron;
	NFKValueCoding *inlineForm = [[NFKValueCoding alloc] init];
	NSError *error = nil;
	NSDictionary *entry = [inlineForm JSONValueForValue:mesh key:NFKOutputMesh error:&error];
	XCTAssertEqualObjects(entry[@"$nfk"], @"mesh", @"%@", error);
	XCTAssertEqualObjects(entry[@"vertexCount"], @4);
	XCTAssertEqualObjects(entry[@"faceCount"], @4);
	XCTAssertEqualObjects(entry[@"colors"], @YES);
	XCTAssertTrue([entry[@"ply"] isKindOfClass:NSString.class]);
	XCTAssertTrue([NSJSONSerialization isValidJSONObject:entry]);
	NFKMesh *decoded = [inlineForm valueFromJSONValue:entry key:NFKOutputMesh error:&error];
	XCTAssertNotNil(decoded, @"%@", error);
	NFKAssertMeshesClose(self, mesh, decoded, 0.5f / 255 + 1e-6f);
	XCTAssertEqualObjects([inlineForm valueOfType:NFKModelValueTypeMesh fromJSONValue:entry error:&error], decoded, @"%@", error);

	NSURL *directory = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	XCTAssertTrue([NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:&error], @"%@", error);
	NFKValueCoding *files = [[NFKValueCoding alloc] initWithDirectoryURL:directory];
	entry = [files JSONValueForValue:mesh key:NFKOutputMesh error:&error];
	XCTAssertEqualObjects(entry[@"$nfk"], @"mesh", @"%@", error);
	XCTAssertNil(entry[@"ply"], @"the file form names the PLY instead of carrying it");
	XCTAssertEqualObjects(entry[@"path"], @"mesh.ply");
	XCTAssertEqualObjects(entry[@"vertexCount"], @4);
	NFKMesh *fromFile = [NFKMesh meshWithContentsOfURL:[directory URLByAppendingPathComponent:entry[@"path"]] error:&error];
	XCTAssertNotNil(fromFile, @"%@", error);
	decoded = [files valueFromJSONValue:entry key:NFKOutputMesh error:&error];
	XCTAssertNotNil(decoded, @"%@", error);
	NFKAssertMeshesClose(self, mesh, decoded, 0.5f / 255 + 1e-6f);

	NSURL *obj = [directory URLByAppendingPathComponent:@"object.obj"];
	XCTAssertTrue([mesh writeToURL:obj error:&error], @"%@", error);
	XCTAssertEqualObjects([files valueOfType:NFKModelValueTypeMesh fromFileURL:obj error:&error], mesh, @"%@", error);
	[NSFileManager.defaultManager removeItemAtURL:directory error:NULL];

	NSDictionary *withoutBytes = @{ @"$nfk": @"mesh", @"vertexCount": @4 };
	XCTAssertNil([inlineForm valueFromJSONValue:withoutBytes key:NFKOutputMesh error:&error], @"an object without bytes is refused");
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
}

@end
