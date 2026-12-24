//
//  NFKMeshSimplifierTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKMesh.h>
#import <InferKit/NFKMeshMaterial.h>
#import <InferKit/NFKMeshSimplifier.h>
#import <InferKit/NFKErrors.h>
#import <simd/simd.h>

#pragma mark - Test meshes

static NSData *NFKFloats(const float *values, NSUInteger count)
{
	return [NSData dataWithBytes:values length:count * sizeof(float)];
}

/*! An icosahedron subdivided levels times, each new vertex projected to the unit sphere. */
static NFKMesh *NFKIcosphere(NSUInteger levels)
{
	double t = (1 + sqrt(5.0)) / 2;
	double corners[12][3] = { { -1, t, 0 }, { 1, t, 0 }, { -1, -t, 0 }, { 1, -t, 0 }, { 0, -1, t }, { 0, 1, t },
							  { 0, -1, -t }, { 0, 1, -t }, { t, 0, -1 }, { t, 0, 1 }, { -t, 0, -1 }, { -t, 0, 1 } };
	uint32_t faces[20][3] = { { 0, 11, 5 }, { 0, 5, 1 }, { 0, 1, 7 }, { 0, 7, 10 }, { 0, 10, 11 }, { 1, 5, 9 }, { 5, 11, 4 },
							  { 11, 10, 2 }, { 10, 7, 6 }, { 7, 1, 8 }, { 3, 9, 4 }, { 3, 4, 2 }, { 3, 2, 6 }, { 3, 6, 8 },
							  { 3, 8, 9 }, { 4, 9, 5 }, { 2, 4, 11 }, { 6, 2, 10 }, { 8, 6, 7 }, { 9, 8, 1 } };
	NSMutableData *positions = [NSMutableData data];
	for (NSUInteger i = 0; i < 12; i++) {
		simd_double3 p = simd_normalize(simd_make_double3(corners[i][0], corners[i][1], corners[i][2]));
		float values[3] = { (float)p.x, (float)p.y, (float)p.z };
		[positions appendBytes:values length:sizeof values];
	}
	NSMutableData *indices = [NSMutableData dataWithBytes:faces length:sizeof faces];
	for (NSUInteger level = 0; level < levels; level++) {
		NSMutableDictionary<NSNumber *, NSNumber *> *midpoints = [NSMutableDictionary dictionary];
		NSMutableData *next = [NSMutableData data];
		const uint32_t *current = indices.bytes;
		NSUInteger count = indices.length / 12;
		uint32_t (^midpoint)(uint32_t, uint32_t) = ^uint32_t(uint32_t a, uint32_t b) {
			NSNumber *key = @(((uint64_t)MIN(a, b) << 32) | MAX(a, b));
			NSNumber *existing = midpoints[key];
			if (existing != nil) {
				return existing.unsignedIntValue;
			}
			const float *p = positions.bytes;
			simd_double3 m = simd_normalize(simd_make_double3((double)p[a * 3] + p[b * 3], (double)p[a * 3 + 1] + p[b * 3 + 1], (double)p[a * 3 + 2] + p[b * 3 + 2]));
			float values[3] = { (float)m.x, (float)m.y, (float)m.z };
			uint32_t index = (uint32_t)(positions.length / 12);
			[positions appendBytes:values length:sizeof values];
			midpoints[key] = @(index);
			return index;
		};
		for (NSUInteger f = 0; f < count; f++) {
			uint32_t a = current[f * 3];
			uint32_t b = current[f * 3 + 1];
			uint32_t c = current[f * 3 + 2];
			uint32_t ab = midpoint(a, b);
			uint32_t bc = midpoint(b, c);
			uint32_t ca = midpoint(c, a);
			uint32_t four[12] = { a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca };
			[next appendBytes:four length:sizeof four];
		}
		indices = next;
	}
	return [NFKMesh meshWithPositions:positions indices:indices error:NULL];
}

/*! The icosphere with a normal, a color, and a texture coordinate per vertex, each a smooth function of the position. */
static NFKMesh *NFKAttributedIcosphere(NSUInteger levels, NFKMeshMaterial *material)
{
	NFKMesh *sphere = NFKIcosphere(levels);
	NSUInteger count = sphere.vertexCount;
	NSMutableData *colors = [NSMutableData dataWithLength:count * 12];
	NSMutableData *textureCoordinates = [NSMutableData dataWithLength:count * 8];
	const float *p = sphere.positions.bytes;
	float *c = colors.mutableBytes;
	float *uv = textureCoordinates.mutableBytes;
	for (NSUInteger i = 0; i < count; i++) {
		for (NSUInteger k = 0; k < 3; k++) {
			c[i * 3 + k] = (p[i * 3 + k] + 1) / 2;
		}
		uv[i * 2] = (p[i * 3] + 1) / 2;
		uv[i * 2 + 1] = (p[i * 3 + 1] + 1) / 2;
	}
	return [[NFKMesh alloc] initWithPositions:sphere.positions normals:sphere.positions colors:colors
						   textureCoordinates:textureCoordinates indices:sphere.indices material:material error:NULL];
}

/*! A height field over [-1, 1]² of side × side vertices: an open sheet with one boundary loop. */
static NFKMesh *NFKHeightField(NSUInteger side, BOOL flat)
{
	NSMutableData *positions = [NSMutableData data];
	for (NSUInteger j = 0; j < side; j++) {
		for (NSUInteger i = 0; i < side; i++) {
			float x = -1 + 2.0f * i / (side - 1);
			float y = -1 + 2.0f * j / (side - 1);
			float z = flat ? 0 : 0.2f * sinf(2 * x) * cosf(3 * y);
			float values[3] = { x, y, z };
			[positions appendBytes:values length:sizeof values];
		}
	}
	NSMutableData *indices = [NSMutableData data];
	for (NSUInteger j = 0; j + 1 < side; j++) {
		for (NSUInteger i = 0; i + 1 < side; i++) {
			uint32_t a = (uint32_t)(j * side + i);
			uint32_t b = a + 1;
			uint32_t c = a + (uint32_t)side;
			uint32_t d = c + 1;
			uint32_t two[6] = { a, b, d, a, d, c };
			[indices appendBytes:two length:sizeof two];
		}
	}
	return [NFKMesh meshWithPositions:positions indices:indices error:NULL];
}

#pragma mark - Measurements

static simd_double3 NFKPoint(NFKMesh *mesh, uint32_t index)
{
	NFKMeshVector p = [mesh positionAtIndex:index];
	return simd_make_double3(p.x, p.y, p.z);
}

/*! The edges of the mesh, each directed edge as a key, with the number of faces each directed edge appears in. */
static NSCountedSet<NSNumber *> *NFKDirectedEdges(NFKMesh *mesh)
{
	NSCountedSet<NSNumber *> *edges = [NSCountedSet set];
	for (NSUInteger f = 0; f < mesh.faceCount; f++) {
		NFKMeshTriangle t = [mesh faceAtIndex:f];
		uint32_t corners[3] = { t.a, t.b, t.c };
		for (NSUInteger k = 0; k < 3; k++) {
			[edges addObject:@(((uint64_t)corners[k] << 32) | corners[(k + 1) % 3])];
		}
	}
	return edges;
}

/*! YES when every directed edge appears once and its reverse once: a closed, consistently oriented, manifold surface. */
static BOOL NFKIsWatertight(NFKMesh *mesh)
{
	NSCountedSet<NSNumber *> *edges = NFKDirectedEdges(mesh);
	for (NSNumber *edge in edges) {
		uint64_t key = edge.unsignedLongLongValue;
		uint64_t reverse = ((key & 0xffffffffu) << 32) | (key >> 32);
		if ([edges countForObject:edge] != 1 || [edges countForObject:@(reverse)] != 1) {
			return NO;
		}
	}
	return YES;
}

/*! The largest distance between the unit sphere and the mesh, measured both ways (see the method's notes). */
static double NFKSphereHausdorff(NFKMesh *mesh)
{
	double worst = 0;
	for (NSUInteger f = 0; f < mesh.faceCount; f++) {
		NFKMeshTriangle t = [mesh faceAtIndex:f];
		simd_double3 a = NFKPoint(mesh, t.a);
		simd_double3 b = NFKPoint(mesh, t.b);
		simd_double3 c = NFKPoint(mesh, t.c);
		for (NSUInteger i = 0; i <= 8; i++) {
			for (NSUInteger j = 0; i + j <= 8; j++) {
				simd_double3 p = a + (b - a) * (i / 8.0) + (c - a) * (j / 8.0);
				worst = fmax(worst, fabs(simd_length(p) - 1));
			}
		}
	}
	// The sphere to the mesh: a ray from the center along each of 4000 Fibonacci directions meets the
	// star-shaped mesh at distance t, and |1 - t| bounds the sphere point's distance to the mesh.
	NSUInteger directions = 4000;
	for (NSUInteger k = 0; k < directions; k++) {
		double z = 1 - (2 * k + 1.0) / directions;
		double r = sqrt(1 - z * z);
		double phi = k * M_PI * (3 - sqrt(5.0));
		simd_double3 d = simd_make_double3(r * cos(phi), r * sin(phi), z);
		double hit = INFINITY;
		for (NSUInteger f = 0; f < mesh.faceCount; f++) {
			NFKMeshTriangle t = [mesh faceAtIndex:f];
			simd_double3 a = NFKPoint(mesh, t.a);
			simd_double3 e1 = NFKPoint(mesh, t.b) - a;
			simd_double3 e2 = NFKPoint(mesh, t.c) - a;
			simd_double3 h = simd_cross(d, e2);
			double det = simd_dot(e1, h);
			if (fabs(det) < 1e-14) {
				continue;
			}
			simd_double3 s = -a;
			double u = simd_dot(s, h) / det;
			simd_double3 q = simd_cross(s, e1);
			double v = simd_dot(d, q) / det;
			double distance = simd_dot(e2, q) / det;
			if (u >= -1e-9 && v >= -1e-9 && u + v <= 1 + 1e-9 && distance > 0) {
				hit = fmin(hit, distance);
			}
		}
		worst = fmax(worst, fabs(1 - hit));
	}
	return worst;
}

#pragma mark - Point-to-surface distances

/*! The point of triangle (a, b, c) closest to p, by the triangle's Voronoi regions. */
static simd_double3 NFKClosestOnTriangle(simd_double3 p, simd_double3 a, simd_double3 b, simd_double3 c)
{
	simd_double3 ab = b - a;
	simd_double3 ac = c - a;
	simd_double3 ap = p - a;
	double d1 = simd_dot(ab, ap);
	double d2 = simd_dot(ac, ap);
	if (d1 <= 0 && d2 <= 0) {
		return a;
	}
	simd_double3 bp = p - b;
	double d3 = simd_dot(ab, bp);
	double d4 = simd_dot(ac, bp);
	if (d3 >= 0 && d4 <= d3) {
		return b;
	}
	double vc = d1 * d4 - d3 * d2;
	if (vc <= 0 && d1 >= 0 && d3 <= 0) {
		return a + ab * (d1 / (d1 - d3));
	}
	simd_double3 cp = p - c;
	double d5 = simd_dot(ab, cp);
	double d6 = simd_dot(ac, cp);
	if (d6 >= 0 && d5 <= d6) {
		return c;
	}
	double vb = d5 * d2 - d1 * d6;
	if (vb <= 0 && d2 >= 0 && d6 <= 0) {
		return a + ac * (d2 / (d2 - d6));
	}
	double va = d3 * d6 - d5 * d4;
	if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
		return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	}
	double denominator = 1 / (va + vb + vc);
	return a + ab * (vb * denominator) + ac * (vc * denominator);
}

static simd_double3 NFKRawPoint(const float *positions, uint32_t index)
{
	const float *p = positions + (NSUInteger)index * 3;
	return simd_make_double3(p[0], p[1], p[2]);
}

/*! A uniform grid over a mesh's triangles that answers points' distances to the surface. */
@interface NFKSurfaceGrid : NSObject
- (instancetype)initWithMesh:(NFKMesh *)mesh;
/*! The distance of each point (packed simd_double3) to the surface, as doubles in the points' order. */
- (NSData *)distancesToPoints:(NSData *)points;
@end

@implementation NFKSurfaceGrid {
	NFKMesh *_mesh;
	simd_double3 _minimum;
	double _cell;
	int _dimensions[3];
	NSMutableData *_starts;
	NSMutableData *_triangles;
}

- (instancetype)initWithMesh:(NFKMesh *)mesh
{
	self = [super init];
	_mesh = mesh;
	NFKMeshVector lowest = mesh.boundingBoxMinimum;
	NFKMeshVector highest = mesh.boundingBoxMaximum;
	simd_double3 minimum = simd_make_double3(lowest.x, lowest.y, lowest.z);
	simd_double3 maximum = simd_make_double3(highest.x, highest.y, highest.z);
	simd_double3 extent = maximum - minimum;
	double largest = fmax(extent.x, fmax(extent.y, extent.z));
	double cells = fmin(160, fmax(8, ceil(cbrt((double)mesh.faceCount) * 2)));
	_cell = fmax(largest / cells, 1e-12);
	_minimum = minimum - _cell * 0.5;
	for (int k = 0; k < 3; k++) {
		_dimensions[k] = (int)ceil(extent[k] / _cell) + 2;
	}
	NSUInteger cellCount = (NSUInteger)_dimensions[0] * _dimensions[1] * _dimensions[2];
	NSMutableData *counts = [NSMutableData dataWithLength:(cellCount + 1) * sizeof(uint32_t)];
	uint32_t *count = counts.mutableBytes;
	for (int pass = 0; pass < 2; pass++) {
		uint32_t *slots = pass == 1 ? (uint32_t *)_triangles.mutableBytes : NULL;
		uint32_t *cursor = pass == 1 ? (uint32_t *)_starts.mutableBytes : NULL;
		NSMutableData *cursors = pass == 1 ? [NSMutableData dataWithBytes:cursor length:(cellCount + 1) * sizeof(uint32_t)] : nil;
		uint32_t *fill = cursors.mutableBytes;
		for (NSUInteger f = 0; f < mesh.faceCount; f++) {
			NFKMeshTriangle t = [mesh faceAtIndex:f];
			simd_double3 a = NFKPoint(mesh, t.a);
			simd_double3 b = NFKPoint(mesh, t.b);
			simd_double3 c = NFKPoint(mesh, t.c);
			int low[3];
			int high[3];
			[self cellOf:simd_min(a, simd_min(b, c)) into:low];
			[self cellOf:simd_max(a, simd_max(b, c)) into:high];
			for (int x = low[0]; x <= high[0]; x++) {
				for (int y = low[1]; y <= high[1]; y++) {
					for (int z = low[2]; z <= high[2]; z++) {
						NSUInteger index = [self indexOfX:x y:y z:z];
						if (pass == 0) {
							count[index + 1]++;
						} else {
							slots[fill[index]++] = (uint32_t)f;
						}
					}
				}
			}
		}
		if (pass == 0) {
			for (NSUInteger i = 0; i < cellCount; i++) {
				count[i + 1] += count[i];
			}
			_starts = counts;
			_triangles = [NSMutableData dataWithLength:MAX(count[cellCount], 1) * sizeof(uint32_t)];
		}
	}
	return self;
}

- (void)cellOf:(simd_double3)point into:(int *)cell
{
	for (int k = 0; k < 3; k++) {
		int value = (int)floor((point[k] - _minimum[k]) / _cell);
		cell[k] = MAX(0, MIN(_dimensions[k] - 1, value));
	}
}

- (NSUInteger)indexOfX:(int)x y:(int)y z:(int)z
{
	return ((NSUInteger)z * _dimensions[1] + y) * _dimensions[0] + x;
}

- (NSData *)distancesToPoints:(NSData *)points
{
	NSUInteger count = points.length / sizeof(simd_double3);
	NSMutableData *distances = [NSMutableData dataWithLength:count * sizeof(double)];
	const simd_double3 *point = points.bytes;
	double *slots = distances.mutableBytes;
	NSUInteger ranges = MAX(1, MIN(count, NSProcessInfo.processInfo.activeProcessorCount * 4));
	dispatch_apply(ranges, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t range) {
		@autoreleasepool {
			NSMutableData *stamps = [NSMutableData dataWithLength:MAX(self->_mesh.faceCount, 1) * sizeof(uint32_t)];
			uint32_t stamp = 0;
			for (NSUInteger i = count * range / ranges; i < count * (range + 1) / ranges; i++) {
				stamp++;
				slots[i] = [self distanceToPoint:point[i] stamps:stamps.mutableBytes stamp:stamp];
			}
		}
	});
	return distances;
}

/*! The distance to one point. Each triangle visited takes the stamp, a value stamps does not yet hold. */
- (double)distanceToPoint:(simd_double3)point stamps:(uint32_t *)stamps stamp:(uint32_t)stamp
{
	int center[3];
	[self cellOf:point into:center];
	const uint32_t *starts = _starts.bytes;
	const uint32_t *triangles = _triangles.bytes;
	const float *positions = _mesh.positions.bytes;
	const uint32_t *faces = _mesh.indices.bytes;
	double best = INFINITY;
	int largest = MAX(_dimensions[0], MAX(_dimensions[1], _dimensions[2]));
	for (int shell = 0; shell <= largest; shell++) {
		// Every cell of this shell lies at least shell - 1 cell widths from the point.
		if (best <= (shell - 1) * _cell) {
			break;
		}
		for (int x = center[0] - shell; x <= center[0] + shell; x++) {
			for (int y = center[1] - shell; y <= center[1] + shell; y++) {
				for (int z = center[2] - shell; z <= center[2] + shell; z++) {
					if (MAX(abs(x - center[0]), MAX(abs(y - center[1]), abs(z - center[2]))) != shell) {
						continue;
					}
					if (x < 0 || y < 0 || z < 0 || x >= _dimensions[0] || y >= _dimensions[1] || z >= _dimensions[2]) {
						continue;
					}
					NSUInteger index = [self indexOfX:x y:y z:z];
					for (uint32_t s = starts[index]; s < starts[index + 1]; s++) {
						uint32_t f = triangles[s];
						if (stamps[f] == stamp) {
							continue;
						}
						stamps[f] = stamp;
						const uint32_t *t = faces + (NSUInteger)f * 3;
						simd_double3 closest = NFKClosestOnTriangle(point, NFKRawPoint(positions, t[0]), NFKRawPoint(positions, t[1]), NFKRawPoint(positions, t[2]));
						best = fmin(best, simd_distance(point, closest));
					}
				}
			}
		}
	}
	return best;
}

@end

/*! The mesh's referenced vertices and count points spread over its surface by area: a stratified, low-discrepancy sample. */
static NSData *NFKSurfaceSamples(NFKMesh *mesh, NSUInteger count)
{
	NSUInteger faces = mesh.faceCount;
	NSMutableData *cumulative = [NSMutableData dataWithLength:MAX(faces, 1) * sizeof(double)];
	double *area = cumulative.mutableBytes;
	double total = 0;
	for (NSUInteger f = 0; f < faces; f++) {
		NFKMeshTriangle t = [mesh faceAtIndex:f];
		simd_double3 a = NFKPoint(mesh, t.a);
		total += simd_length(simd_cross(NFKPoint(mesh, t.b) - a, NFKPoint(mesh, t.c) - a)) / 2;
		area[f] = total;
	}
	NSMutableData *samples = [NSMutableData data];
	NSMutableData *seen = [NSMutableData dataWithLength:MAX(mesh.vertexCount, 1)];
	uint8_t *referenced = seen.mutableBytes;
	for (NSUInteger f = 0; f < faces; f++) {
		NFKMeshTriangle t = [mesh faceAtIndex:f];
		uint32_t corners[3] = { t.a, t.b, t.c };
		for (NSUInteger k = 0; k < 3; k++) {
			if (referenced[corners[k]] == 0) {
				referenced[corners[k]] = 1;
				simd_double3 p = NFKPoint(mesh, corners[k]);
				[samples appendBytes:&p length:sizeof p];
			}
		}
	}
	double g = 1.32471795724474602596;
	for (NSUInteger k = 0; k < count && faces > 0 && total > 0; k++) {
		double target = (k + 0.5) / count * total;
		NSUInteger low = 0;
		NSUInteger high = faces - 1;
		while (low < high) {
			NSUInteger middle = (low + high) / 2;
			if (area[middle] < target) {
				low = middle + 1;
			} else {
				high = middle;
			}
		}
		double u = fmod(0.5 + k / g, 1);
		double v = fmod(0.5 + k / (g * g), 1);
		if (u + v > 1) {
			u = 1 - u;
			v = 1 - v;
		}
		NFKMeshTriangle t = [mesh faceAtIndex:low];
		simd_double3 a = NFKPoint(mesh, t.a);
		simd_double3 p = a + (NFKPoint(mesh, t.b) - a) * u + (NFKPoint(mesh, t.c) - a) * v;
		[samples appendBytes:&p length:sizeof p];
	}
	return samples;
}

/*! A mesh's distance grid and its samples (its vertices and count points), shared by every measurement of the mesh. */
@interface NFKMeasuredSurface : NSObject
@property (nonatomic, readonly) NFKSurfaceGrid *grid;
@property (nonatomic, readonly) NSData *samples;
- (instancetype)initWithMesh:(NFKMesh *)mesh sampleCount:(NSUInteger)count;
@end

@implementation NFKMeasuredSurface

- (instancetype)initWithMesh:(NFKMesh *)mesh sampleCount:(NSUInteger)count
{
	self = [super init];
	_grid = [[NFKSurfaceGrid alloc] initWithMesh:mesh];
	_samples = NFKSurfaceSamples(mesh, count);
	return self;
}

@end

typedef struct {
	double hausdorff;
	double chamfer;
} NFKSurfaceDistances;

/*!
	The symmetric Hausdorff distance (the larger of the two one-sided maxima) and the Chamfer distance (the
	sum of the two one-sided means) between two surfaces, each side measured at its samples.
	@discussion The distances reduce in the samples' order, so the figures do not depend on the threads.
*/
static NFKSurfaceDistances NFKMeasureSurfaces(NFKMeasuredSurface *first, NFKMeasuredSurface *second)
{
	NFKSurfaceDistances distances = { 0, 0 };
	NFKMeasuredSurface *pair[2] = { first, second };
	for (NSUInteger side = 0; side < 2; side++) {
		NSData *measured = [pair[1 - side].grid distancesToPoints:pair[side].samples];
		const double *values = measured.bytes;
		NSUInteger n = measured.length / sizeof(double);
		double sum = 0;
		for (NSUInteger i = 0; i < n; i++) {
			double d = values[i];
			sum += d;
			distances.hausdorff = fmax(distances.hausdorff, d);
		}
		distances.chamfer += n > 0 ? sum / n : 0;
	}
	return distances;
}

#pragma mark - Parity record

/*! The validation keys: the process environment overlaid with ~/.inferkit-validation.json, whose entries win. */
static NSDictionary<NSString *, NSString *> *NFKValidationEnvironment(void)
{
	NSMutableDictionary<NSString *, NSString *> *merged = [[NSProcessInfo processInfo].environment mutableCopy];
	NSURL *url = [[NSFileManager defaultManager].homeDirectoryForCurrentUser URLByAppendingPathComponent:@".inferkit-validation.json"];
	NSData *data = [NSData dataWithContentsOfURL:url];
	id json = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
	if ([json isKindOfClass:[NSDictionary class]]) {
		[(NSDictionary *)json enumerateKeysAndObjectsUsingBlock:^(id key, id value, BOOL *stop) {
			if ([key isKindOfClass:[NSString class]] && [value isKindOfClass:[NSString class]]) {
				merged[key] = value;
			}
		}];
	}
	return merged;
}

/*! A safetensors file whose tensors read as doubles in row-major order. */
@interface NFKSafetensorsRecord : NSObject
- (nullable instancetype)initWithURL:(NSURL *)url error:(NSError **)error;
- (nullable NSData *)doublesOf:(NSString *)name;
- (nullable NFKMesh *)meshAt:(NSString *)prefix;
- (nullable NSString *)metadataValue:(NSString *)key;
@end

@implementation NFKSafetensorsRecord {
	NSData *_data;
	NSDictionary<NSString *, NSDictionary *> *_header;
	NSUInteger _base;
}

- (nullable instancetype)initWithURL:(NSURL *)url error:(NSError **)error
{
	self = [super init];
	_data = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:error];
	if (_data == nil || _data.length < 8) {
		return nil;
	}
	uint64_t length;
	memcpy(&length, _data.bytes, 8);
	length = CFSwapInt64LittleToHost(length);
	if (8 + length > _data.length) {
		return nil;
	}
	_header = [NSJSONSerialization JSONObjectWithData:[_data subdataWithRange:NSMakeRange(8, (NSUInteger)length)] options:0 error:error];
	_base = 8 + (NSUInteger)length;
	return [_header isKindOfClass:[NSDictionary class]] ? self : nil;
}

/*! A string of the header's __metadata__ table, where safetensors keeps its free-form entries. */
- (nullable NSString *)metadataValue:(NSString *)key
{
	id metadata = _header[@"__metadata__"];
	id value = [metadata isKindOfClass:[NSDictionary class]] ? metadata[key] : nil;
	return [value isKindOfClass:[NSString class]] ? value : nil;
}

- (nullable NSData *)doublesOf:(NSString *)name
{
	NSDictionary *entry = _header[name];
	if (entry == nil) {
		return nil;
	}
	NSString *type = entry[@"dtype"];
	NSArray<NSNumber *> *offsets = entry[@"data_offsets"];
	NSUInteger start = _base + offsets[0].unsignedIntegerValue;
	NSUInteger end = _base + offsets[1].unsignedIntegerValue;
	const uint8_t *bytes = (const uint8_t *)_data.bytes + start;
	NSDictionary<NSString *, NSNumber *> *sizes = @{ @"F32": @4, @"F64": @8, @"I32": @4, @"I64": @8, @"U32": @4 };
	NSUInteger size = sizes[type].unsignedIntegerValue;
	if (size == 0 || end > _data.length || (end - start) % size != 0) {
		return nil;
	}
	NSUInteger count = (end - start) / size;
	NSMutableData *values = [NSMutableData dataWithLength:count * sizeof(double)];
	double *out = values.mutableBytes;
	for (NSUInteger i = 0; i < count; i++) {
		const uint8_t *element = bytes + i * size;
		if ([type isEqualToString:@"F32"]) {
			float v;
			memcpy(&v, element, 4);
			out[i] = v;
		} else if ([type isEqualToString:@"F64"]) {
			memcpy(&out[i], element, 8);
		} else if ([type isEqualToString:@"I32"]) {
			int32_t v;
			memcpy(&v, element, 4);
			out[i] = v;
		} else if ([type isEqualToString:@"U32"]) {
			uint32_t v;
			memcpy(&v, element, 4);
			out[i] = v;
		} else {
			int64_t v;
			memcpy(&v, element, 8);
			out[i] = (double)v;
		}
	}
	return values;
}

/*! The mesh of prefix.vertices ([V, 3]) and prefix.faces ([F, 3]). */
- (nullable NFKMesh *)meshAt:(NSString *)prefix
{
	NSData *vertices = [self doublesOf:[prefix stringByAppendingString:@".vertices"]];
	NSData *faces = [self doublesOf:[prefix stringByAppendingString:@".faces"]];
	if (vertices == nil || faces == nil) {
		return nil;
	}
	NSUInteger vertexValues = vertices.length / sizeof(double);
	NSUInteger faceValues = faces.length / sizeof(double);
	NSMutableData *positions = [NSMutableData dataWithLength:vertexValues * sizeof(float)];
	NSMutableData *indices = [NSMutableData dataWithLength:faceValues * sizeof(uint32_t)];
	const double *v = vertices.bytes;
	const double *f = faces.bytes;
	float *p = positions.mutableBytes;
	uint32_t *i = indices.mutableBytes;
	for (NSUInteger k = 0; k < vertexValues; k++) {
		p[k] = (float)v[k];
	}
	for (NSUInteger k = 0; k < faceValues; k++) {
		i[k] = (uint32_t)f[k];
	}
	return [NFKMesh meshWithPositions:positions indices:indices error:NULL];
}

@end

// PLACEHOLDER ratios: the first recorded run against the reference decimator measures them. Until
// then they hold our distances to the input within 1.5× of the reference decimator's.
static const double NFKDecimationHausdorffRatioPlaceholder = 1.5;
static const double NFKDecimationChamferRatioPlaceholder = 1.5;

#pragma mark - Tests

@interface NFKMeshSimplifierTests : XCTestCase
@end

@implementation NFKMeshSimplifierTests

- (NFKMeshSimplifierOptions *)orientedOptions
{
	NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
	options.preservesNormalOrientation = YES;
	return options;
}

- (void)testTheOptionsHoldTheDocumentedDefaults
{
	NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
	XCTAssertEqual(options.mergeDistanceFraction, 0.0001f);
	XCTAssertFalse(options.preservesBoundary);
	XCTAssertEqual(options.boundaryWeight, 1.0f);
	XCTAssertFalse(options.preservesNormalOrientation);
	XCTAssertTrue(options.usesOptimalPlacement);
	XCTAssertEqual(options.qualityThreshold, 0.3f);
	XCTAssertFalse(options.simplifiesPlanarRegions);
	XCTAssertEqual(options.planarWeight, 0.001f);
	options.preservesBoundary = YES;
	NFKMeshSimplifierOptions *copy = [options copy];
	XCTAssertTrue(copy.preservesBoundary);
}

- (void)testASimplifiedIcosphereHasTheTargetCountAndStaysOnTheSphere
{
	NFKMesh *fine = NFKIcosphere(5);
	NFKMesh *uniform = NFKIcosphere(3);
	NSError *error = nil;
	NFKMesh *simplified = [fine meshBySimplifyingToFaceCount:uniform.faceCount error:&error];
	XCTAssertNotNil(simplified, @"%@", error);
	XCTAssertEqual(simplified.faceCount, uniform.faceCount);
	double ours = NFKSphereHausdorff(simplified);
	double reference = NFKSphereHausdorff(uniform);
	NSLog(@"icosphere 20480 → 1280 faces: Hausdorff to the sphere %.6f; the uniform 1280-face icosphere's %.6f", ours, reference);
	XCTAssertLessThanOrEqual(ours, 1.5 * reference);
}

- (void)testAClosedMeshStaysWatertightWithoutFlippedFaces
{
	NFKMesh *sphere = NFKIcosphere(4);
	for (NSNumber *target in @[ @2000, @500, @100 ]) {
		NSError *error = nil;
		NFKMesh *simplified = [sphere meshBySimplifyingToFaceCount:target.unsignedIntegerValue options:[self orientedOptions] error:&error];
		XCTAssertNotNil(simplified, @"%@", error);
		XCTAssertEqual(simplified.faceCount, target.unsignedIntegerValue);
		XCTAssertTrue(NFKIsWatertight(simplified), @"target %@", target);
		XCTAssertEqual((NSInteger)simplified.vertexCount - (NSInteger)(simplified.faceCount * 3 / 2) + (NSInteger)simplified.faceCount, 2,
					   @"target %@: Euler characteristic", target);
		for (NSUInteger f = 0; f < simplified.faceCount; f++) {
			NFKMeshTriangle t = [simplified faceAtIndex:f];
			simd_double3 a = NFKPoint(simplified, t.a);
			simd_double3 b = NFKPoint(simplified, t.b);
			simd_double3 c = NFKPoint(simplified, t.c);
			simd_double3 normal = simd_cross(b - a, c - a);
			XCTAssertGreaterThan(simd_dot(normal, (a + b + c) / 3), 0, @"target %@: face %lu faces inward", target, (unsigned long)f);
		}
	}
}

- (void)testAClosedMeshReachesAnOddTargetOneBelowIt
{
	NFKMesh *simplified = [NFKIcosphere(3) meshBySimplifyingToFaceCount:301 error:NULL];
	XCTAssertEqual(simplified.faceCount, 300u);
}

- (void)testTheBoundaryStaysWhenAsked
{
	NFKMesh *sheet = NFKHeightField(30, NO);
	NSMutableSet<NSValue *> *boundary = [NSMutableSet set];
	for (NSUInteger i = 0; i < sheet.vertexCount; i++) {
		NFKMeshVector p = [sheet positionAtIndex:i];
		if (fabsf(p.x) == 1 || fabsf(p.y) == 1) {
			[boundary addObject:[NSValue valueWithBytes:&p objCType:@encode(NFKMeshVector)]];
		}
	}
	NFKMeshSimplifierOptions *options = [self orientedOptions];
	options.preservesBoundary = YES;
	NSError *error = nil;
	NFKMesh *kept = [sheet meshBySimplifyingToFaceCount:400 options:options error:&error];
	XCTAssertNotNil(kept, @"%@", error);
	XCTAssertEqual(kept.faceCount, 400u);
	NSMutableSet<NSValue *> *remaining = [NSMutableSet set];
	for (NSUInteger i = 0; i < kept.vertexCount; i++) {
		NFKMeshVector p = [kept positionAtIndex:i];
		[remaining addObject:[NSValue valueWithBytes:&p objCType:@encode(NFKMeshVector)]];
	}
	XCTAssertTrue([boundary isSubsetOfSet:remaining], @"%lu boundary vertices, %lu kept", (unsigned long)boundary.count,
				  (unsigned long)[boundary objectsPassingTest:^BOOL(NSValue *value, BOOL *stop) { return [remaining containsObject:value]; }].count);
	NSCountedSet<NSNumber *> *edges = NFKDirectedEdges(kept);
	NSUInteger boundaryEdges = 0;
	for (NSNumber *edge in edges) {
		uint64_t key = edge.unsignedLongLongValue;
		if ([edges countForObject:@(((key & 0xffffffffu) << 32) | (key >> 32))] == 0) {
			boundaryEdges++;
		}
	}
	XCTAssertEqual(boundaryEdges, boundary.count);

	NFKMesh *unconstrained = [sheet meshBySimplifyingToFaceCount:400 options:[self orientedOptions] error:&error];
	XCTAssertEqual(unconstrained.faceCount, 400u);
}

- (void)testAttributesInterpolateAndTheMaterialCarries
{
	NFKMeshMaterial *material = [[NFKMeshMaterial alloc] initWithBaseColorTexture:nil normalTexture:nil metallicRoughnessTexture:nil
																 baseColorFactor:(@[ @0.5, @0.25, @1, @1 ]) metallicFactor:0.2f roughnessFactor:0.7f error:NULL];
	NFKMesh *sphere = NFKAttributedIcosphere(4, material);
	NSError *error = nil;
	NFKMesh *simplified = [sphere meshBySimplifyingToFaceCount:600 error:&error];
	XCTAssertNotNil(simplified, @"%@", error);
	XCTAssertNotNil(simplified.normals);
	XCTAssertNotNil(simplified.colors);
	XCTAssertNotNil(simplified.textureCoordinates);
	XCTAssertEqualObjects(simplified.material, material);
	for (NSUInteger i = 0; i < simplified.vertexCount; i++) {
		NFKMeshVector p = [simplified positionAtIndex:i];
		NFKMeshVector n = [simplified normalAtIndex:i];
		NFKMeshVector c = [simplified colorAtIndex:i];
		NFKMeshTextureCoordinate uv = [simplified textureCoordinateAtIndex:i];
		simd_double3 direction = simd_normalize(simd_make_double3(p.x, p.y, p.z));
		XCTAssertEqualWithAccuracy(sqrt((double)n.x * n.x + (double)n.y * n.y + (double)n.z * n.z), 1, 1e-5);
		XCTAssertGreaterThan(simd_dot(direction, simd_make_double3(n.x, n.y, n.z)), 0.99, @"vertex %lu normal", (unsigned long)i);
		XCTAssertEqualWithAccuracy(c.x, (p.x + 1) / 2, 0.03, @"vertex %lu red", (unsigned long)i);
		XCTAssertEqualWithAccuracy(c.z, (p.z + 1) / 2, 0.03, @"vertex %lu blue", (unsigned long)i);
		XCTAssertEqualWithAccuracy(uv.u, (p.x + 1) / 2, 0.03, @"vertex %lu u", (unsigned long)i);
		XCTAssertEqualWithAccuracy(uv.v, (p.y + 1) / 2, 0.03, @"vertex %lu v", (unsigned long)i);
	}
}

- (void)testSimplificationIsDeterministic
{
	NFKMesh *sheet = NFKHeightField(40, NO);
	NFKMesh *first = [sheet meshBySimplifyingToFaceCount:700 error:NULL];
	NFKMesh *second = [sheet meshBySimplifyingToFaceCount:700 error:NULL];
	XCTAssertEqualObjects(first.positions, second.positions);
	XCTAssertEqualObjects(first.indices, second.indices);
}

- (void)testWithoutOptimalPlacementThePositionsAreTheInputs
{
	NFKMesh *sheet = NFKHeightField(20, NO);
	NSMutableSet<NSValue *> *inputs = [NSMutableSet set];
	for (NSUInteger i = 0; i < sheet.vertexCount; i++) {
		NFKMeshVector p = [sheet positionAtIndex:i];
		[inputs addObject:[NSValue valueWithBytes:&p objCType:@encode(NFKMeshVector)]];
	}
	NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
	options.usesOptimalPlacement = NO;
	NFKMesh *simplified = [sheet meshBySimplifyingToFaceCount:200 options:options error:NULL];
	XCTAssertEqual(simplified.faceCount, 200u);
	for (NSUInteger i = 0; i < simplified.vertexCount; i++) {
		NFKMeshVector p = [simplified positionAtIndex:i];
		XCTAssertTrue([inputs containsObject:[NSValue valueWithBytes:&p objCType:@encode(NFKMeshVector)]], @"vertex %lu", (unsigned long)i);
	}
}

- (void)testPlanarSimplificationKeepsAFlatSheetFlat
{
	NFKMeshSimplifierOptions *options = [self orientedOptions];
	options.simplifiesPlanarRegions = YES;
	NFKMesh *simplified = [NFKHeightField(25, YES) meshBySimplifyingToFaceCount:300 options:options error:NULL];
	XCTAssertEqual(simplified.faceCount, 300u);
	for (NSUInteger i = 0; i < simplified.vertexCount; i++) {
		XCTAssertEqualWithAccuracy([simplified positionAtIndex:i].z, 0, 1e-6);
	}
}

- (void)testWeldingJoinsCloseVerticesAndDropsCollapsedFaces
{
	float positions[18] = { 0, 0, 0,  1, 0, 0,  0, 1, 0,  1, 0, 1e-6f,  0, 1, 1e-6f,  1, 1, 0 };
	uint32_t indices[9] = { 0, 1, 2,  3, 5, 4,  0, 1, 3 };
	NFKMesh *mesh = [NFKMesh meshWithPositions:NFKFloats(positions, 18) indices:[NSData dataWithBytes:indices length:sizeof indices] error:NULL];
	NFKMesh *welded = [mesh meshByMergingVerticesWithinDistance:1e-4f];
	XCTAssertEqual(welded.vertexCount, 4u);
	XCTAssertEqual(welded.faceCount, 2u);
	NFKMeshTriangle second = [welded faceAtIndex:1];
	XCTAssertEqual(second.a, 1u);
	XCTAssertEqual(second.c, 2u);
	XCTAssertEqualObjects([mesh meshByMergingVerticesWithinDistance:0], mesh);
}

- (void)testATargetAtOrAboveTheCountReturnsTheMeshAndBadArgumentsFail
{
	NFKMesh *sphere = NFKIcosphere(2);
	XCTAssertEqualObjects([sphere meshBySimplifyingToFaceCount:sphere.faceCount error:NULL], sphere);
	XCTAssertEqualObjects([sphere meshBySimplifyingToFaceCount:10000 error:NULL], sphere);
	NFKMesh *empty = [NFKMesh meshWithPositions:[NSData data] indices:[NSData data] error:NULL];
	NFKMesh *stillEmpty = [empty meshBySimplifyingToFaceCount:0 error:NULL];
	XCTAssertNotNil(stillEmpty);
	XCTAssertEqual(stillEmpty.faceCount, 0u);

	NSError *error = nil;
	XCTAssertNil([sphere meshBySimplifyingToFaceCount:0 error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);
	NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
	options.qualityThreshold = 2;
	error = nil;
	XCTAssertNil([sphere meshBySimplifyingToFaceCount:40 options:options error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);
	options.qualityThreshold = 0.3f;
	options.boundaryWeight = 0;
	XCTAssertNil([sphere meshBySimplifyingToFaceCount:40 options:options error:NULL]);
}

- (void)testSimplificationMatchesTheReferenceDecimatorOnRecordedMeshes
{
	NSString *path = NFKValidationEnvironment()[@"IK_PARITY_TRIPOSG_DECIMATE"];
	if (path == nil) {
		XCTSkip(@"set IK_PARITY_TRIPOSG_DECIMATE in ~/.inferkit-validation.json to the triposg_decimate oracle record");
	}
	NSError *error = nil;
	NFKSafetensorsRecord *record = [[NFKSafetensorsRecord alloc] initWithURL:[NSURL fileURLWithPath:path] error:&error];
	XCTAssertNotNil(record, @"%@", error);
	for (NSUInteger c = 0;; c++) {
		NSString *prefix = [NSString stringWithFormat:@"case%lu", (unsigned long)c];
		NFKMesh *input = [record meshAt:[prefix stringByAppendingString:@".input"]];
		if (input == nil) {
			XCTAssertGreaterThan(c, 0u, @"the record holds no case0.input");
			break;
		}
		NSData *weldCounts = [record doublesOf:[prefix stringByAppendingString:@".welded.counts"]];
		NSString *recordedFraction = [record metadataValue:[prefix stringByAppendingString:@".welded.threshold_over_diagonal"]];
		XCTAssertNotNil(weldCounts, @"%@ has no welded.counts", prefix);
		XCTAssertNotNil(recordedFraction, @"%@ has no welded.threshold_over_diagonal", prefix);
		if (weldCounts != nil && recordedFraction != nil) {
			const double *counts = weldCounts.bytes;
			double fraction = recordedFraction.doubleValue;
			float ourFraction = [[NFKMeshSimplifierOptions alloc] init].mergeDistanceFraction;
			XCTAssertEqualWithAccuracy(ourFraction, fraction, 1e-3 * fraction, @"%@: the default weld fraction against the reference's resolved one", prefix);
			double diagonal = simd_distance(
				simd_make_double3(input.boundingBoxMinimum.x, input.boundingBoxMinimum.y, input.boundingBoxMinimum.z),
				simd_make_double3(input.boundingBoxMaximum.x, input.boundingBoxMaximum.y, input.boundingBoxMaximum.z));
			NFKMesh *welded = [input meshByMergingVerticesWithinDistance:(float)(fraction * diagonal)];
			NSLog(@"%@ weld at %.9g of the diagonal: ours %lu vertices %lu faces; reference %.0f vertices %.0f faces", prefix, fraction,
				  (unsigned long)welded.vertexCount, (unsigned long)welded.faceCount, counts[0], counts[1]);
			XCTAssertEqualWithAccuracy((double)welded.vertexCount, counts[0], 0.01 * counts[0], @"%@ welded vertex count", prefix);
			XCTAssertEqualWithAccuracy((double)welded.faceCount, counts[1], 0.01 * counts[1], @"%@ welded face count", prefix);
		}
		NSData *targets = [record doublesOf:[prefix stringByAppendingString:@".targets"]];
		XCTAssertNotNil(targets, @"%@ has no targets", prefix);
		const double *target = targets.bytes;
		NFKMeasuredSurface *inputSurface = [[NFKMeasuredSurface alloc] initWithMesh:input sampleCount:200000];
		for (NSUInteger j = 0; j < targets.length / sizeof(double); j++) {
			NSUInteger faces = (NSUInteger)target[j];
			NFKMesh *theirs = [record meshAt:[NSString stringWithFormat:@"%@.target%lu", prefix, (unsigned long)j]];
			NFKMesh *ours = [input meshBySimplifyingToFaceCount:faces error:&error];
			XCTAssertNotNil(theirs, @"%@ target %lu", prefix, (unsigned long)j);
			XCTAssertNotNil(ours, @"%@", error);
			XCTAssertLessThanOrEqual(ours.faceCount, faces);
			XCTAssertGreaterThanOrEqual(ours.faceCount + 1, faces);
			NFKSurfaceDistances ourDistances = NFKMeasureSurfaces([[NFKMeasuredSurface alloc] initWithMesh:ours sampleCount:200000], inputSurface);
			NFKSurfaceDistances theirDistances = NFKMeasureSurfaces([[NFKMeasuredSurface alloc] initWithMesh:theirs sampleCount:200000], inputSurface);
			NSLog(@"%@ → %lu faces: ours %lu faces, Hausdorff %.6g, Chamfer %.6g; reference %lu faces, Hausdorff %.6g, Chamfer %.6g; ratios %.4f, %.4f",
				  prefix, (unsigned long)faces, (unsigned long)ours.faceCount, ourDistances.hausdorff, ourDistances.chamfer,
				  (unsigned long)theirs.faceCount, theirDistances.hausdorff, theirDistances.chamfer,
				  ourDistances.hausdorff / theirDistances.hausdorff, ourDistances.chamfer / theirDistances.chamfer);
			XCTAssertLessThanOrEqual(ourDistances.hausdorff, NFKDecimationHausdorffRatioPlaceholder * theirDistances.hausdorff, @"%@ → %lu", prefix, (unsigned long)faces);
			XCTAssertLessThanOrEqual(ourDistances.chamfer, NFKDecimationChamferRatioPlaceholder * theirDistances.chamfer, @"%@ → %lu", prefix, (unsigned long)faces);
		}
	}
}

- (void)testTheSurfaceMeasureIsZeroForAMeshAndItself
{
	NFKMeasuredSurface *sphere = [[NFKMeasuredSurface alloc] initWithMesh:NFKIcosphere(2) sampleCount:2000];
	NFKSurfaceDistances same = NFKMeasureSurfaces(sphere, sphere);
	XCTAssertLessThan(same.hausdorff, 1e-6);
	NFKSurfaceDistances coarse = NFKMeasureSurfaces([[NFKMeasuredSurface alloc] initWithMesh:NFKIcosphere(1) sampleCount:2000],
													[[NFKMeasuredSurface alloc] initWithMesh:NFKIcosphere(3) sampleCount:2000]);
	XCTAssertGreaterThan(coarse.hausdorff, 0.01);
}

@end
