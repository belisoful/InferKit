//
//  NFKMeshSimplifier.m
//  InferKit
//

#import "NFKMeshSimplifier.h"
#import "NFKErrors.h"
#import <simd/simd.h>

@implementation NFKMeshSimplifierOptions

- (instancetype)init
{
	self = [super init];
	if (self == nil) {
		return nil;
	}
	_mergeDistanceFraction = 0.0001f;
	_preservesBoundary = NO;
	_boundaryWeight = 1;
	_preservesNormalOrientation = NO;
	_usesOptimalPlacement = YES;
	_qualityThreshold = 0.3f;
	_simplifiesPlanarRegions = NO;
	_planarWeight = 0.001f;
	return self;
}

- (id)copyWithZone:(NSZone *)zone
{
	NFKMeshSimplifierOptions *copy = [[[self class] allocWithZone:zone] init];
	copy.mergeDistanceFraction = self.mergeDistanceFraction;
	copy.preservesBoundary = self.preservesBoundary;
	copy.boundaryWeight = self.boundaryWeight;
	copy.preservesNormalOrientation = self.preservesNormalOrientation;
	copy.usesOptimalPlacement = self.usesOptimalPlacement;
	copy.qualityThreshold = self.qualityThreshold;
	copy.simplifiesPlanarRegions = self.simplifiesPlanarRegions;
	copy.planarWeight = self.planarWeight;
	return copy;
}

@end

static BOOL NFKMeshSimplifierFail(NSError **error, NSString *reason)
{
	if (error != NULL) {
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceUnsupported
								 userInfo:@{ NSLocalizedDescriptionKey: [NSString stringWithFormat:@"The mesh cannot be simplified: %@.", reason] }];
	}
	return NO;
}

#pragma mark - Assembly

static double NFKMeshDiagonal(NFKMesh *mesh)
{
	NFKMeshVector minimum = mesh.boundingBoxMinimum;
	NFKMeshVector maximum = mesh.boundingBoxMaximum;
	double dx = (double)maximum.x - minimum.x;
	double dy = (double)maximum.y - minimum.y;
	double dz = (double)maximum.z - minimum.z;
	return sqrt(dx * dx + dy * dy + dz * dz);
}

/*! The attribute arrays a simplification reads and writes, float32 in vertex order; an absent attribute is NULL. */
typedef struct {
	float *positions;
	float *normals;
	float *colors;
	float *textureCoordinates;
} NFKMeshAttributes;

static float *NFKMeshCopyFloats(NSData *_Nullable data)
{
	if (data == nil || data.length == 0) {
		return NULL;
	}
	float *values = malloc(data.length);
	memcpy(values, data.bytes, data.length);
	return values;
}

static NFKMeshAttributes NFKMeshAttributesOf(NFKMesh *mesh)
{
	NFKMeshAttributes attributes = {
		NFKMeshCopyFloats(mesh.positions), NFKMeshCopyFloats(mesh.normals),
		NFKMeshCopyFloats(mesh.colors), NFKMeshCopyFloats(mesh.textureCoordinates)
	};
	return attributes;
}

static void NFKMeshAttributesFree(NFKMeshAttributes *attributes)
{
	free(attributes->positions);
	free(attributes->normals);
	free(attributes->colors);
	free(attributes->textureCoordinates);
}

static NSData *_Nullable NFKMeshCompacted(const float *_Nullable values, NSUInteger width, const uint32_t *order, NSUInteger count)
{
	if (values == NULL) {
		return nil;
	}
	NSMutableData *data = [NSMutableData dataWithLength:count * width * sizeof(float)];
	float *out = data.mutableBytes;
	for (NSUInteger i = 0; i < count; i++) {
		memcpy(out + i * width, values + (NSUInteger)order[i] * width, width * sizeof(float));
	}
	return data;
}

/*!
	The mesh of the live faces, each corner read through remap when it is non-NULL. Keeps the referenced
	vertices in index order and the faces in their order; a face with a repeated corner is dropped.
*/
static NFKMesh *NFKMeshAssemble(NFKMesh *source, NFKMeshAttributes attributes, NSUInteger vertexCount,
								const uint32_t *faces, NSUInteger faceCount, const uint8_t *_Nullable faceAlive,
								const uint32_t *_Nullable remap)
{
	uint32_t *newIndex = malloc(MAX(vertexCount, 1) * sizeof(uint32_t));
	for (NSUInteger i = 0; i < vertexCount; i++) {
		newIndex[i] = UINT32_MAX;
	}
	NSMutableData *indices = [NSMutableData dataWithCapacity:faceCount * 12];
	NSUInteger kept = 0;
	for (NSUInteger f = 0; f < faceCount; f++) {
		if (faceAlive != NULL && faceAlive[f] == 0) {
			continue;
		}
		uint32_t corners[3];
		for (NSUInteger k = 0; k < 3; k++) {
			uint32_t corner = faces[f * 3 + k];
			corners[k] = remap != NULL ? remap[corner] : corner;
		}
		if (corners[0] == corners[1] || corners[1] == corners[2] || corners[0] == corners[2]) {
			continue;
		}
		for (NSUInteger k = 0; k < 3; k++) {
			if (newIndex[corners[k]] == UINT32_MAX) {
				newIndex[corners[k]] = (uint32_t)kept++;
			}
		}
		[indices appendBytes:corners length:sizeof corners];
	}
	uint32_t *order = calloc(MAX(kept, 1), sizeof(uint32_t));
	NSUInteger next = 0;
	for (NSUInteger i = 0; i < vertexCount; i++) {
		if (newIndex[i] != UINT32_MAX) {
			newIndex[i] = (uint32_t)next;
			order[next++] = (uint32_t)i;
		}
	}
	uint32_t *written = indices.mutableBytes;
	NSUInteger indexCount = indices.length / 4;
	for (NSUInteger i = 0; i < indexCount; i++) {
		written[i] = newIndex[written[i]];
	}
	NSData *positions = NFKMeshCompacted(attributes.positions, 3, order, next) ?: [NSData data];
	NSData *normals = NFKMeshCompacted(attributes.normals, 3, order, next);
	NSData *colors = NFKMeshCompacted(attributes.colors, 3, order, next);
	NSData *textureCoordinates = NFKMeshCompacted(attributes.textureCoordinates, 2, order, next);
	free(order);
	free(newIndex);
	return [[NFKMesh alloc] initWithPositions:positions normals:normals colors:colors textureCoordinates:textureCoordinates
									  indices:indices material:source.material error:NULL];
}

#pragma mark - Welding

typedef struct {
	int64_t cell[3];
	uint32_t vertex;
} NFKWeldEntry;

static int NFKWeldEntryCompare(const void *left, const void *right)
{
	const NFKWeldEntry *a = left;
	const NFKWeldEntry *b = right;
	for (NSUInteger k = 0; k < 3; k++) {
		if (a->cell[k] != b->cell[k]) {
			return a->cell[k] < b->cell[k] ? -1 : 1;
		}
	}
	return a->vertex < b->vertex ? -1 : (a->vertex > b->vertex ? 1 : 0);
}

/*! The index of the first entry at or after cell. */
static NSUInteger NFKWeldLowerBound(const NFKWeldEntry *entries, NSUInteger count, const int64_t cell[3])
{
	NFKWeldEntry probe = { { cell[0], cell[1], cell[2] }, 0 };
	NSUInteger low = 0;
	NSUInteger high = count;
	while (low < high) {
		NSUInteger middle = low + (high - low) / 2;
		if (NFKWeldEntryCompare(&entries[middle], &probe) < 0) {
			low = middle + 1;
		} else {
			high = middle;
		}
	}
	return low;
}

static int64_t NFKWeldCell(double coordinate, double size)
{
	double cell = floor(coordinate / size);
	// Converting a double outside int64's range is undefined; the clamp keeps a far or non-finite
	// coordinate's cell in range.
	return (int64_t)fmax(fmin(cell, 4.0e18), -4.0e18);
}

/*! Each vertex's representative: the first vertex in index order within distance of it that was kept. */
static uint32_t *NFKWeldRepresentatives(const float *positions, NSUInteger vertexCount, double distance)
{
	NFKWeldEntry *entries = malloc(MAX(vertexCount, 1) * sizeof(NFKWeldEntry));
	for (NSUInteger i = 0; i < vertexCount; i++) {
		for (NSUInteger k = 0; k < 3; k++) {
			entries[i].cell[k] = NFKWeldCell(positions[i * 3 + k], distance);
		}
		entries[i].vertex = (uint32_t)i;
	}
	qsort(entries, vertexCount, sizeof(NFKWeldEntry), NFKWeldEntryCompare);
	int64_t (*cells)[3] = malloc(MAX(vertexCount, 1) * sizeof(int64_t[3]));
	for (NSUInteger i = 0; i < vertexCount; i++) {
		memcpy(cells[entries[i].vertex], entries[i].cell, sizeof(int64_t[3]));
	}
	uint32_t *representative = malloc(MAX(vertexCount, 1) * sizeof(uint32_t));
	for (NSUInteger i = 0; i < vertexCount; i++) {
		representative[i] = UINT32_MAX;
	}
	double limit = distance * distance;
	for (NSUInteger i = 0; i < vertexCount; i++) {
		if (representative[i] != UINT32_MAX) {
			continue;
		}
		representative[i] = (uint32_t)i;
		const float *p = positions + i * 3;
		for (int64_t dx = -1; dx <= 1; dx++) {
			for (int64_t dy = -1; dy <= 1; dy++) {
				for (int64_t dz = -1; dz <= 1; dz++) {
					int64_t cell[3] = { cells[i][0] + dx, cells[i][1] + dy, cells[i][2] + dz };
					for (NSUInteger e = NFKWeldLowerBound(entries, vertexCount, cell); e < vertexCount; e++) {
						if (memcmp(entries[e].cell, cell, sizeof cell) != 0) {
							break;
						}
						uint32_t j = entries[e].vertex;
						if (representative[j] != UINT32_MAX) {
							continue;
						}
						const float *q = positions + (NSUInteger)j * 3;
						double ex = (double)q[0] - p[0];
						double ey = (double)q[1] - p[1];
						double ez = (double)q[2] - p[2];
						if (ex * ex + ey * ey + ez * ez <= limit) {
							representative[j] = (uint32_t)i;
						}
					}
				}
			}
		}
	}
	free(cells);
	free(entries);
	return representative;
}

#pragma mark - Quadrics

/*! A symmetric 4×4 quadric's ten distinct entries: aa ab ac ad bb bc bd cc cd dd. */
typedef struct {
	double q[10];
} NFKQuadric;

static void NFKQuadricAddPlane(NFKQuadric *quadric, simd_double3 normal, double offset, double weight)
{
	double a = normal.x;
	double b = normal.y;
	double c = normal.z;
	double d = offset;
	double terms[10] = { a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d };
	for (NSUInteger i = 0; i < 10; i++) {
		quadric->q[i] += weight * terms[i];
	}
}

static NFKQuadric NFKQuadricSum(const NFKQuadric *left, const NFKQuadric *right)
{
	NFKQuadric sum;
	for (NSUInteger i = 0; i < 10; i++) {
		sum.q[i] = left->q[i] + right->q[i];
	}
	return sum;
}

static double NFKQuadricError(const NFKQuadric *quadric, simd_double3 p)
{
	const double *q = quadric->q;
	double x = p.x;
	double y = p.y;
	double z = p.z;
	return q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x
		 + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y
		 + q[7] * z * z + 2 * q[8] * z + q[9];
}

/*! The quadric's gradient half at p: A p + b. */
static simd_double3 NFKQuadricHalfGradient(const NFKQuadric *quadric, simd_double3 p)
{
	const double *q = quadric->q;
	return simd_make_double3(q[0] * p.x + q[1] * p.y + q[2] * p.z + q[3],
							 q[1] * p.x + q[4] * p.y + q[5] * p.z + q[6],
							 q[2] * p.x + q[5] * p.y + q[7] * p.z + q[8]);
}

/*! The point of least error, or NO when the 3×3 system is singular to working precision. */
static BOOL NFKQuadricMinimum(const NFKQuadric *quadric, simd_double3 *outPoint)
{
	const double *q = quadric->q;
	double a = q[0], b = q[1], c = q[2], d = q[4], e = q[5], f = q[7];
	double c00 = d * f - e * e;
	double c01 = c * e - b * f;
	double c02 = b * e - c * d;
	double determinant = a * c00 + b * c01 + c * c02;
	double trace = a + d + f;
	if (!(trace > 0) || fabs(determinant) <= 1e-12 * trace * trace * trace) {
		return NO;
	}
	double c11 = a * f - c * c;
	double c12 = b * c - a * e;
	double c22 = a * d - b * b;
	double rx = -q[3];
	double ry = -q[6];
	double rz = -q[8];
	*outPoint = simd_make_double3((c00 * rx + c01 * ry + c02 * rz) / determinant,
								  (c01 * rx + c11 * ry + c12 * rz) / determinant,
								  (c02 * rx + c12 * ry + c22 * rz) / determinant);
	return YES;
}

#pragma mark - Simplifier state

typedef struct {
	uint32_t *items;
	uint32_t count;
	uint32_t capacity;
} NFKIndexList;

static void NFKIndexListAppend(NFKIndexList *list, uint32_t value)
{
	if (list->count == list->capacity) {
		list->capacity = MAX(list->capacity * 2, 8u);
		list->items = realloc(list->items, list->capacity * sizeof(uint32_t));
	}
	list->items[list->count++] = value;
}

static void NFKIndexListRemove(NFKIndexList *list, uint32_t value)
{
	for (uint32_t i = 0; i < list->count; i++) {
		if (list->items[i] == value) {
			memmove(list->items + i, list->items + i + 1, (list->count - i - 1) * sizeof(uint32_t));
			list->count--;
			return;
		}
	}
}

/*! A neighbor of a vertex and the number of the vertex's faces it shares. */
typedef struct {
	uint32_t vertex;
	uint32_t faces;
} NFKRingEntry;

typedef struct {
	NFKRingEntry *entries;
	NSUInteger count;
	NSUInteger capacity;
} NFKRing;

typedef struct {
	double cost;
	uint32_t low;
	uint32_t high;
	uint32_t lowVersion;
	uint32_t highVersion;
} NFKCollapseEntry;

typedef struct {
	double cost;
	simd_double3 position;
	double t;
	uint32_t removedFaces;
} NFKCollapsePlan;

typedef struct {
	NSUInteger vertexCount;
	NSUInteger faceCount;
	NSUInteger liveFaces;
	simd_double3 *positions;
	NFKMeshAttributes attributes;
	uint32_t *faces;
	uint8_t *faceAlive;
	uint8_t *vertexAlive;
	uint32_t *versions;
	NFKQuadric *quadrics;
	NFKIndexList *incident;
	NFKCollapseEntry *heap;
	NSUInteger heapCount;
	NSUInteger heapCapacity;
	NFKRing ringLow;
	NFKRing ringHigh;
	uint32_t *pairs;
	NSUInteger pairCapacity;
	simd_double3 center;
	double scale;
	BOOL preservesBoundary;
	BOOL preservesNormalOrientation;
	BOOL usesOptimalPlacement;
	double qualityThreshold;
} NFKSimplifier;

static BOOL NFKFaceHas(const NFKSimplifier *s, uint32_t face, uint32_t vertex)
{
	const uint32_t *f = s->faces + (NSUInteger)face * 3;
	return f[0] == vertex || f[1] == vertex || f[2] == vertex;
}

/*! Fills ring with vertex's neighbors in first-seen order and the faces each shares with it. */
static void NFKGatherRing(NFKSimplifier *s, uint32_t vertex, NFKRing *ring)
{
	ring->count = 0;
	NFKIndexList *list = &s->incident[vertex];
	for (uint32_t i = 0; i < list->count; i++) {
		const uint32_t *f = s->faces + (NSUInteger)list->items[i] * 3;
		for (NSUInteger k = 0; k < 3; k++) {
			uint32_t neighbor = f[k];
			if (neighbor == vertex) {
				continue;
			}
			NSUInteger j = 0;
			while (j < ring->count && ring->entries[j].vertex != neighbor) {
				j++;
			}
			if (j == ring->count) {
				if (ring->count == ring->capacity) {
					ring->capacity = MAX(ring->capacity * 2, (NSUInteger)32);
					ring->entries = realloc(ring->entries, ring->capacity * sizeof(NFKRingEntry));
				}
				ring->entries[ring->count].vertex = neighbor;
				ring->entries[ring->count].faces = 0;
				ring->count++;
			}
			ring->entries[j].faces++;
		}
	}
}

static uint32_t NFKRingFaces(const NFKRing *ring, uint32_t vertex)
{
	for (NSUInteger j = 0; j < ring->count; j++) {
		if (ring->entries[j].vertex == vertex) {
			return ring->entries[j].faces;
		}
	}
	return 0;
}

static BOOL NFKRingIsBoundary(const NFKRing *ring)
{
	for (NSUInteger j = 0; j < ring->count; j++) {
		if (ring->entries[j].faces == 1) {
			return YES;
		}
	}
	return NO;
}

#pragma mark - Collapse planning

/*!
	The placement on the edge from a to b of least error under quadric, with its parameter t along the edge.
	An error that does not change along the edge, to working precision, places the vertex at the midpoint.
*/
static simd_double3 NFKSegmentMinimum(const NFKQuadric *quadric, simd_double3 a, simd_double3 b, double *outT)
{
	simd_double3 direction = b - a;
	const double *q = quadric->q;
	double scale = (q[0] + q[4] + q[7]) * simd_length_squared(direction);
	double curvature = simd_dot(direction, NFKQuadricHalfGradient(quadric, direction) - NFKQuadricHalfGradient(quadric, simd_make_double3(0, 0, 0)));
	double slope = simd_dot(NFKQuadricHalfGradient(quadric, a), direction);
	double t;
	if (curvature > 1e-9 * scale) {
		t = fmin(fmax(-slope / curvature, 0), 1);
	} else {
		double atA = NFKQuadricError(quadric, a);
		double atB = NFKQuadricError(quadric, b);
		t = fabs(atA - atB) <= 1e-9 * scale ? 0.5 : (atA < atB ? 0 : 1);
	}
	*outT = t;
	return a + t * direction;
}

static void NFKPlacement(const NFKSimplifier *s, const NFKQuadric *quadric, uint32_t low, uint32_t high, NFKCollapsePlan *plan)
{
	simd_double3 a = s->positions[low];
	simd_double3 b = s->positions[high];
	if (!s->usesOptimalPlacement) {
		BOOL highIsBetter = NFKQuadricError(quadric, b) < NFKQuadricError(quadric, a);
		plan->position = highIsBetter ? b : a;
		plan->t = highIsBetter ? 1 : 0;
		return;
	}
	simd_double3 optimum;
	double length = simd_length(b - a);
	if (NFKQuadricMinimum(quadric, &optimum) && simd_length(optimum - 0.5 * (a + b)) <= length) {
		plan->position = optimum;
		double lengthSquared = length * length;
		plan->t = lengthSquared > 0 ? fmin(fmax(simd_dot(optimum - a, b - a) / lengthSquared, 0), 1) : 0;
		return;
	}
	plan->position = NFKSegmentMinimum(quadric, a, b, &plan->t);
}

/*! The smallest error a penalized collapse is charged, in the unit-diagonal frame the simplifier works in. */
static const double NFKCollapseErrorFloor = 1e-20;

/*! The shape of triangle (p0, p1, p2): 1 equilateral, 0 degenerate. */
static double NFKTriangleShape(simd_double3 cross, simd_double3 p0, simd_double3 p1, simd_double3 p2)
{
	double squares = simd_length_squared(p1 - p0) + simd_length_squared(p2 - p1) + simd_length_squared(p0 - p2);
	return squares > 0 ? 2 * sqrt(3.0) * simd_length(cross) / squares : 0;
}

/*!
	Checks the surviving faces around one of the edge's ends once the end moves to position: their
	orientation, their worst shape, and their corner pairs for a coincident face.
*/
static BOOL NFKCheckFan(NFKSimplifier *s, uint32_t end, uint32_t other, simd_double3 position, BOOL collectPairs,
						NSUInteger *pairCount, double *worstShape)
{
	NFKIndexList *list = &s->incident[end];
	for (uint32_t i = 0; i < list->count; i++) {
		uint32_t face = list->items[i];
		if (NFKFaceHas(s, face, other)) {
			continue;
		}
		const uint32_t *f = s->faces + (NSUInteger)face * 3;
		simd_double3 before[3];
		simd_double3 after[3];
		uint32_t rest[2] = { 0, 0 };
		NSUInteger restCount = 0;
		for (NSUInteger k = 0; k < 3; k++) {
			before[k] = s->positions[f[k]];
			after[k] = f[k] == end ? position : before[k];
			if (f[k] != end) {
				rest[restCount++] = f[k];
			}
		}
		simd_double3 crossBefore = simd_cross(before[1] - before[0], before[2] - before[0]);
		simd_double3 crossAfter = simd_cross(after[1] - after[0], after[2] - after[0]);
		if (s->preservesNormalOrientation && simd_length_squared(crossBefore) > 0 && !(simd_dot(crossBefore, crossAfter) > 0)) {
			return NO;
		}
		*worstShape = fmin(*worstShape, NFKTriangleShape(crossAfter, after[0], after[1], after[2]));
		uint32_t lowRest = MIN(rest[0], rest[1]);
		uint32_t highRest = MAX(rest[0], rest[1]);
		if (collectPairs) {
			if ((*pairCount + 1) * 2 > s->pairCapacity) {
				s->pairCapacity = MAX(s->pairCapacity * 2, (NSUInteger)64);
				s->pairs = realloc(s->pairs, s->pairCapacity * sizeof(uint32_t));
			}
			s->pairs[*pairCount * 2] = lowRest;
			s->pairs[*pairCount * 2 + 1] = highRest;
			(*pairCount)++;
			continue;
		}
		for (NSUInteger p = 0; p < *pairCount; p++) {
			if (s->pairs[p * 2] == lowRest && s->pairs[p * 2 + 1] == highRest) {
				return NO;
			}
		}
	}
	return YES;
}

/*! Plans the collapse of the edge (low, high) into low, or returns NO when the collapse is not allowed. */
static BOOL NFKPlanCollapse(NFKSimplifier *s, uint32_t low, uint32_t high, NFKCollapsePlan *plan)
{
	if (s->vertexAlive[low] == 0 || s->vertexAlive[high] == 0) {
		return NO;
	}
	NFKGatherRing(s, low, &s->ringLow);
	NFKGatherRing(s, high, &s->ringHigh);
	uint32_t edgeFaces = NFKRingFaces(&s->ringLow, high);
	if (edgeFaces == 0 || edgeFaces > 2) {
		return NO;
	}
	BOOL lowOnBoundary = NFKRingIsBoundary(&s->ringLow);
	BOOL highOnBoundary = NFKRingIsBoundary(&s->ringHigh);
	if (s->preservesBoundary && (lowOnBoundary || highOnBoundary)) {
		return NO;
	}
	if (edgeFaces == 2 && lowOnBoundary && highOnBoundary) {
		return NO;
	}
	uint32_t shared = 0;
	for (NSUInteger j = 0; j < s->ringLow.count; j++) {
		uint32_t neighbor = s->ringLow.entries[j].vertex;
		if (neighbor != high && NFKRingFaces(&s->ringHigh, neighbor) > 0) {
			shared++;
		}
	}
	if (shared != edgeFaces) {
		return NO;
	}
	NFKQuadric quadric = NFKQuadricSum(&s->quadrics[low], &s->quadrics[high]);
	NFKPlacement(s, &quadric, low, high, plan);
	double error = fmax(NFKQuadricError(&quadric, plan->position), 0);
	double worstShape = 1;
	NSUInteger pairCount = 0;
	if (!NFKCheckFan(s, low, high, plan->position, YES, &pairCount, &worstShape)
		|| !NFKCheckFan(s, high, low, plan->position, NO, &pairCount, &worstShape)) {
		return NO;
	}
	if (s->qualityThreshold > 0 && worstShape < s->qualityThreshold) {
		error = fmax(error, NFKCollapseErrorFloor) * s->qualityThreshold / fmax(worstShape, 1e-3);
	}
	plan->cost = error;
	plan->removedFaces = edgeFaces;
	return YES;
}

#pragma mark - Priority queue

static BOOL NFKCollapseEntryPrecedes(const NFKCollapseEntry *a, const NFKCollapseEntry *b)
{
	if (a->cost != b->cost) {
		return a->cost < b->cost;
	}
	if (a->low != b->low) {
		return a->low < b->low;
	}
	return a->high < b->high;
}

static void NFKHeapPush(NFKSimplifier *s, NFKCollapseEntry entry)
{
	if (s->heapCount == s->heapCapacity) {
		s->heapCapacity = MAX(s->heapCapacity * 2, (NSUInteger)1024);
		s->heap = realloc(s->heap, s->heapCapacity * sizeof(NFKCollapseEntry));
	}
	NSUInteger i = s->heapCount++;
	while (i > 0) {
		NSUInteger parent = (i - 1) / 2;
		if (!NFKCollapseEntryPrecedes(&entry, &s->heap[parent])) {
			break;
		}
		s->heap[i] = s->heap[parent];
		i = parent;
	}
	s->heap[i] = entry;
}

static NFKCollapseEntry NFKHeapPop(NFKSimplifier *s)
{
	NFKCollapseEntry top = s->heap[0];
	NFKCollapseEntry last = s->heap[--s->heapCount];
	NSUInteger i = 0;
	NSUInteger count = s->heapCount;
	while (count > 0) {
		NSUInteger child = i * 2 + 1;
		if (child >= count) {
			break;
		}
		if (child + 1 < count && NFKCollapseEntryPrecedes(&s->heap[child + 1], &s->heap[child])) {
			child++;
		}
		if (!NFKCollapseEntryPrecedes(&s->heap[child], &last)) {
			break;
		}
		s->heap[i] = s->heap[child];
		i = child;
	}
	if (count > 0) {
		s->heap[i] = last;
	}
	return top;
}

static void NFKPushEdge(NFKSimplifier *s, uint32_t a, uint32_t b)
{
	uint32_t low = MIN(a, b);
	uint32_t high = MAX(a, b);
	NFKCollapsePlan plan;
	if (!NFKPlanCollapse(s, low, high, &plan)) {
		return;
	}
	NFKCollapseEntry entry = { plan.cost, low, high, s->versions[low], s->versions[high] };
	NFKHeapPush(s, entry);
}

/*! Pushes every edge (vertex, neighbor) of vertex; the neighbors are copied first because planning reuses the rings. */
static void NFKPushEdgesOf(NFKSimplifier *s, uint32_t vertex, BOOL higherOnly)
{
	NFKGatherRing(s, vertex, &s->ringLow);
	NSUInteger count = s->ringLow.count;
	uint32_t *neighbors = malloc(MAX(count, 1) * sizeof(uint32_t));
	for (NSUInteger j = 0; j < count; j++) {
		neighbors[j] = s->ringLow.entries[j].vertex;
	}
	for (NSUInteger j = 0; j < count; j++) {
		if (!higherOnly || neighbors[j] > vertex) {
			NFKPushEdge(s, vertex, neighbors[j]);
		}
	}
	free(neighbors);
}

#pragma mark - Collapse

static void NFKInterpolate(float *_Nullable values, NSUInteger width, uint32_t low, uint32_t high, double t, BOOL normalize)
{
	if (values == NULL) {
		return;
	}
	float *a = values + (NSUInteger)low * width;
	const float *b = values + (NSUInteger)high * width;
	float mixed[3];
	double lengthSquared = 0;
	for (NSUInteger k = 0; k < width; k++) {
		mixed[k] = (float)((1 - t) * a[k] + t * b[k]);
		lengthSquared += (double)mixed[k] * mixed[k];
	}
	if (normalize) {
		if (!(lengthSquared > 0)) {
			return;
		}
		float scale = (float)(1 / sqrt(lengthSquared));
		for (NSUInteger k = 0; k < width; k++) {
			mixed[k] *= scale;
		}
	}
	memcpy(a, mixed, width * sizeof(float));
}

static void NFKCollapse(NFKSimplifier *s, uint32_t low, uint32_t high, const NFKCollapsePlan *plan)
{
	NFKIndexList *moving = &s->incident[high];
	NFKIndexList *keeping = &s->incident[low];
	for (uint32_t i = 0; i < moving->count; i++) {
		uint32_t face = moving->items[i];
		uint32_t *f = s->faces + (NSUInteger)face * 3;
		if (NFKFaceHas(s, face, low)) {
			s->faceAlive[face] = 0;
			s->liveFaces--;
			for (NSUInteger k = 0; k < 3; k++) {
				if (f[k] != low && f[k] != high) {
					NFKIndexListRemove(&s->incident[f[k]], face);
				}
			}
			NFKIndexListRemove(keeping, face);
			continue;
		}
		for (NSUInteger k = 0; k < 3; k++) {
			if (f[k] == high) {
				f[k] = low;
			}
		}
		NFKIndexListAppend(keeping, face);
	}
	moving->count = 0;
	s->vertexAlive[high] = 0;
	float *output = s->attributes.positions + (NSUInteger)low * 3;
	if (simd_equal(plan->position, s->positions[high])) {
		memcpy(output, s->attributes.positions + (NSUInteger)high * 3, 3 * sizeof(float));
	} else if (!simd_equal(plan->position, s->positions[low])) {
		simd_double3 p = plan->position * s->scale + s->center;
		output[0] = (float)p.x;
		output[1] = (float)p.y;
		output[2] = (float)p.z;
	}
	s->positions[low] = plan->position;
	s->quadrics[low] = NFKQuadricSum(&s->quadrics[low], &s->quadrics[high]);
	NFKInterpolate(s->attributes.normals, 3, low, high, plan->t, YES);
	NFKInterpolate(s->attributes.colors, 3, low, high, plan->t, NO);
	NFKInterpolate(s->attributes.textureCoordinates, 2, low, high, plan->t, NO);
	s->versions[low]++;
}

#pragma mark - Setup

typedef struct {
	uint64_t key;
	uint32_t face;
} NFKEdgeEntry;

static int NFKEdgeEntryCompare(const void *left, const void *right)
{
	const NFKEdgeEntry *a = left;
	const NFKEdgeEntry *b = right;
	if (a->key != b->key) {
		return a->key < b->key ? -1 : 1;
	}
	return a->face < b->face ? -1 : (a->face > b->face ? 1 : 0);
}

static simd_double3 NFKFaceUnitNormal(const NFKSimplifier *s, uint32_t face, double *outArea)
{
	const uint32_t *f = s->faces + (NSUInteger)face * 3;
	simd_double3 cross = simd_cross(s->positions[f[1]] - s->positions[f[0]], s->positions[f[2]] - s->positions[f[0]]);
	double length = simd_length(cross);
	*outArea = length / 2;
	return length > 0 ? cross / length : simd_make_double3(0, 0, 0);
}

/*! Adds the plane through edge (a, b), perpendicular to the face of normal, weighted by weight times the edge's squared length. */
static void NFKAddEdgePlane(NFKSimplifier *s, uint32_t a, uint32_t b, simd_double3 normal, double weight)
{
	simd_double3 edge = s->positions[b] - s->positions[a];
	simd_double3 perpendicular = simd_cross(edge, normal);
	double length = simd_length(perpendicular);
	if (!(length > 0)) {
		return;
	}
	perpendicular /= length;
	double offset = -simd_dot(perpendicular, s->positions[a]);
	double scaled = weight * simd_length_squared(edge);
	NFKQuadricAddPlane(&s->quadrics[a], perpendicular, offset, scaled);
	NFKQuadricAddPlane(&s->quadrics[b], perpendicular, offset, scaled);
}

static void NFKBuildQuadrics(NFKSimplifier *s, NFKMeshSimplifierOptions *options)
{
	for (NSUInteger face = 0; face < s->faceCount; face++) {
		double area;
		simd_double3 normal = NFKFaceUnitNormal(s, (uint32_t)face, &area);
		if (!(area > 0)) {
			continue;
		}
		const uint32_t *f = s->faces + face * 3;
		double offset = -simd_dot(normal, s->positions[f[0]]);
		for (NSUInteger k = 0; k < 3; k++) {
			NFKQuadricAddPlane(&s->quadrics[f[k]], normal, offset, area);
		}
		if (options.simplifiesPlanarRegions && options.planarWeight > 0) {
			for (NSUInteger k = 0; k < 3; k++) {
				NFKAddEdgePlane(s, f[k], f[(k + 1) % 3], normal, options.planarWeight);
			}
		}
	}
	NSUInteger edgeCount = s->faceCount * 3;
	NFKEdgeEntry *edges = malloc(MAX(edgeCount, 1) * sizeof(NFKEdgeEntry));
	for (NSUInteger face = 0; face < s->faceCount; face++) {
		const uint32_t *f = s->faces + face * 3;
		for (NSUInteger k = 0; k < 3; k++) {
			uint64_t a = f[k];
			uint64_t b = f[(k + 1) % 3];
			edges[face * 3 + k].key = (MIN(a, b) << 32) | MAX(a, b);
			edges[face * 3 + k].face = (uint32_t)face;
		}
	}
	qsort(edges, edgeCount, sizeof(NFKEdgeEntry), NFKEdgeEntryCompare);
	for (NSUInteger i = 0; i < edgeCount; i++) {
		BOOL single = (i == 0 || edges[i - 1].key != edges[i].key) && (i + 1 == edgeCount || edges[i + 1].key != edges[i].key);
		if (!single) {
			continue;
		}
		double area;
		simd_double3 normal = NFKFaceUnitNormal(s, edges[i].face, &area);
		if (area > 0) {
			NFKAddEdgePlane(s, (uint32_t)(edges[i].key >> 32), (uint32_t)(edges[i].key & 0xffffffffu), normal, options.boundaryWeight);
		}
	}
	free(edges);
}

/*!
	One pass over a rebuilt queue: collapses edges in cost order until the face count reaches target or the
	queue empties, and returns the number of collapses. A collapse that would pass below target is skipped
	unless overshoots is YES, in which case the pass stops after the first collapse.
*/
static NSUInteger NFKRunPass(NFKSimplifier *s, NSUInteger target, BOOL overshoots)
{
	s->heapCount = 0;
	for (NSUInteger vertex = 0; vertex < s->vertexCount; vertex++) {
		if (s->vertexAlive[vertex] != 0) {
			NFKPushEdgesOf(s, (uint32_t)vertex, YES);
		}
	}
	NSUInteger collapses = 0;
	while (s->liveFaces > target && s->heapCount > 0) {
		NFKCollapseEntry entry = NFKHeapPop(s);
		if (s->vertexAlive[entry.low] == 0 || s->vertexAlive[entry.high] == 0
			|| s->versions[entry.low] != entry.lowVersion || s->versions[entry.high] != entry.highVersion) {
			continue;
		}
		NFKCollapsePlan plan;
		if (!NFKPlanCollapse(s, entry.low, entry.high, &plan)) {
			continue;
		}
		if (plan.cost > entry.cost) {
			entry.cost = plan.cost;
			NFKHeapPush(s, entry);
			continue;
		}
		if (!overshoots && s->liveFaces - plan.removedFaces < target) {
			continue;
		}
		NFKCollapse(s, entry.low, entry.high, &plan);
		collapses++;
		if (overshoots) {
			break;
		}
		NFKPushEdgesOf(s, entry.low, NO);
	}
	return collapses;
}

static void NFKRun(NFKSimplifier *s, NSUInteger target)
{
	// Each pass rebuilds the queue, so an edge rejected while its neighborhood blocked it is retried.
	// The pass count is bounded so a pathological mesh stays O(n log n).
	for (NSUInteger pass = 0; pass < 64 && s->liveFaces > target; pass++) {
		if (NFKRunPass(s, target, NO) == 0) {
			break;
		}
	}
	// One face above the target with only two-face collapses left: the cheapest one ends one below it.
	if (s->liveFaces > target) {
		NFKRunPass(s, target, YES);
	}
}

static NFKMesh *NFKSimplify(NFKMesh *mesh, NSUInteger target, NFKMeshSimplifierOptions *options)
{
	NFKSimplifier s;
	memset(&s, 0, sizeof s);
	s.vertexCount = mesh.vertexCount;
	s.faceCount = mesh.faceCount;
	s.attributes = NFKMeshAttributesOf(mesh);
	if (s.attributes.positions == NULL) {
		NFKMeshAttributesFree(&s.attributes);
		return mesh;
	}
	s.preservesBoundary = options.preservesBoundary;
	s.preservesNormalOrientation = options.preservesNormalOrientation;
	s.usesOptimalPlacement = options.usesOptimalPlacement;
	s.qualityThreshold = options.qualityThreshold;
	NSUInteger vertexSlots = MAX(s.vertexCount, 1);
	NSUInteger faceSlots = MAX(s.faceCount, 1);
	s.faces = malloc(faceSlots * 3 * sizeof(uint32_t));
	if (s.faceCount > 0) {
		memcpy(s.faces, mesh.indices.bytes, s.faceCount * 3 * sizeof(uint32_t));
	}
	s.faceAlive = calloc(faceSlots, 1);
	s.vertexAlive = calloc(vertexSlots, 1);
	s.versions = calloc(vertexSlots, sizeof(uint32_t));
	s.quadrics = calloc(vertexSlots, sizeof(NFKQuadric));
	s.incident = calloc(vertexSlots, sizeof(NFKIndexList));
	s.positions = malloc(vertexSlots * sizeof(simd_double3));

	// The simplifier works in a frame centered on the bounding box and scaled to a unit diagonal, so its
	// error floor and singularity tests are independent of the mesh's size and placement.
	NFKMeshVector minimum = mesh.boundingBoxMinimum;
	NFKMeshVector maximum = mesh.boundingBoxMaximum;
	simd_double3 center = simd_make_double3(((double)minimum.x + maximum.x) / 2, ((double)minimum.y + maximum.y) / 2, ((double)minimum.z + maximum.z) / 2);
	double diagonal = NFKMeshDiagonal(mesh);
	s.center = center;
	s.scale = diagonal > 0 ? diagonal : 1;
	for (NSUInteger i = 0; i < s.vertexCount; i++) {
		const float *p = s.attributes.positions + i * 3;
		s.positions[i] = (simd_make_double3(p[0], p[1], p[2]) - center) / s.scale;
	}
	for (NSUInteger face = 0; face < s.faceCount; face++) {
		const uint32_t *f = s.faces + face * 3;
		if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) {
			continue;
		}
		s.faceAlive[face] = 1;
		s.liveFaces++;
		for (NSUInteger k = 0; k < 3; k++) {
			NFKIndexListAppend(&s.incident[f[k]], (uint32_t)face);
			s.vertexAlive[f[k]] = 1;
		}
	}
	NFKBuildQuadrics(&s, options);
	NFKRun(&s, target);

	NFKMesh *result = NFKMeshAssemble(mesh, s.attributes, s.vertexCount, s.faces, s.faceCount, s.faceAlive, NULL);

	for (NSUInteger i = 0; i < s.vertexCount; i++) {
		free(s.incident[i].items);
	}
	free(s.incident);
	free(s.positions);
	free(s.faces);
	free(s.faceAlive);
	free(s.vertexAlive);
	free(s.versions);
	free(s.quadrics);
	free(s.heap);
	free(s.ringLow.entries);
	free(s.ringHigh.entries);
	free(s.pairs);
	NFKMeshAttributesFree(&s.attributes);
	return result;
}

#pragma mark - Category

@implementation NFKMesh (NFKMeshSimplifier)

- (nullable NFKMesh *)meshBySimplifyingToFaceCount:(NSUInteger)faceCount error:(NSError **)error
{
	return [self meshBySimplifyingToFaceCount:faceCount options:[[NFKMeshSimplifierOptions alloc] init] error:error];
}

- (nullable NFKMesh *)meshBySimplifyingToFaceCount:(NSUInteger)faceCount
										   options:(NFKMeshSimplifierOptions *)options
											 error:(NSError **)error
{
	if (!(options.boundaryWeight > 0)) {
		NFKMeshSimplifierFail(error, @"the boundary weight is not positive");
		return nil;
	}
	if (!(options.planarWeight >= 0)) {
		NFKMeshSimplifierFail(error, @"the planar weight is negative");
		return nil;
	}
	if (!(options.qualityThreshold >= 0 && options.qualityThreshold <= 1)) {
		NFKMeshSimplifierFail(error, @"the quality threshold lies outside 0...1");
		return nil;
	}
	if (self.faceCount <= faceCount) {
		return [self copy];
	}
	if (faceCount == 0) {
		NFKMeshSimplifierFail(error, @"the target face count is 0");
		return nil;
	}
	NFKMesh *welded = self;
	double diagonal = NFKMeshDiagonal(self);
	if (options.mergeDistanceFraction > 0 && diagonal > 0) {
		welded = [self meshByMergingVerticesWithinDistance:(float)(options.mergeDistanceFraction * diagonal)];
	}
	return NFKSimplify(welded, faceCount, options);
}

- (NFKMesh *)meshByMergingVerticesWithinDistance:(float)distance
{
	if (!(distance > 0) || self.vertexCount == 0) {
		return [self copy];
	}
	NFKMeshAttributes attributes = NFKMeshAttributesOf(self);
	if (attributes.positions == NULL) {
		NFKMeshAttributesFree(&attributes);
		return [self copy];
	}
	uint32_t *representative = NFKWeldRepresentatives(attributes.positions, self.vertexCount, distance);
	NFKMesh *welded = NFKMeshAssemble(self, attributes, self.vertexCount, self.indices.bytes, self.faceCount, NULL, representative);
	free(representative);
	NFKMeshAttributesFree(&attributes);
	return welded;
}

@end
