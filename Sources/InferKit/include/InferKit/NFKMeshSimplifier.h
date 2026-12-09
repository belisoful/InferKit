//
//  NFKMeshSimplifier.h
//  InferKit
//

#ifndef NFKMeshSimplifier_h
#define NFKMeshSimplifier_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKMesh.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKMeshSimplifierOptions
	@abstract   The settings of a mesh simplification: the weld before it and the edge collapses it makes.
	@discussion A new instance holds the defaults. Each default is the one MeshLab's "Merge Close
				Vertices" and "Quadric Edge Collapse Decimation" filters document, so a simplification with
				the defaults follows the two-step simplification 3D-generation releases run after surface
				extraction.

				Introduced in InferKit 0.4.0.
*/
@interface NFKMeshSimplifierOptions : NSObject <NSCopying>

/*! The weld distance as a fraction of the bounding box's diagonal. Vertices within this distance of a
	kept vertex become that vertex before any edge collapses. 0 skips the weld. The default is 0.0001.
	The weld joins a texture seam's coincident vertices, so a textured mesh sets 0. */
@property (nonatomic) float mergeDistanceFraction;

/*! YES keeps every boundary vertex where it is: no collapse touches a vertex on an edge that has one
	face. The default is NO. */
@property (nonatomic) BOOL preservesBoundary;

/*! The weight of the planes that hold a boundary edge in place, relative to the surface's own planes.
	Above 1 a boundary simplifies less, below 1 more. Must be positive. The default is 1. */
@property (nonatomic) float boundaryWeight;

/*! YES rejects a collapse that turns any remaining face's normal by more than a quarter turn, so no face
	flips over. The default is NO. */
@property (nonatomic) BOOL preservesNormalOrientation;

/*! YES places each collapsed vertex at the point of least quadric error. NO keeps one of the edge's two
	vertices, so the result's positions are a subset of the input's. The default is YES. */
@property (nonatomic) BOOL usesOptimalPlacement;

/*! The face shape below which a collapse costs more, in 0...1. A face's shape is 1 for an equilateral
	triangle and 0 for a degenerate one. A collapse whose worst new face falls below the threshold has
	its error scaled by threshold / shape, an error near zero counting as a small floor so the penalty
	still orders it. 0 applies no penalty. The default is 0.3. */
@property (nonatomic) float qualityThreshold;

/*! YES adds a plane through each edge, perpendicular to its face, to the quadrics, so the triangles of a
	flat region keep their shape as it simplifies. The default is NO. */
@property (nonatomic) BOOL simplifiesPlanarRegions;

/*! The weight of the planar planes when simplifiesPlanarRegions is YES. Lower values simplify flat
	regions more. Must not be negative. The default is 0.001. */
@property (nonatomic) float planarWeight;

@end

/*!
	@category   NFKMesh (NFKMeshSimplifier)
	@abstract   Reduces a mesh to a face count by quadric-error edge collapse.
	@discussion The simplification follows Garland and Heckbert, "Surface Simplification Using Quadric
				Error Metrics" (SIGGRAPH 1997):
				- Each vertex holds a quadric: the sum of its faces' plane quadrics, each weighted by the
				  face's area. A boundary edge adds a plane through the edge perpendicular to its face,
				  weighted by boundaryWeight and the edge's squared length.
				- Every edge is a candidate collapse, ordered by the quadric error of its merged vertex at
				  its placement. Equal errors are ordered by the lower vertex index, then the higher.
				- The placement solves the quadric's 3×3 system. A singular system, or a solution farther
				  than the edge's length from its midpoint, falls back to the least-error point on the edge.
				- A collapse is rejected when it breaks the link condition (the two vertices share a
				  neighbor that is not opposite the edge), joins two boundary vertices across the interior,
				  makes two faces coincide, or collapses an edge of three or more faces.
				Each interior collapse removes two faces and each boundary collapse one. One face above
				faceCount, only a boundary collapse is taken while one passes its checks, and otherwise the
				cheapest interior collapse ends one face below. A closed mesh, whose face count is even,
				therefore reaches an odd target one below it. The simplification stops above faceCount when
				no candidate passes its checks.

				The result keeps each attribute the mesh has. A merged vertex's normal, color, and texture
				coordinate interpolate the edge's two vertices at its placement's projection onto the edge,
				and its normal is normalized. The material carries over unchanged. The result holds the
				remaining vertices and faces in their input order, without unreferenced vertices or
				degenerate faces.

				Introduced in InferKit 0.4.0.
*/
@interface NFKMesh (NFKMeshSimplifier)

/*! The mesh reduced to faceCount faces with the default NFKMeshSimplifierOptions. See
	meshBySimplifyingToFaceCount:options:error:. Introduced in InferKit 0.4.0. */
- (nullable NFKMesh *)meshBySimplifyingToFaceCount:(NSUInteger)faceCount error:(NSError **)error
	NS_SWIFT_NAME(simplified(toFaceCount:));

/*!
	@method     meshBySimplifyingToFaceCount:options:error:
	@abstract   The mesh reduced to faceCount faces.
	@discussion A mesh with faceCount faces or fewer returns as a copy, without the weld. Otherwise the
				vertices are welded at options.mergeDistanceFraction of the bounding box's diagonal, and
				edges collapse until the face count reaches faceCount. Returns nil and fills error with
				kNFKError_InferenceUnsupported in NFKInferenceErrorDomain when faceCount is 0 and the mesh
				has faces, boundaryWeight is not positive, planarWeight is negative, or qualityThreshold
				lies outside 0...1. Introduced in InferKit 0.4.0.
*/
- (nullable NFKMesh *)meshBySimplifyingToFaceCount:(NSUInteger)faceCount
										   options:(NFKMeshSimplifierOptions *)options
											 error:(NSError **)error
	NS_SWIFT_NAME(simplified(toFaceCount:options:));

/*!
	@method     meshByMergingVerticesWithinDistance:
	@abstract   The mesh with each vertex within distance of a kept vertex welded to it.
	@discussion Vertices are visited in index order. An unwelded vertex is kept, and every unwelded vertex
				within distance of it becomes it, taking its position and attributes. Faces that lose a
				corner and vertices no face references are removed; the rest keep their order. A distance
				of 0 or below returns a copy. Introduced in InferKit 0.4.0.
*/
- (NFKMesh *)meshByMergingVerticesWithinDistance:(float)distance NS_SWIFT_NAME(mergingVertices(within:));

@end

NS_ASSUME_NONNULL_END

#endif /* NFKMeshSimplifier_h */
