<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: 3D reconstruction and generation

The modality is one image (or one prompt) in, an object out. The core carries the object as `NFKMesh`
(`Sources/InferKit/NFKMesh.m`): packed float32 positions, optional normals, vertex colors, and texture
coordinates, uint32 triangles, an optional `NFKMeshMaterial` (`NFKMeshMaterial.m`: glTF's metallic-roughness
model, each texture an `NFKMeshTexture` holding an encoded PNG or JPEG and its MIME type), typed
accessors, and OBJ, PLY, and GLB writers and readers. The GLB writes the material with its images in the
binary chunk (one sampler, linear with mipmaps, repeating) and the reader reads the first primitive's
material back; OBJ and PLY drop it. A backend returns the mesh under `NFKOutputMesh`; the catalog names
the value type `NFKModelValueTypeMesh` and the task `NFKModelTaskImageTo3D` (`NFKModelTaskTextTo3D` for a
prompt). Gaussians travel as `NFKGaussianSplats` under `NFKOutputGaussianSplats` (value type
`NFKModelValueTypeGaussianSplats`). Points travel as `NFKPointCloud` (`Sources/InferKit/NFKPointCloud.m`: packed float32
positions, optional normals and sRGB colors) under `NFKOutputPointCloud`, and a backend that conditions on points
reads them under `NFKInputPointCloud` (value type `NFKModelValueTypePointCloud`). Its PLY writes the colors as float,
so a cloud read back from its own file equals the one written; the reader goes through `NFKMesh`'s PLY reader and
keeps the vertices. On the wire it is a `pointCloud` object carrying its PLY. On the plugin and server
wire a mesh is a JSON object of its counts carrying its binary PLY, inline as base64 or beside the JSON
as a file; a mesh with a material travels as its GLB instead, under `glb` or as a `.glb` file
(`NFKWireValueObjects.m`, `NFKInferenceWireCoding.m`).
Vertex colors are sRGB-encoded. TripoSR's decoder learns them against the input picture's pixels, and the
reference exports them through trimesh as 8-bit display colors; a Blender render of a known material
(linear 0.9, 0.4, 0.1, sRGB 0.955, 0.665, 0.349) came back from TripoSR with a median vertex color of
(0.816, 0.547, 0.328), near the sRGB values (2026-11-05). glTF defines `COLOR_0` as linear, so the GLB
writer converts sRGB to linear (IEC 61966-2-1) and the reader converts back. The round trip is not bit
exact: float32 sRGB → linear is not injective (adjacent inputs share an output in 16.5 % of [0, 1]), and
an enumeration of every float32 in [0, 1] puts the largest difference at 2.98e-8. A colored mesh with a
material therefore crosses the wire (its GLB form) within that difference; one without a material keeps
its PLY, which quantizes to 8 bits.
The candidate survey behind the modality is `Docs/porting-candidates.md` ("3D asset generation
candidates"); TripoSR is its first port, chosen because it is the smallest permissive model and forces
the mesh type, the surface extraction, and the writers every later port uses.

Mesh simplification is core (`NFKMeshSimplifier.m`, a category on `NFKMesh` plus
`NFKMeshSimplifierOptions`), CPU-only, from the published concept. Provenance: Garland and Heckbert,
"Surface Simplification Using Quadric Error Metrics" (SIGGRAPH 1997); the option names and defaults
follow the user documentation of MeshLab's "Merge Close Vertices" and "Quadric Edge Collapse Decimation"
filters, which TripoSG's optional `simplify_mesh` calls through pymeshlab (GPL). Neither pymeshlab's nor
vcglib's source was read; pymeshlab is a black-box oracle only (`triposg_decimate`). The concept as built:
- Weld: vertices in index order; an unwelded vertex is kept and takes every unwelded vertex within the
  distance (a 27-cell grid search). The default distance is 1/10000 of the bounding box's diagonal.
  pymeshlab's filter list shows the default as "1%", but pymeshlab's resolved parameter values put
  `meshing_merge_close_vertices` at 0.000346410 on a mesh of diagonal 3.46410 (the `triposg_decimate`
  oracle, 2026-11-28), which is the 1/10000 the filter's description gives. The oracle records the
  resolved fraction per case, and the parity test welds at it.
- Quadrics: area-weighted face planes; a boundary edge adds the plane through it perpendicular to its
  face, weighted by `boundaryWeight` × the edge's squared length; planar mode adds that plane for every
  edge at `planarWeight`. The work frame is centered on the bounding box and scaled to a unit diagonal.
- Placement: the 3×3 solve when the determinant exceeds 1e-12 × trace³ and the point lies within one
  edge length of the midpoint; otherwise the least-error point on the edge (midpoint when the error is
  flat along it). Without optimal placement, the better endpoint, the lower index on a tie.
- Checks: the link condition (shared neighbors equal the edge's face count), no interior edge between two
  boundary vertices, no edge of three or more faces, no coincident faces after the collapse, the
  orientation check (`preservesNormalOrientation`: a remaining face's normal keeps a positive dot with its
  current one), frozen boundary vertices (`preservesBoundary`).
- Cost: the quadric error; when the worst new face's shape (2√3 |cross| / Σ edge²) is below
  `qualityThreshold`, the error, floored at 1e-20 in the unit frame, is scaled by threshold / shape.
- Queue: a binary heap ordered by (cost, low index, high index), lazy invalidation by per-vertex
  versions, and a re-push when a popped edge's recomputed cost has risen. A pass rebuilds the queue when
  it empties above the target (at most 64 passes). The survivor is the lower index. A two-face collapse
  that would pass below the target is skipped; when only those remain one face above it, a last pass takes
  the cheapest, so a closed mesh ends one below an odd target.
- Attributes interpolate at the placement's projection onto the edge; normals are renormalized.

- `NFKMLXTripoSR` (`@objc`) — TripoSR (`stabilityai/TripoSR` at `5b521936`, MIT, 1.68 GB float32, 419M
  parameters), a single-forward reconstructor. `+register` under `triposr`; `backendWithWeightsURL:` reads
  the release's `model.ckpt` through the native torch reader; `network(weightsURL:configuration:)` is the
  public builder. `NFKMLXTripoSRNet` (`NFKMLXTripoSR.swift`) mirrors the checkpoint's keys:
  - `image_tokenizer.model.*` is transformers' `ViTModel` layout of DINO ViT-B/16 (`facebook/dino-vitb16`):
    `embeddings.{cls_token,position_embeddings,patch_embeddings.projection}`, `encoder.layer.N.{attention.attention.{query,key,value},attention.output.dense,intermediate.dense,output.dense,layernorm_before,layernorm_after}`,
    `layernorm`. LayerNorm eps is 1e-12 (BERT's), the GELU exact, the pooler dropped at load. Every token
    (class first, 1025 at 512 pixels) is the conditioning. The checkpoint stores the position embeddings at
    the 224-pixel grid (14 × 14 + 1); `ViTModel` interpolates them to 32 × 32 at run time
    (`interpolate_pos_encoding`, bicubic, `align_corners=False`, no antialias, `size=`), which the loader
    does once at load through `NFKMLXPhi4MMImageProcessor.bicubicResized` (torch's cubic, a = −0.75, clamped taps).
    transformers 5.x renames these keys (`layers.N.attention.q_proj`); the port keeps the 4.x names the
    checkpoint has, and the oracle runs on transformers 4.57.
  - `tokenizer.embeddings` `[3, 1024, 32, 32]` is the learned triplane token bank, flattened plane-major
    then row-major into 3072 tokens of 1024 channels.
  - `backbone` is diffusers' `Transformer1D`: a GroupNorm (32 groups, eps 1e-6) over the token channels,
    `proj_in`, 16 `BasicTransformerBlock`s (LayerNorm eps 1e-5; `attn1` self, `attn2` cross to the 768-wide
    image tokens; projections without bias, `to_out.0` with; GEGLU feed-forward `ff.net.0.proj` →
    `ff.net.2`), `proj_out`, and the residual from before the norm. Channels last, the GroupNorm groups run
    along the channel axis with statistics over the group's channels and every token, which is what the
    reference's `[N, C, tokens]` GroupNorm computes.
  - `post_processor.upsample` is a stride-2 `ConvTranspose2d` 1024 → 40 (PyTorch weight `[in, out, kH, kW]`,
    the transposed-convolution axis order at load), giving three 64 × 64 planes of 40 channels: the scene code.
  - `decoder.layers.{0,2,…,18}` is the NeRF MLP as `nn.Sequential` indices (SiLU between, no parameters),
    120 → 64 ×9 → 4; the module keeps parameter-free placeholders at the odd indices so the keys match.
    `query(_:sceneCode:)` is the reference's `query_triplane`: positions over the radius to (−1, 1), each plane
    sampled bilinearly (`grid_sample`, `align_corners=False`, zero padding) at its coordinate pair (xy, xz,
    yz), the three 40-vectors concatenated, density `exp(out₀ − 1)`, color `sigmoid(out₁…₃)`.
  - The mesh: density on a `resolution³` grid over `[−0.87, 0.87]³` (x-major, as `meshgrid(indexing="ij")`
    lays it out), marching cubes at threshold 25, the decoder's color at each vertex. `NFKMarchingCubes`
    derives its 256-case table at first use from the cube's topology (crossed edges paired around each
    face, an ambiguous face keeping its inside corners apart, the loops fanned and wound outward by a
    trilinear indicator test) instead of a typed table; the reference uses torchmcubes, so the two meshes
    are compared by nearest-vertex distance and face count, not vertex by vertex.
  - The frame: the reference reconstructs the picture with its up along +z, its right along +y, and its
    front toward +x. Measured on the released weights (2026-10-28) with a picture whose right and top
    carry their own colors: the right's vertices sit +0.378 along y, the top's +0.422 along z, and the
    depth is the thinnest extent (0.73 along x, against 0.91 and 1.01). `NFKMesh` holds glTF's frame (y
    up, a reconstructed object facing +z), so the backend turns the positions `(x, y, z) → (y, z, x)`
    after the color query, which reads the decoder in its own frame (`NFKMLXTripoSR.gltfFrame`). The map
    is a rotation, so the winding holds. The parity test turns the reference's vertices the same way.
    A later image-to-3D port states its reference's frame here and turns it into glTF's at the output.
  - Preparation mirrors the reference demo (`run.py`): an image with alpha below one is cropped to its
    foreground (the half-open `image[y1:y2, x1:x2]` drops the last row and column), padded to a square, padded
    again to `foregroundRatio` (0.85), composited on mid-gray. An opaque image is centered on a mid-gray
    square of its longer side (a square one is used as it is). The reference resizes an opaque image
    straight to the square, stretching a picture that is not square, and its `--no-remove-bg` help asks
    for one already framed on gray; the square keeps a photograph's proportions, which the stretch lost
    (an 800 × 533 photograph came out 1.02 × 0.966 across its front, measured 2026-10-28). The demo runs
    `rembg` on an image unless `--no-remove-bg` is passed; the backend removes no background, so an opaque
    image's background is reconstructed with the object, and the catalog says so. The model's
    own resize is `F.interpolate(bilinear, align_corners=False, antialias=True)` to 512, a triangle filter
    whose support widens with the scale (`antialiasBilinearMatrix`).
  - Request keys (`NFKMLXTripoSRParameterKey`): `resolution` (256), `threshold` (25), `foregroundRatio`
    (0.85), `vertexColors` (true). The backend declares them, `NFKInputImage`, and `NFKOutputMesh`. A
    resolution outside 16 to 512, a ratio outside 0.05 to 1, or a value that is not a number is refused
    before the run, and so is a ratio below 0.85 that frames the object in a square past 8,192 pixels a
    side (`NFKObject3DFraming`, which Stable Fast 3D shares).
  - Parity: measured against the repository at 107cefd (`run_reference.py triposr --plate subject --size 320`,
    the `triposr` oracle environment), on the released weights: preparation 1.0 (exact), conditioning 0.99999999999996, position embeddings 0.99999999999989, image tokens 0.9999999999940, scene codes 0.99999999999941 (3 × 64 × 64 × 40), density on the 32³ grid 0.99999999997716, color 0.99999999999965; the 64³ mesh has 10,328 faces on both sides and its vertices lie 1.03e-5 of a cell from the reference's in either direction (`NFKMLXTripoSRTests`, 2026-10-28). The reference's own float32 run is the record, so these are float32 rounding.
  - **Customization: untrainable here.** The repository publishes inference code only; the paper's
    multi-view rendering objective has no training script to measure against. The network builder stays
    public for an offline recipe.
  - Runtime: one stage, resident; no streaming or paging applies (1.68 GB float32). The registration reads
    `NFKModelLoadOptionPrecision` (`bfloat16` casts the float32 release as it loads; `checkpoint` keeps it)
    and `NFKModelLoadOptionQuantizationBits` (every linear layer whose input width is a multiple of the
    group size packs; the decoder's 120-wide first layer stays as loaded; a group size other than 32, 64,
    or 128 is refused before MLX's quantizer can abort the process); `familyProfiles["triposr"]` declares both. Against the float32 record on the released weights, the scene codes measure 0.99992145 at the bfloat16 cast and 0.99184 packed to 4 bits at group size 64; the float32 default is the one held to the reference. The release is a
    `.ckpt`, so the measurement reads no parameter count from it; the catalog's memory figures come from
    the download size and the measured load.
- `NFKMLXStableFast3D` (`@objc`) — Stable Fast 3D (`stabilityai/stable-fast-3d` at `f0c9a8ff`, Stability AI
  Community License, gated, 4.02 GB float32, 1,004M parameters), a single-forward reconstructor of a
  UV-textured object with a PBR material. `+register` under `stable-fast-3d`; `backendWithDirectoryURL:`
  reads the release directory, `backendWithWeightsURL:gridURL:` the two files, `backendWithWeightsURL:grid:`
  a grid already read (`NFKMLXTetrahedralGrid`, `+latticeWithDivisions:` for a test or an example), and
  `backendWithRepo:revision:cacheDirectoryURL:` downloads the checkpoint from the Hub and the grid into the
  cache's URL downloads. `network(weightsURL:configuration:)` is the public builder. The surface stages
  live in `NFKMLXStableFast3DGeometry.swift`.
  - The tetrahedral grid `160_tets.npz` (535,882 vertices, 2,971,452 tetrahedra; a jittered lattice from a
    tetrahedral mesher, stored in no regular order) is not in the weights repository: it is
    `load/tets/160_tets.npz` of the code repository at ff21fc4 (15,408,790 bytes, sha256
    1f4be37efc604d28d55a1a78c2aabefeeab7e63149f541aa45f9dd858ee35bb9). It cannot be regenerated, so the
    catalog lists it as a URL file beside the checkpoint. The archive is deflated; `NFKMLXZipArchive` inflates
    it and a small `.npy` reader takes the float64 vertices (read as float32, as the reference reads them)
    and the int64 indices.
  - `camera_embedder.linear` maps the release's fixed camera (the camera-to-world matrix at distance 1.6
    along +x looking back with +z up, flattened row-major, then the 40° pinhole's intrinsics normalized by
    the side) to the 768-wide embedding that modulates the tokenizer.
  - `image_tokenizer.model.*` is transformers' `Dinov2Model` layout of DINOv2-large with both LayerNorms of
    every layer followed by a modulation, `normN_modulation.linear2` (768 → 2048, SiLU of the embedding
    first, no first projection in the release's single-layer form): `x · (1 + scale) + shift`. LayerNorm eps
    1e-6, exact GELU, `layer_scaleN.lambda1`. The checkpoint stores each modulation twice (under
    `image_tokenizer.modulations.N` and under the layer); safetensors keeps one copy and records the alias in
    its metadata, and the loader reads the layer's. The mask token is dropped. The position embeddings
    (37 × 37 + 1, the 518-pixel grid) are resized at load the way the release's copied DINOv2 resizes them
    on every forward: bicubic with `scale_factor` (36.1 / 37), whose reciprocal is torch's source step, not
    `size=` (`resampleMatrix(from:to:scale:)`). The patch convolution reads 36 × 36 patches of the 512-pixel
    image and drops its last 8 pixels; all 1,297 tokens are the conditioning.
  - `tokenizer.embeddings` `[3, 1024, 96, 96]` is the triplane token bank, flattened plane-major into 27,648
    tokens. `backbone` is the `TwoStreamInterleaveTransformer`: the triplane tokens group-normalized (32
    groups, eps 1e-6) and projected; the latents are the 1,297 projected image tokens followed by the 1,792
    normalized and projected learned latents; four `TwoStreamBlock`s each fuse the triplane into the
    latents (`fuse_block_in`), run three `BasicBlock`s over the latents with cross-attention to the raw
    image tokens, and fuse the latents back into the triplane (`fuse_block_out`); `proj_out` and the
    residual. The release sets `norm_x_input: false`, so the attended stream is not normalized and has no
    `norm_x`. Every attention runs through MLX's fused kernel, because the triplane stream's 27,648 queries
    over 3,089 latents would hold a 5.5 GB score matrix at float32. The GEGLU feed-forward is TripoSR's.
  - `post_processor.upsample.{0,2,4,6}`: four 3 × 3 convolutions (ReLU between) to 640 channels and a
    pixel shuffle by 4 (output channel c at sub-position (i, j) is input channel 16c + 4i + j), three
    384 × 384 planes of 40 channels: the scene code.
  - `decoder.heads.{density,features,perturb_normal,vertex_offset}` are SiLU stacks from the 120 sampled
    features (2, 3, 3, and 2 hidden layers of 64). Density is `exp(x − 1)` (the release's `trunc_exp`, an
    exponential in the forward), the albedo a sigmoid, the perturbed normal normalized (eps 1e-7), the
    vertex offset linear. The planes are sampled as `query_triplane` samples them: positions over the
    radius 0.87 to (−1, 1) and `grid_sample` with `align_corners=True` (TripoSR samples with `False`).
  - `image_estimator`: OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`, plain GELU) reads the masked conditioning
    image after a bilinear resize to 224 without antialiasing and OpenAI's normalization; its projected
    class token feeds, per material, a shared three-layer ReLU stack and two branches whose outputs plus 1,
    through a softplus, are the concentrations of a beta distribution. The value is torch's `Beta.mode`
    (`(α − 1)⁺ / ((α − 1)⁺ + (β − 1)⁺)`, and the first one-hot where both lie below one). The checkpoint's
    text tower is dropped at load. `global_estimator` (two stride-2 3 × 3 convolutions over the three
    1024-channel planes stacked along the channels, a spatial max, a ReLU stack, `softplus(x + 1)`) gives
    the 24 spherical-Gaussian amplitudes the release returns beside the mesh and never uses.
  - The surface: the decoder on the grid's vertices scaled to the cube, the grid deformed by
    `tanh(offset) / 160`, marching tetrahedra at density 10 (`NFKMarchingTetrahedra`: one vertex a crossed
    edge in sorted edge order, the one-triangle tetrahedra first, the release's case table). The extractor
    winds the triangles inward; the release's export reverses them (`trimesh.invert`).
  - The unwrapper ports `uv_unwrapper`: the mesh aligned to its principal axes by `torch.pca_lowrank`
    (reseeded at 0, so its sketch is torch's seed-0 `randn(3, 2)`, held as a constant; two power iterations
    orthonormalized by LAPACK's QR and the projection's SVD by LAPACK's `gesdd`, resolved at run time from
    Accelerate's `sgeqrf_`, `sorgqr_`, and `sgesdd_`, the routines torch links, so the axes take torch's
    signs without a deprecated call); each face box-projected onto the cube face its averaged vertex
    normal points to most, each corner slot scaled by its own largest coordinate along the axis; each cube
    face's charts rotated to a common tangent direction and rescaled; overlapping charts in one slot moved
    twice to the next tier (the extension's coplanar Guigue–Devillers test in the first chart's own frame,
    the clipped polygon's area at least 1e-10, an identical chart skipped); and the three tiers packed into
    a 3 × 2 grid, a lower-third grid of sixths, and a cell a face. The extension's per-slot BVH is part of
    the result, not a search structure alone: a face's query reaches a chart only through node boxes its
    triangle-box test admits, and that test rejects some charts that touch the query only in a sliver
    along a shared vertex, of area near 1e-8, which the chart test alone counts as an overlap. A uniform
    grid in its place moved 12 of 19,480 faces the reference keeps (17 of 124,658 candidate pairs, each
    overlapping in one direction only and box-rejected in that direction; the reference's own
    `triangle_triangle_intersection`, called through its symbol, agrees with the port's on all 17). The
    port builds the extension's BVH (`NFKSF3DTree`, `NFKSF3DChartTree`) and traverses it as `BVH::Intersect`
    does.
  - The bake: `texture_baker`'s CPU rasterizer (texel `(r, c)` samples `(c / side, 1 − r / side)`, its
    corner, through the extension's own BVH: a child is entered when its box holds the point, left
    before right, and the first triangle whose barycentric test passes is taken, so a texel two
    triangles both claim, or one only a box excludes, follows the reference) and interpolator; the albedo and the perturbed
    normal decoded at each covered texel; the normal turned into the texel's tangent frame from the split
    mesh's per-face normals and tangents; `dilate_fill` for `side / 150` iterations; and 8-bit
    quantization with a dither, `floor(256x + d)`. The release draws the dither from NumPy's unseeded
    generator; the backend seeds a SplitMix64 from `NFKParameterSeed`. The release passes the flat texels
    as the normal map's dither mask, so only they are dithered there, and the port does the same.
  - The export follows the release's trimesh: the split mesh's vertices welded where positions agree to
    1e-8 and texture coordinates to 1e-4 (the first kept, in order), the winding reversed, and
    angle-weighted vertex normals in float64 (trimesh's sparse path; the oracle environment carries scipy
    for it). The release's export turns `(x, y, z) → (−y, z, −x)`; its camera looks from +x with +z up, as
    TripoSR's does, so the port turns `(x, y, z) → (y, z, x)`, which faces the picture toward +z as
    `NFKMesh` documents. The two exports differ by a half turn about y.
  - Preparation mirrors `run.py` and `prepare_image`: `resize_foreground` at 0.85 (the box's sides are
    its last index minus its first, the crop's corner and side truncated float64 values, transparent black
    outside the image); Pillow's default bicubic resize of the RGBA image to 512, which premultiplies
    (`MULDIV255`), resamples in 8 bits (`NFKMLXPILResample`, now four-channel), and unpremultiplies with a
    truncating division; the composite on 0.5 by `torch.lerp` (its two-branch form); and the model's
    antialiased resize, the identity at 512. An opaque image skips the framing and is stretched to the
    square, as `prepare_image` stretches it; the release's demo removes its background first, which the
    backend does not.
  - Request keys (`NFKMLXStableFast3DParameterKey`): `textureResolution` (1024), `threshold` (10),
    `foregroundRatio` (0.85), `textureFormat` (PNG; the release writes JPEG), `estimateIllumination`
    (off), `referenceArithmetic` (off), and `NFKParameterSeed`. The result holds `NFKOutputMesh` and, when asked,
    `NFKMLXStableFast3DOutputKey.illuminationAmplitudes`. The ratio is held as TripoSR's is.
  - The reference's two C++ extensions are built for the CPU with `-ffp-contract=off` in the `sf3d` oracle
    environment: Apple silicon's default build fuses multiply-adds (536 fused instructions in
    `uv_unwrapper`), which an x86 build and Swift's float arithmetic do not.
  - The release's downstream is chaotic: a scene code moved by 1.42e-6 relative noise changes 18 to 33
    atlas faces, because the unwrapper's chart overlaps and the atlas tiers flip on ulp-level changes.
    The GPU network cannot reproduce the release's mesh, so `referenceArithmetic` runs the network and its
    field decoder on the CPU in float32 as torch 2.14.1 runs them on Apple silicon
    (`NFKMLXStableFast3DReference.swift`). The checkpoint is mapped, not loaded. The reference is
    bit-identical at 1, 4, and 8 threads, so one order defines it. The kernels follow torch's:
    - `F.linear` is `addmm_impl_cpu_` onto Accelerate's legacy `sgemm_`. A contiguous input is
      `sgemm('T', 'N')` onto the bias with β = 1. A transposed view of a batch-of-one tensor (the
      group-normed triplane, the surface's sampled features) is `matmul`, then `add_`. A two-dimensional
      input takes `addmm` whatever its strides: the bake's features (`query_triplane(…)[0]`) do.
      `normalize_last_dims` sets the leading dimensions.
    - Accelerate's products with a dimension of one (the density head's last layer, the modulations'
      one-row `linear2`) read their matrix in an order that depends on its address modulo the 128-byte
      cache line; the output's address does not matter. torch's operands here all start on a line, so
      the port copies an operand that does not (Swift arrays and the mapped checkpoint's tensors need
      not).
    - Convolutions are `slow_conv2d`: `im2col` with rows `(channel, ki, kj)`, then `sgemm('N', 'N')`.
    - LayerNorm and GroupNorm use `RowwiseMoments`: four-lane Welford chunks of 16 with fused updates, a
      cascade by depth, and fused scalar merges. GroupNorm takes its rstd in float64.
    - Attention is `cpu_flash_attention`: query blocks of 256, 64, or 32 against key blocks of 512,
      `sgemm` for the scores and the values, and `exp_u20` (Arm's `expf`, Sleef's in a four-lane group
      past 87.3). The lane sums fold as `(l0 + l2) + (l1 + l3)`. The running sum updates with a fused
      multiply-add.
    - The vector math is Sleef's u10 `expf`, `tanhf`, `sinf`, and `cosf`, and torch's vector `erf`.
      `cpu_kernel_vec` runs eight-float groups in vector form and the tail through libm.
    - The position embeddings use the non-separable bicubic kernel, with clang's contractions.
    - Sampling is `grid_sample`'s vector bilinear kernel.
    The torch ops of the surface stages follow torch too, on either path:
    - `torch.cross` fuses its first product.
    - `F.normalize` accumulates the squares with fused multiply-adds.
    - A three-wide `sum(-1)` adds in order. `torch.dot` adds `(p0 + p2) + p1`.
    - The expected-tangent field's `F.normalize(x, -1)` is the p = −1 norm through libm's `powf`, which is
      not the reciprocal for 2% of values.
    - `einsum` rotations are single `sgemm` calls. An explicit multiply-add chain differs in one value.
    - The small tangent-frame `bmm` is a fused chain.
    - The deformation's `tanh` is Sleef's.
    Each kernel was verified bit for bit against torch, and
    `testTheReferenceKernelsReproduceTorchBitForBit` holds digests of torch's results.
  - Parity: measured against the release at f0c9a8ff and its repository at ff21fc4 (`run_reference.py sf3d
    --plate subject --size 512`, the `sf3d` oracle environment), on the released weights (`NFKMLXStableFast3DTests`,
    2026-10-29). The reference arithmetic matches every seam with 0 mismatches: the conditioning and its mask,
    the camera embedding, the position embeddings, the image tokens (1,297 × 1024), the triplane tokens
    (27,648 × 1024), the scene code (3 × 40 × 384 × 384), the density and vertex offset at the 535,882 grid
    vertices, and the albedo and perturbed normal at the 284,404 baked texels. From the photo, its mesh is
    the release's: 10,589 vertices, equal faces, positions 0 apart, vertex normals at cosine 1.0, and both
    textures within one dithered level on every channel. The surface and texture stages fed the reference's
    own inputs match bit for bit, from the alignment and the box, rotated, and placed UVs through every
    normal and tangent, the raster, the bake, the padding, and the export. The GPU path holds the image
    tokens at 0.99999999999366, the triplane tokens 0.99999999999797, the scene code 0.99999999999900, the
    grid density 0.99999999999983, the albedo 0.99999999999982, the roughness within 6.64e-6, and the
    metalness exactly; its mesh is not the release's, because the downstream is chaotic. The ladder against
    the same record: scene codes 0.99999851 at the bfloat16 cast, 0.99908074 at 4 bits.
  - **Customization: untrainable here.** The repository publishes inference code only; the paper's
    staged objective (rendering, material, and illumination losses through a differentiable rasterizer)
    has no training script to measure against. The network builder stays public.
  - Runtime: one stage, resident (4.02 GB float32); no streaming or paging applies. The registration reads
    `NFKModelLoadOptionPrecision` and `NFKModelLoadOptionQuantizationBits` as TripoSR's does;
    `familyProfiles["stable-fast-3d"]` declares both. The remeshers the release offers (`triangle` through
    gpytoolbox, `quad` through pynanoinstantmeshes, both off by default) are third-party libraries the
    backend does not carry.
- `NFKMLXSPAR3D` (`@objc`) — SPAR3D, Stable Point-Aware 3D (`stabilityai/stable-point-aware-3d` at `5699918c`,
  Stability AI Community License, gated, 7.33 GB: float32 apart from Alpha-CLIP's float16 tensors, which load
  at float32), a reconstructor of a UV-textured object with a PBR material from one image through a colored
  point cloud a diffusion model samples first. `+register` under `spar3d`; `backendWithDirectoryURL:`,
  `backendWithWeightsURL:gridURL:`, `backendWithWeightsURL:grid:`, and the download factory
  `backendWithRepo:revision:cacheDirectoryURL:` with its `completionHandler:` peer, as Stable Fast 3D's.
  `pointDiffusionNetwork`, `reconstructionNetwork`, and `estimatorNetwork(weightsURL:configuration:…)` are
  the public builders of the three stages. The code lives in `NFKMLXSPAR3D.swift` (the networks),
  `NFKMLXSPAR3DSampling.swift` (the schedule, the sampler, and the encodings), and
  `NFKMLXSPAR3DBackend.swift`; the surface, the unwrap, and the bake are Stable Fast 3D's.
  - The grid is Stable Fast 3D's `160_tets.npz`, byte for byte, served from the SPAR3D code repository at
    fdc311b.
  - Framing: `resize_foreground` scales the foreground box's longer side by 1.3 (SPAR3D multiplies where
    Stable Fast 3D takes a share), then Stable Fast 3D's Pillow resize, composite, and antialiased resize.
    The camera is the release's: field of view 0.591627 rad at distance 2.2.
  - The point diffusion stage (`pdiff_*`): its own camera embedder and modulated DINOv2-large give
    1,297 condition tokens; `pdiff_backbone` is the `PointEDenoiser`, which divides the points by their
    unbiased per-sample standard deviation, embeds the condition tokens with a LayerNorm and a projection,
    and runs Point-E's `PointDiffusionTransformer` (width 1024, 24 blocks, 16 heads, the fused `c_qkv` laid
    out head by head) with the time token and the condition tokens ahead of the 512 point tokens.
  - The sampler: 1,024 training steps under the sigmoid schedule (start −3, end 3, τ 0.6, clipped at 1e-9,
    betas at most 0.999), respaced to 32 DDIM steps (0, 32, …, 992) with η 0, epsilon prediction, and
    classifier-free guidance at 3 against zeroed condition tokens in one doubled batch. Each step's clean
    estimate is clamped to ±9 · 0.67 on every channel and then to ±4.5 on the colors, and the noise is
    recomputed from it. The schedule is built in float64 and its coefficients enter the float32 step as
    float32 values. The last clean estimate, unscaled by the channel scales 9 and biases (0, 0, 0, −4.5,
    −4.5, −4.5), has its box normalized (`normalize_pc_bbox`) and conditions the reconstruction.
  - The reconstruction stage: Stable Fast 3D's network with `point_embedder`, a `TransformerPointTokenizer`
    (12 blocks of 16 heads × 32, a per-point GroupNorm of 32 groups, the GEGLU feed-forward) whose 512
    tokens follow the 1,297 image tokens as the backbone's cross tokens. Density threshold 9.5. The density
    head carries no output bias (`densityBias` 0), where Stable Fast 3D's adds −1 before the exponential;
    with SF3D's bias the release's densities stay below the threshold and the surface is empty. The
    remaining islands pack at 0.25 and 0.125 without clipping (`NFKSF3DRemainingIslands.spar3D`).
  - Materials: Alpha-CLIP ViT-L/14@336px over the conditioning image and its mask, both resized bilinearly
    to 336, the image multiplied by the resized mask and normalized as OpenAI's, the mask as
    `(a − 0.5) / 0.26`, through a second patch convolution added to the first. Its projected class token
    feeds Stable Fast 3D's beta heads: roughness at the distribution's mean, metalness at its mode (1 where
    both concentrations lie below one).
  - Illumination: the RENI++ latent code estimator over the triplane tokens (two stride-2 convolutions, a
    mean over the plane), its rotation from the 6D form times the release's output rotation
    `[[0, −1, 0], [0, 0, 1], [−1, 0, 0]]`, and the SO(2)-equivariant RENI++ field (vector-neuron invariants,
    two NeRF frequencies, six attention layers each reading one conditioning token) at the 64 × 128 grid's
    centers, scaled by the exponential of the log scale. The backend returns it as a float `CGImage`, 128 by
    64, in extended linear sRGB.
  - Points: the result's `NFKOutputPointCloud` holds the 512 conditioning points in the mesh's frame
    `(x, y, z) → (y, z, x)`, with colors. A cloud under `NFKInputPointCloud` takes the sample's place, the
    release's edit path; it carries colors, and the backend turns it back to the reference's frame.
  - Request keys: Stable Fast 3D's `textureResolution` (1024), `threshold` (9.5), `foregroundRatio` (1.3,
    the crop's side as a multiple of the object's longer side, 1…4; a ratio above 1.3 that frames the
    object in a square past 8192 pixels is refused), `textureFormat` (PNG), `estimateIllumination` (off),
    with `NFKParameterGuidanceScale` (3, 0…100) and `NFKParameterSeed` (the noise, 0). A value outside its
    range, or of another type, is refused before the run. `referenceArithmetic` is Stable Fast 3D's alone.
  - Parity: measured against the release at 5699918c and its repository at fdc311b (`run_reference.py
    spar3d --plate subject --size 512`, the `spar3d` oracle environment) on the released weights
    (`NFKMLXSPAR3DTests`), each seam held to a float64 floor from `spar3d_floor_pdiff`, `spar3d_floor_chain`,
    `spar3d_floor_main`, and `spar3d_floor_estimators`. The estimators' seams are held to the farthest of their
    reruns in fixed summation orders (`spar3d_floor_orders`, IK_PARITY_SPAR3D_FLOOR_ESTIMATORS_ORDERS): a
    single number's one float32 run can land near the float64 result by chance, which makes twice its own
    distance too tight a bar. The decoder's density and vertex offset on the grid are held to the float64
    floor from the record's scene codes, and the extractor draws the reference's triangles in its order from
    the record's grid values. The record stores the float64 schedule as int64 bit patterns, which MLX's
    safetensors reader takes where it refuses F64. Measured 2026-12-29 (each figure a distance from the float64 result as a
    multiple of the reference's own, rounded up): the point-diffusion denoiser's calls 0.888 (`steps.out`), the
    guided chain's samples 0.700 and `pc_cond` 0.195, the image tokens 0.858, the point tokens 0.813, the
    triplane tokens 1.036, the scene codes 1.125 (cosine 0.999999999998), the grid density 1.018 and vertex
    offsets 0.993. Every estimator seam lies within its farthest summation-order rerun: `roughness.beta` 0.59,
    `reni.scale` 0.48, and `reni.pooled` 0.45 of it, `clip.features` 0.76. The extractor draws the reference's
    20,980 triangles in its order from the record's grid values, and the backend run from the record's points
    returns the release's 20,980 faces. The conditioning image lies within 5.97e-08 of the record, the mask
    exactly; the schedule tables match to the bit. The ladder holds the scene codes at bfloat16 to 0.99998 and
    at 4 bits to 0.99970 in cosine.
  - **Customization: untrainable here.** The repository publishes inference code only; the paper's point
    diffusion and reconstruction objectives have no training script to measure against. The network
    builders stay public.
  - Runtime: three stages (the point diffusion model, the reconstruction network, the estimators) that
    `NFKModelLoadOptionResidency` holds together or stages one at a time. A resident release loads all three
    when the backend is built, so a misfit surfaces there and the first run pays no load. The precision ladder (float32,
    the default, with Alpha-CLIP's float16 tower widened; bfloat16; `checkpoint` loads as float32 does) and runtime
    weight quantization at 2 to 8 bits. Each stage holds a few gigabytes
    at float32, so streaming applies to none of them. The three stages share one file, which `measure.py`
    splits by tensor name (`TENSOR_DIRECTORIES`) into a directory per stage, the prefix lists the loader reads;
    Alpha-CLIP's text tower and the five tensors `droppedKey` names count in none. The grid is a directory of its
    own (`FILE_DIRECTORIES`), held with the reconstruction stage at its stored bytes. At float32 the point
    diffusion model holds 2,767,022,104 bytes, the reconstruction network 3,545,108,008 and the grid 15,408,790,
    and the estimators 1,298,659,504, 7,610,789,616 in all. The loader holds 7,610,358,832 bytes after a
    resident load (measured 2026-12-29); the 0.4 MB between them is the two DINOv2 position embeddings resized
    to the conditioning grid.
- `NFKMLXTrellisFactory` (`@objc`) — TRELLIS (Microsoft, MIT), a generator of a 3D object in two rectified-flow
  stages, returned as a vertex-colored mesh and as 3D Gaussians. Four releases: `microsoft/TRELLIS-image-large` at
  `25e0d31f` (image in, conditioned on DINOv2 ViT-L/14 with four registers, `dinov2_vitl14_reg4_pretrain.pth`
  from Meta's server, Apache-2.0) and `microsoft/TRELLIS-text-base` / `-large` / `-xlarge` at `f8e8cf00` /
  `4aad9f4a` / `e0b00432` (prompt in, conditioned on the last hidden states of `openai/clip-vit-large-patch14`
  at `32bd6428`, read by the Stable Diffusion text tower and tokenizer; their `pipeline.json` names the image
  release's decoders). `+register` under `trellis-image-large`, `trellis-text-base`, `trellis-text-large`, and
  `trellis-text-xlarge`. The factories: `backendWithDirectoryURL:encoderWeightsURL:residency:error:`,
  `backendWithVariant:directoryURL:imageReleaseDirectoryURL:textEncoderDirectoryURL:residency:error:`,
  `backendWithDirectoryURL:encoderWeightsURL:structureFlowWeightsURL:latentFlowWeightsURL:residency:error:` (a
  fine-tune's flows in place of the release's), and the download `backendWithVariant:revision:cacheDirectoryURL:residency:`
  with its `completionHandler:` peer. `NFKMLXTrellisPipeline` is the Swift surface (`image(…)`, `text(…)`,
  `random(configuration:)`, the per-stage calls). `NFKMLXTrellisRelease` reads `pipeline.json` and every flow's
  JSON and refuses a positional mode, patch, shared modulation, width split, sampler, or conditioner the port
  does not read; the release geometry comes from those files (`NFKMLXTrellisConfiguration.textBase` and the other
  presets state it). Inputs `NFKInputImage` or `NFKInputPrompt`; outputs `NFKOutputMesh` and
  `NFKOutputGaussianSplats`; parameters `NFKMLXTrellisParameterKey` (steps and guidance per stage, `.outputs`) and
  `NFKParameterSeed` (42, the release's `run` default). The sources: `NFKMLXTrellis.swift` (configuration,
  encoder, structure flow and decoder), `NFKMLXTrellisSparse.swift` (voxel grid, sparse convolution, latent flow,
  decoders), `NFKMLXTrellisMesh.swift` (FlexiCubes), `NFKMLXTrellisPipeline.swift`, `NFKMLXTrellisBackend.swift`,
  and `NFKMLXTrellisTraining.swift`.
  - Image preparation (`preprocess_image`): the alpha's box over alpha > 0.8 · 255, centered, its longer side
    times 1.2 truncated, cropped with PIL's half-to-even rounding of a fractional box (outside the image reads
    transparent black), resized to 518 by Pillow's Lanczos over premultiplied `RGBa` and back
    (`NFKMLXPillowLanczos.resizeRGBA`: MULDIV255 premultiplication, truncating unpremultiplication with alpha 0
    and 255 passing through), then each color times its alpha, truncated to 8 bits. The release runs `rembg`
    on an opaque image; the backend uses an opaque image whole.
  - DINOv2: the hub model's layout (`patch_embed.proj`, `blocks.N.{norm1, attn.qkv, attn.proj, ls1, norm2,
    mlp.fc1, mlp.fc2, ls2}`); class token plus the 37 × 37 position grid, the four registers inserted after the
    class token without positions; the condition is the last block's tokens (`x_prenorm`) normalized without an
    affine transform: 1,374 × 1024. The `.pth` stores each tensor through `torch._tensor._rebuild_from_type_v2`
    with a `_has_been_cloned` attribute, which the native reader reads as the plain tensor.
  - Stage 1: `SparseStructureFlowModel` over the dense 16³ × 8 latent, one token per voxel (patch 1), absolute
    sinusoidal positions (sines then cosines per axis, 170 frequencies an axis, zero-padded to 1024), and 24
    modulated cross blocks: adaLN shift, scale, and gate from SiLU of the timestep embedding (cosines then sines
    of t · 1000 over 128 frequencies), self-attention with per-head RMS-normalized queries and keys (unit
    length times γ · √64), an affine-normalized cross-attention to the condition, tanh-approximated GELU.
    `SparseStructureDecoder`: Conv3d with channel LayerNorm residual blocks at 512, 128, and 32 channels and a
    3D pixel shuffle between them (output voxel (2x + a, 2y + b, 2z + d) reads channel c · 8 + a · 4 + b · 2 +
    d), to 64³ logits; a voxel is occupied where its logit is positive, x-major.
  - Stage 2: `SLatFlowModel` on the occupied voxels: residual blocks with submanifold 3³ convolution at 128
    channels (256 and three blocks a side for text-xlarge), a halving to 32³ before the transformer and its
    reversal after, with skip connections. The convolution is one gather and matrix product over 27 taps
    (`NFKTrellisSparseConvolution`, one product per tap past 2²⁷ gathered elements); a tap reads the input at
    the output's coordinate plus (offset − 1), x-major, as spconv 2.3.8's `calc_subm_conv_indices` pairs them,
    and the weights are stored `[out, 3, 3, 3, in]`. The halving averages each parent's children the way
    torch's `scatter_reduce(..., "mean")` does over the zero-filled output, which counts the zero: sum / (n + 1).
  - Decoders, on the 64³ voxels: 12 swin blocks (window 8, shifted by 4 on odd blocks, windows grouped
    x-major after the shift; `NFKTrellisWindowPartition` pads each window and masks the padding), LayerNorm
    without an affine transform. The Gaussian decoder normalizes and projects to 32 Gaussians a voxel: offsets
    tanh(o + the stored `offset_perturbation`) · 0.5 · 1.5 / 64 around the voxel center, scales softplus(s +
    softplus⁻¹(0.004)) widened by 9e-4 in quadrature, rotations (0.1 · r + (1, 0, 0, 0)) normalized, opacities
    σ(o + logit 0.1). The mesh decoder subdivides twice (GroupNorm of 32 groups, SiLU, the voxel split into its
    eight children x-major, two convolutions, a 1³ convolution skip; 768 → 192 → 96 channels) and projects to
    101 channels a voxel at 256³: eight corner SDFs, eight deformations, 21 FlexiCubes weights, eight 6-channel
    colors.
  - FlexiCubes (`NFKTrellisFlexiCubes`, the CPU, float32): the corner attributes average over the voxels sharing
    a vertex (SDF + −1/256; a vertex no voxel touches reads outside), the vertices deform by
    (1 − 1e-8) / 512 · tanh, the weights β and α read 1 + 0.99 tanh and γ 0.005 + 0.99 σ (zero where no voxel
    covers the cube). The dual marching cubes table is derived at first use (`NFKTrellisDualCubes`): one dual
    vertex per surface patch, crossing edges joined on every face where they share it, an ambiguous face keeping
    its two inside corners apart, edges ascending in a group and groups ordered by the minority-sign corners
    they enclose. A case with one ambiguous face and one dual vertex takes its complement's grouping when the cube
    across that face is such a case too. The derivation reproduces the release's `dmc_table`, `num_vd_table`, and
    `check_table` for all 256 cases (counts and spot cases are in `testTheDerivedDualTableHasTheReleasesCaseCounts`).
    The extraction runs over the surface cubes alone in the reference's order: cubes x-major, dual vertices by
    ascending count then cube, edges merged and sorted, quads from edges shared by four surface cubes (the
    flipped ones first), each split along the larger γ product. Colors are σ of the decoder's, interpolated as
    the vertices are. The mesh turns from the decoders' z up to glTF's frame, (x, y, z) → (x, z, −y), as the
    release's GLB export turns it; the Gaussians take the same quarter turn, their rotations premultiplied by
    (√½, −√½, 0, 0). The export's simplification, hole filling, and texture baking need a Gaussian rasterizer
    (nvdiffrast); the backend returns the mesh's vertex colors instead.
    The extraction leaves a surface open where the reference does. On a 12³ grid of voxels whose corner SDFs are
    (√(x² + y² + z²) − 4) / 12 in float32 about the grid's center (the eight SDFs per voxel, zeros in the other 93
    channels), the release's `SparseFeatures2Mesh(res=12, use_color=True)`, run on the CPU with the oracle's
    `trellis_shims` (2026-11-11), gives 416 vertices and 828 faces, 2,304 of whose 2,394 directed edges meet their
    reverse. `testFlexiCubesClosesASphere` holds the port to those figures.
  - Sampler (`FlowEulerGuidanceIntervalSampler`): the timetable is numpy's `linspace(1, 0, steps + 1)` bent by
    3t / (1 + 2t) in double precision, the flow evaluated at float32 t · 1000, guidance (1 + s) · v − s · v₀ where
    t lies in the interval, x ← x − (t − t_next) · v. The noise comes from MLX's generator, so a seed does not
    reproduce torch's sample. The samplers take each step's timestep modulation in float64
    (`NFKTrellisTimestepEmbedder.wideModulation(at:linears:)`): the sinusoid, the timestep embedder, and every
    block's SiLU and modulation linear on the CPU stream, each part rounded once to float32 and shared by the
    step's two forwards. That vector reaches every token alike, so its float32 rounding moves the whole latent the
    same way each step, and the last steps (t below 0.4) amplify it: with the float32 path the text releases'
    structure sampling stood 4.68 (large) and 3.50 (xlarge) times its floor with every forward at its floor.
    Swapping in torch's own float32 sinusoid moved them non-monotonically (3.42 and
    1.65; base from 0.56 to 1.42). A single forward (`callAsFunction`, the latent flow's `velocity(…t:…)`) and
    training keep the float32 path, differentiable through every weight.
  - Oracle: `run_reference.py trellis` (the image release at 25 steps on the subject plate with an elliptical
    alpha: every seam above, four flow forwards of each stage plus the last, 8,640 voxels, 247,172 vertices,
    492,012 faces, 276,480 Gaussians), `trellis_text` (each text release through the structured latent on "A
    wooden chair with a red cushion"), and `trellis_objectives`, all in the `sf3d` environment. The release's code
    runs on the CPU at float32 (`use_fp16` forced off) with `Tools/reference-parity/trellis_shims`: spconv's
    `SubMConv3d` as the same gather product (equal to a dense `Conv3d` within 2.1e-14), flash-attn as torch SDPA
    per sequence, `kaolin.check_tensor` and `easydict`, and `rembg`, `open3d`, `plyfile`, `utils3d`, and `cv2` as
    stand-ins that raise when called. FlexiCubes and the mesh extractor take the CPU device.
  - Parity (float32 on the GPU against the reference's float32 CPU run, `NFKMLXTrellisTests`, 2026-11-11; the
    condition, the latent flow, and the samplers 2026-12-08, after the encoder's MLP took the exact GELU):
    the condition 0.99999999996602; the structure flow 0.99999999999984, …88, …87, and
    0.99999999999799 at its last forward; the occupancy logits 0.9999999999996767 with the 8,640 voxels identical;
    the latent flow 0.99999999999965, …954, …977, and 0.99999999999762; the Gaussian decoder's features
    0.999999999999205 and every field ≥ 0.9999999999743; the mesh decoder's 552,960 × 101 features
    0.9999999999937 in the reference's voxel order; the prepared image byte for byte (804,972 bytes); FlexiCubes on the reference's
    features the reference's mesh (247,172 vertices, identical faces, positions within 3.0e-8, colors exact); both samplers from the recorded noise over 25
    steps 0.99999999998579 (the structure, its 8,640 voxels identical) and 0.99999999999972 (the structured
    latent; 0.99999999999973 denormalized). Text: (run 5, 2026-11-11; the CLIP condition 0.99999999999843 and the empty prompt's 0.99999999999863 for all three, the tokens identical) text-base: structure flow 0.99999999999988, 0.99999999999989, and 0.99999999999860 at its last forward, latent flow 0.99999999999956, 0.99999999999957, 0.99999999999492, samplers over 25 steps 0.99999999998588 and 0.99999999999934; text-large: structure flow 0.99999999999988, 0.99999999999988, 0.99999999999769, latent flow 0.99999999999953, 0.99999999999955, 0.99999999999591, samplers 0.99999999987970 and 0.99999999999927; text-xlarge: structure flow 0.99999999999989, 0.99999999999989, 0.99999999999867, latent flow 0.99999999999970, 0.99999999999970, 0.99999999999828, samplers 0.99999999986941 and 0.99999999999959.
    Floors (run 11, 2026-11-18): each seam is held to twice the reference's own float32 spread from float64.
    `run_reference.py trellis_floor`, `trellis_floor_structure_sampling`, `trellis_floor_latent_sampling`, and
    `trellis_floor_mesh` rerun the release's code in float64 on each parity record's inputs (`_trellis_float64`
    widens the norms, the head norms, the sinusoids, and the sampler's time; spconv's gathers run in 65,536-row
    chunks) and record the float64 result as its float32 rounding plus the float32 residual, since the rounding
    alone often equals the float32 record. The floor is one minus the cosine of the float32 record against that
    result, taken as half the squared distance between the unit vectors: the plain form keeps about 1e-13 of
    float64 summation error over a million elements, more than `gaussian.get_xyz`'s floor of 8.7e-15. Port over
    floor, image: condition 0.67; structure flow 1.03, 1.03, 1.03, and 1.05 at its last forward; occupancy logits
    0.84; latent flow 0.57 to 0.79; Gaussian decoder features 1.10 and activated fields 1.08 to 1.12; mesh
    features 0.76; samplers 0.63 (structure, floor 1.6e-10) and 0.39 (latent, floor 2.1e-13). Text, base /
    large / xlarge: CLIP condition 0.32 and empty prompt 0.29; structure flow 0.99 to 1.02; latent flow 0.43 to
    1.00; structure sampling 0.37 / 1.43 / 1.00 (floors 7.9e-11 / 3.4e-11 / 1.7e-10); latent sampling 0.45 /
    0.49 / 0.66. The Gaussians' stored fields, which the floor records do not cover, keep 0.9999999999. Bytes,
    voxels, faces, and the FlexiCubes sphere's counts are held exactly.
  - **Customization: LoRA (or full), both flows.** `NFKMLXTrellisObjective` is the trainers' rectified flow:
    x_t = (1 − t) x₀ + (1e-5 + (1 − 1e-5) t) ε, the target (1 − 1e-5) ε − x₀, mean squared error, times σ of a
    normal draw around 1 (`logitNormal`, mean 1, std 1), the condition replaced by zeros with probability 0.1, AdamW
    at 1e-4 without decay, the gradient clipped to norm 1 (the release's adaptive clipper at its ceiling). The
    release's EMA is not kept. `NFKMLXTrellisTraining.fineTuneStructureFlow` trains from image–mesh pairs:
    `occupancy(of:resolution:)` voxelizes a mesh's surface in the release's normalized cube and
    `structureLatent(of:encoder:)` encodes it with `ss_enc_conv3d_16l8_fp16` to the posterior's mean, as
    `encode_ss_latent.py` does. `fineTuneLatentFlow` trains on structured latents the release's toolkit encodes
    offline from 150 rendered views of DINOv2 features. Both recipes recompute each transformer block in the
    backward pass (`recomputesBlocksInBackward` on either flow, on by default in the recipes): the block runs as
    a custom function (`NFKMLXCustomFunction.recomputed(_:_:)`) whose primals are its trainable arrays, its
    input, its six modulation parts, and the condition, and whose backward reruns it. Training attention on Metal
    runs MLX's unfused form forward and backward, which holds a `[16, 4096, 4096]` float32 score matrix (1.07 GB)
    per structure-flow block; the plain backward holds 2.14 GB more peak per block of the release's geometry, so
    the first LoRA step without recomputation reached 33.8 GB with 19 GB of swap before the watchdog stopped it
    (Hi3DGen's flow, the same geometry, 2026-11-20). Recomputation alone did not bound the step: two orderings
    in the custom function's backward do. Its rerun reads its primals through `depends` on the output cotangents,
    and the input cotangents it returns depend on its parameter gradients. Without the first, MLX reruns blocks
    ahead of their backward; without the second, it leaves the LoRA parameter gradients, side branches the
    cotangent chain never reads, until the chain ends, holding each block's backward intermediates for them. One
    LoRA step on 8 random blocks of the release's geometry (MLX peak, 2026-11-21):

    | Cotangent wait | Parameter gradients first | Peak |
    |---|---|---|
    | yes | yes | 6.032 GB |
    | yes | no | 9.882 GB |
    | no | yes | 18.226 GB |
    | no | no | 9.832 GB |

    With both, the step's peak grows 0.262 GB per block (6.03, 6.47, and 7.79 GB at 8, 12, and 24 random
    blocks), and one block's backward is about 5 GB, so attention in query blocks is not needed. Measured on a
    32 GB M1 Max (`testALoRAStepOnTheReleasedStructureFlowHoldsOneBlockAtATime`,
    `testALoRAStepOnTheReleasedLatentFlowHoldsOneBlockAtATime`, LMC legs): one LoRA step at the default rank 16
    on the released structure flow peaks within 7.8 GB of MLX memory (2.25 GB of it the flow), and one on the
    released latent flow over the objectives record's 17,111 voxels (2,467 tokens at the blocks' half
    resolution) within 5.7 GB. The latent flow's residual blocks hold their activations, and their sparse
    convolutions evaluate nothing mid-forward (`evaluatesEachOffset: false`, each offset's gather ordered by
    `depends` on the sum before it): an evaluation inside the gradient's trace kept every block's forward, and
    the first latent step outgrew 30 GB. On a tiny flow of either kind the loss and every gradient equal the
    plain backward's exactly, under `.all` and under LoRA
    (`testRecomputingTheStructureFlowsBlocksKeepsItsLossAndGradients`,
    `testRecomputingTheLatentFlowsBlocksKeepsItsLossAndGradients`; the latent test places its voxels four apart,
    so no voxel at either resolution has an occupied neighbor; on voxels two apart two plain backwards already
    differ by up to 4.47e-08, the half-resolution grid's scatter-add summing in a varying order, as
    `mlx-runtime-gotchas.md` records). The descent test trains a small flow. Measured against `trellis_objectives`: the structure encoder's mean 0.99999999999696 and log-variance 0.99999999999837; the dense loss 0.05751151 against the trainer's 0.057511486 and 0.062691584 against 0.06269159 (x_t and the target at cosine 1.0); the sparse loss 5.9853306 against 5.985331 and 1.4090514 against 1.4090514, over 17,111 voxels.
  - Runtime: five stages (conditioner, structure flow, structure decoder, latent flow, decoders) staged or held
    resident (`NFKMLXResidency`; the image release holds 6.86 GB at float32); the two flows quantize to 2–8 bits
    (`NFKModelLoadOptionQuantizationBits`). The release is published at float16 and runs it on CUDA; float16 and
    bfloat16 are not offered until a measured floor holds them. Streaming and paging do not apply: no stage
    exceeds a tier that holds the next. A build that stages verifies that each stage loads alone and names the
    one that does not; a packed flow counts at its packed size. A staged network is dropped before MLX's buffer
    cache is returned, and the return waits for the GPU, so another backend's run in flight keeps its buffers.
  - Requests: `NFKMLXTrellisParameterKey.outputs` takes an array of `NFKOutputMesh` and
    `NFKOutputGaussianSplats`, both when absent, and any other value is refused. An object whose longer side is
    below 3 pixels is refused: the reference's truncating crop gives it an empty box.
  - Files: a registration given a location reads the release there and asks the hub only for the parts that are
    not beside it (DINOv2's checkpoint for the image release; the decoders and CLIP for a text release).
- `NFKMLXHi3DGenFactory` (`@objc`) — Hi3DGen (Stable-X, MIT), a generator of a 3D object from one image through
  its normal map, returned as a vertex-colored mesh. The release is `Stable-X/trellis-normal-v0-1` at `fdfac1d0`:
  TRELLIS's structure decoder and mesh decoder, and two flows conditioned on a normal map
  (`ss_flow_normal_dit_L_16l8_fp16`, `slat_flow_normal_dit_L_64l8p2_fp16`). It carries no structure encoder and no
  Gaussian decoder. The code is Stable-X/Stable3DGen at `c29f668` (`Hi3DGenPipeline` and the app's `generate_3d`).
  Three more releases feed it: StableNormal-turbo (`Stable-X/yoso-normal-v1-8-1` at `4dd7d000`, Apache-2.0, the
  `NFKMLXStableNormal` entry in `mlx-models-diffusion.md`), DINOv2 ViT-L/14 with registers (TRELLIS's), and
  BiRefNet (`ZhengPeng7/BiRefNet`, MIT). `+register` under `hi3dgen`. The factories:
  `backendWithDirectoryURL:normalDirectoryURL:encoderWeightsURL:birefnetWeightsURL:residency:error:` and the
  download `backendWithRevision:cacheDirectoryURL:residency:error:` with its `completionHandler:` peer, which fetch
  all four. A registration given a location reads the release there, and DINOv2's checkpoint beside it when it
  is present. Input `NFKInputImage`; outputs `NFKOutputMesh` and the 1024² normal map under `NFKOutputImage`;
  parameters `NFKMLXTrellisParameterKey`'s steps and guidance and `NFKParameterSeed` (42). The sources:
  `NFKMLXHi3DGen.swift` (preparation, pipeline, backend, factory), `NFKMLXHi3DGenMesh.swift` (surface extraction),
  and TRELLIS's networks through `NFKMLXTrellisPipeline` with `NFKTrellisSurfaceExtraction.marchingCubes`.
  - Image preparation (`preprocess_image(resolution=1024)`): an opaque image longer than 1024 is resized to
    1024 with Pillow's Lanczos, and BiRefNet's mask becomes its alpha. The mask is Pillow's bilinear resize to
    1024², ImageNet normalization, the sigmoid truncated to 8 bits, Pillow's bicubic resize back, and the pixels
    above 128. The alpha's box over alpha > 0.8 · 255 widens by a fifth about its center (Python's truncating
    `int`), clamps to the image, and pads to a square with transparent black. Pillow's Lanczos over premultiplied
    RGBA resizes it to 1024², and each channel is multiplied by the alpha in float32 and truncated
    (`NFKHi3DGenImagePreparation`). `NFKMLXPillowLanczos` gains the bilinear and bicubic filters for the mask, and
    takes Pillow's pass order ("`NFKMLXPillowLanczos` and `NFKMLXPILResample`" in `mlx-companion.md`). An object
    whose longer side is below 3 pixels is refused, as for TRELLIS.
  - An image BiRefNet finds no foreground in runs whole at its own size, at most 1024 on its longer side, as the
    reference returns it. Its normal map has that size and goes to the condition's 518² resize unchanged. The
    returned map is that map resized to 1024² with Pillow's Lanczos, so `NFKOutputImage` is square for every
    input (`NFKMLXHi3DGenInputTests`).
  - Normals: StableNormal-turbo's predictor at `resolution=768, match_input_resolution=True`, its map resized
    back to 1024² with Pillow's Lanczos. The condition is that map resized to 518 with Pillow's Lanczos through
    TRELLIS's DINOv2 encoder.
  - Sampling: the app's settings, 50 structure steps and 6 latent steps at guidance 3, inside the release's
    guidance interval ([0.5, 1]) and rescale (3) (`NFKMLXTrellisSampling.hi3dgen`). The networks, the sampler,
    and the frame turn are TRELLIS's above; `gaussianDecoder` is nil and a Gaussian request throws.
  - Surface extraction (`NFKHi3DGenSurface` in `NFKMLXHi3DGenMesh.swift`, the CPU, float32) replaces FlexiCubes
    for the mesh decoder (`SparseFeatures2Mesh` with `EnhancedMarchingCubes`). The 101 channels are eight SDFs,
    eight deformations, 21 unread weights, and eight 6-channel colors. The mesh carries each vertex's
    color from those channels; the release's `to_trimesh` export writes positions and faces only, so the
    colors are an addition, measured against the reference extraction's vertex attributes, and the
    catalog names them as the decoder's.
  - Corners (`NFKHi3DGenCorners.averaged`): the SDF takes −1/256, and each grid point's attributes are the
    float32 sum over its voxels in voxel order divided by their count (`scatter_reduce` mean with
    `include_self=False`; TRELLIS counts the zero). The sweep runs one x plane at a time, merging the voxels at
    x − 1 and x by index, and emits each plane in (y, z) order, which is `torch.unique`'s order.
  - Marching cubes (`NFKHi3DGenMarchingCubes`) reproduces scikit-image 0.26's `marching_cubes(level=0,
    gradient_direction='ascent')` in order, probed as a black box (its source was not read). A value ≤ 0 is
    inside and exactly 0 reads −ε (double). An edge vertex is lower + v₀/(v₀ − v₁) in double, rounded to float32.
    A vertex inside a cube is the corners' mean weighted by 1/|v| in double. Cubes run x-major, vertices are
    numbered at first use, and edge vertices are shared. A face with diagonal corners of one sign joins its
    inside pair where the inside product exceeds the outside product (a tie keeps them apart). Only two
    families split on the interior, both decided on the slice where a·c − b·d is stationary: two isolated
    diagonal corners (along x) and two opposite ambiguous faces that both join (across them). For two inside
    corners the reference's test reads inverted (`interiorJoins`). The triangulations follow the reference's
    table, which no rule derives, so `Tools/reference-parity/generate_marching_cubes_table.py` records them
    from single cubes: 632 decided cases, 36 face combinations of case 13 unreachable, and 300 random grids
    identical in order. The table is clean room: the script runs the reference on single cubes as a black
    box and prints the triangles it returns, and no scikit-image source is read or copied. Every recorded triangulation meets the cube faces along the segments the face
    decisions give (`testTheTableCoversEveryCaseWithBoundariesFromTheFaceDecisions`).
  - Vertices move by the trilinear blend (x, then y, then z, torch's operation order) of g/256 − 0.5 +
    (1 − 1e-8)/512 · tanh(deformation) at ⌊p⌋ and its clamped neighbors, and the colors are σ of the same
    blend of the raw colors. A point the set lacks reads SDF 1, no deformation, and color 0. The triangles
    reverse.
  - Parity on `IK_PARITY_HI3DGEN` (1,579,008 voxels at 256³; CPU harness and the Swift path, 2026-11-20): the
    1,789,006 corners bit for bit; marching cubes 486,325 vertices bit for bit and 963,780 faces identical in
    order (the record holds 860,340 inside points, 636 cubes with ambiguous faces, and 19 with isolated
    diagonal corners); final faces identical, positions within 2⁻²⁴ (1,458,461 of 1,458,975 coordinates exact),
    colors within 2 ulp (95.9% exact). The residual is torch's vectorized tanh and exp against libm's: with
    torch's tanh the positions are exact, and torch's sigmoid of the port's blend is exact.
  - Memory: about 200 MB above the caller's 638 MB of features (measured with `phys_footprint`, release build):
    the corner attributes (72 MB), the per-plane maps, and the output. No 257³ grid is held.
  - Oracle: `run_reference.py hi3dgen` (the subject plate as RGB, so BiRefNet's path runs, at the app's settings
    and seed 1: every seam above, the normal stage's seams, four flow forwards of each stage plus the last,
    24,672 voxels, 1,579,008 voxels at 256³, 486,325 vertices, 963,780 faces) and `hi3dgen_floor_normal`, in the
    `hi3dgen` environment. The release's code runs on the CPU at float32 (`use_fp16` forced off) with TRELLIS's
    `trellis_shims`; the shim's sparse convolution gathers in 65,536-row chunks (`ROW_CHUNK`), which holds the
    256³ stage within this machine. The reference's `skimage.measure.marching_cubes` runs as released.
  - Parity of the pipeline (float32 on the GPU against the reference's float32 CPU run, `NFKMLXHi3DGenTests`,
    hi3dgen-run1, 2026-11-20; the condition, the latent flow, and the samplers 2026-12-08): BiRefNet's mask
    0 of 262,144 pixels apart; the prepared image byte for byte
    (4,194,304 bytes); the condition 0.99999999982; the structure flow 0.99999999999814 to 0.99999999999858 at
    its first four forwards and 0.99999999999324 at its last; the occupancy logits 0.99999999999967 with the
    24,672 voxels identical; the latent flow ≥ 0.99999999999961 at its first four forwards and 0.99999999999926
    at its last; both samplers from the recorded noise 0.99999999999865 (the structure, its 24,672 voxels
    identical) and 0.99999999999950 (the structured latent; 0.99999999999947 denormalized); the mesh decoder's
    1,579,008 × 101 features 0.99999999998712. The backend at 4 and 2 steps returns 166,731 vertices and 330,700
    faces. The bars sit at about three times each measured gap.
  - **Customization: LoRA (or full), both flows, through `NFKMLXTrellisTraining`.** Stable3DGen at `c29f668`
    publishes inference code only, so the objective is TRELLIS's trainers' rectified flow, measured in TRELLIS's
    `trellis_objectives` record. The release's structure and mesh decoders are byte-identical to
    TRELLIS-image-large's, so the two share both latent spaces, and TRELLIS-image-large's structure encoder
    (`ss_enc_conv3d_16l8_fp16`) encodes Hi3DGen's structure latents from a mesh
    (`NFKMLXTrellisTraining.structureLatent(of:encoder:)`). `NFKMLXHi3DGenPipeline.condition(rgba:width:height:)`
    gives an image's training condition: the preparation, StableNormal-turbo's map, Pillow's Lanczos to 518, and
    DINOv2. `fineTuneStructureFlow` trains the structure flow and `fineTuneLatentFlow` trains from structured
    latents the release's offline toolkit encodes, as for TRELLIS, each block recomputed in the backward pass.
    On a 32 GB M1 Max a LoRA step at the default rank 16 on the released structure flow peaks within
    7.8 GB of MLX memory, and one on the released latent flow over the record's 24,672 voxels
    (4,744 tokens at the blocks' half resolution) within 9.4 GB
    (`testALoRAStepOnTheReleasedLatentFlowHoldsOneBlockAtATime`). `.all` is the full fine-tune. A trained flow
    reloads through `NFKMLXHi3DGenPipeline(…flows:)` and
    `backendWithDirectoryURL:normalDirectoryURL:encoderWeightsURL:birefnetWeightsURL:structureFlowWeightsURL:latentFlowWeightsURL:residency:error:`
    (`testAStructureFlowFineTunedOnAnImagesConditionReloadsThroughThePipeline`: one LoRA step on the released
    flow from an image's condition through the public method and the record's structure latent, merged, saved,
    and reloaded with the velocity identical). `testExampleFineTuningHi3DGen` runs the documented sequence on the
    released flow: one LoRA step on a mesh's latent, merged, saved, and built into a backend through the
    fine-tuned-flows factory.
  - Runtime: seven stages (BiRefNet, StableNormal-turbo, the conditioner, two flows, two decoders) staged or held
    resident (`NFKMLXResidency`). The networks run at float32; the release is published at float16 for CUDA,
    and float16 and bfloat16 are not offered until a measured floor holds them. The factory takes no weight
    quantization. Streaming and paging are not offered, as for TRELLIS. The plan counts StableNormal-turbo
    (4.89 GiB at float32) and BiRefNet (0.83 GiB) with TRELLIS's stages (6.07 GiB), 11.79 GiB together, so
    `.automatic` holds them resident from a budget of about 15.8 GiB. Staged, StableNormal-turbo is the largest
    stage and needs a budget of about 8.9 GiB.

- `NFKMLXTripoSGFactory` (`@objc`) — TripoSG (VAST-AI, MIT) and TripoSG-scribble, generators of a 3D object from
  one image (or a scribble and a prompt) through a rectified flow over an unordered set of latent tokens, decoded
  by a point-query autoencoder into an occupancy field. The releases are `VAST-AI/TripoSG` at `2c1c516d`
  (float32, 7.95 GB) and `VAST-AI/TripoSG-scribble` at `e70b06ba` (float16, 4.71 GB, a CLIP text encoder beside
  DINOv2); the image release also reads BiRefNet (`ZhengPeng7/BiRefNet`, MIT) for an image without a usable
  alpha. `+register` under `triposg` and `triposg-scribble`. The factories:
  `backendWithDirectoryURL:birefnetWeightsURL:residency:error:`, `backendWithVariant:directoryURL:birefnetWeightsURL:residency:error:`
  and its `precision:quantizationBits:` and `adapterURLs:strengths:` forms, and the download
  `backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:` with its `completionHandler:` peer, which
  fetches the release and, for the image release, BiRefNet. Inputs `NFKInputImage` (and `NFKInputPrompt` for
  scribble); output `NFKOutputMesh`; parameters `NFKMLXTripoSGParameterKey` and `NFKParameterSeed` (42).
  `NFKMLXTripoSG.swift` holds the networks; `NFKMLXTripoSGPipeline.swift` the stages, `NFKMLXTripoSGBackend.swift`
  the backend and factories, `NFKMLXTripoSGPreparation.swift` the image preparation,
  `NFKMLXTripoSGExtraction.swift` the surface extraction, and `NFKMLXTripoSGTraining.swift` the customization.
  - Universal runner: the loader lists no `modelTypes`. The releases are a diffusers layout with no
    `model_type`, and `NFKMLXTripoSGRelease` refuses a field of the pipeline, transformer, autoencoder, or
    scheduler configuration that it does not read (`model-resolver.md`).
  - Runtime: four stages (BiRefNet or CLIP's text tower, DINOv2, the transformer, the decoder) held resident or
    staged (`NFKMLXResidency`). `.streamed` holds the transformer's first blocks that fit and reads the others
    from the release on every pass, in pass order; `.paged` stages, since the transformer routes no experts.
    The transformer's linear layers pack to 2, 3, 4, 5, 6, or 8 bits at group size 32, 64, or 128
    (`NFKModelLoadOptionQuantizationBits`, `NFKModelLoadOptionQuantizationGroupSize`); a packed transformer, or
    one holding adapters, holds every block, so a streamed load of it is refused. The factories and the
    registration also load at bfloat16 and float16; the catalog offers float32 alone
    (`familyProfiles["triposg"]`) until a parity check holds the half precisions. A key-value cache, a draft
    model, and streamed partial results do not apply: the transformer denoises a fixed set and the mesh exists
    only after extraction.
  - Parity (float32 on the GPU against the reference's float32 CPU run, `NFKMLXTripoSGTests`,
    `NFKMLXTripoSGPreparationTests`, `NFKMLXTripoSGExtractionTests`, 2026-12-03 and 2026-12-04): every seam is
    held to twice the reference's own float32 distance from float64 (`IK_PARITY_TRIPOSG_FLOOR`), and the point
    embedding, whose floor is float32 rounding itself, to 2 float32 steps of float64 with a root mean square of
    0.5. The image path: the prepared image byte for byte on all three preparation paths; DINOv2's condition
    0.99999999986946; the sampler's final latents after 50 steps at guidance 7 0.99987171986618, 1.90 times the
    floor, the widest seam; the autoencoder's keys and values 1.77 times; the point embedding within 0.83 steps
    (root mean square 0.28). The scribble path's 16-step latents 0.99999999974124, 0.23 times. On the reference's
    occupancy band both extractions reproduce its mesh: dual marching cubes FlexiCubes' 369,760 vertices bit for
    bit with identical faces, the hierarchical extraction 381,594 vertices bit for bit with its 763,184 faces in
    order. `model-parity.md` lists every seam.
  - **Customization: LoRA, the objective assembled from MIDI-3D's published pieces.** TripoSG's repository at
    `fc5c401` publishes inference code only. MIDI-3D (`VAST-AI-Research/MIDI-3D` at `b6ec9f6`, Apache-2.0) trains
    the same transformer, and its `midi/systems/system_midi.py` `training_step` reads `# coming soon!`. Its
    configuration and scheduler publish the pieces, which `NFKMLXTripoSGObjective` composes:
    - the noise level σ = sigmoid(n) for a standard normal n (`compute_density_for_timestep_sampling` with
      `logit_normal_dist`, a `LogisticNormal(0, 1)` draw's first component; the normal's mean is 0, where TRELLIS's is 1);
    - t = 1000 σ for the transformer and σ read back as t / 1000, both in float32 (`_sigma_to_t`, `_t_to_sigma`),
      computed on the host so the round trip rounds as torch's does;
    - x_σ = (1 − σ) x₀ + σ ε (`scale_noise`) and the target x₀ − ε, the velocity the scheduler's step
      `x + (σᵢ − σᵢ₊₁) v` integrates toward σ = 0;
    - the weight 1 (`compute_loss_weighting`'s fallback for `logit_normal_dist`) on the float32 squared error,
      averaged over each sample's elements and then over the batch;
    - the condition dropped to zeros with probability 0.1 (`image_drop_prob`); the zeros are the
      unconditional input MIDI-3D's pipeline pairs with in guidance (`zeros_like` of the image embeddings);
    - AdamW (`configs/test/3dfront.yaml`) at 5e-5, betas 0.9 and 0.999, weight decay 0.01, under `ConstantLR`
      at factor 1, and `gradient_clip_val` 1.0 on the global norm.

    What MIDI-3D leaves unpublished is a choice the entry states: a continuous t rather than an index into the
    1,000-step table; the zero condition as the dropout's form; the posterior's sample (`inference_vae.py`'s
    `.sample()`) as the training latent, with the mean offered (`NFKMLXTripoSGLatentDraw.mean`); and the LoRA
    targets. MIDI-3D trains under `bf16-mixed`; the recipe runs in the type the transformer loads at, float32
    for the release. `run_reference.py triposg_objective` checks the composition three ways on the `triposg`
    record's final latent and condition: each published function on identical tensors; the released
    transformer's loss against x₀ − ε beside a control against ε − x₀ at the record's two levels and at σ 0.25,
    0.5, and 0.75 (and on the encoded demo surface where `IK_PARITY_TRIPOSG_VAE` resolves); and PEFT LoRA
    (rank 4, alpha 4, A and B seeded nonzero) gradients at blocks 0, 10, and 20, with `proj_out.weight` and
    `blocks.20.ff.net.2.weight` as the full fine-tune's representatives, the clipped norm, and one AdamW step
    (`testTheObjectiveMatchesTheRecord`, key `IK_PARITY_TRIPOSG_OBJECTIVE`). Placing the record's 168 LoRA
    pairs checks that the port's targets equal PEFT's.

    The objective's bar is a signed-rank test over every compared seam, 190 of them: the losses and controls,
    the adapted velocities, the LoRA and full fine-tune gradients, the clipped norm, and the step's parameters.
    The reference's floor comes from 27 reruns of its float32 pass with the summation order fixed
    (`run_reference.py triposg_floor_orders`): 17 fix the linears', attention's, and norms' orders in the
    forward and the backward (`IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_ORDERS`), and 10 fix the linears' alone beside
    torch's attention and norms (`IK_TRIPOSG_ORDERS=linears`, `IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_LINEAR_ORDERS`).
    On each seam the test takes the share of reruns nearer float64 than the port, less the share nearer than
    torch's own run, and `NFKMLXTripoSGRanks` holds Wilcoxon's z over the seams at 2 or less (midranks,
    tie-corrected variance; `testTheRankTestIsWilcoxonsSignedRankWithTies` checks it against scipy 1.18.1). The
    port measures z 1.94 (2026-12-08): 151 seams differ from the record and the port is farther on 98. A bar of
    twice each seam's floor failed on gradients summed over tokens (up to 3.85 times on block 20's
    `to_k.lora_A`), and per-seam floors from the reruns failed narrowly. The cause is the float32 rounding of
    MLX's matrix products in the linears: computing every linear in float64 brought block 20 to 0.68 to 1.79
    times, and summing the training products in 64-term chunks (`NFKMLXChunkedProducts.isEnabled`, off by
    default for its memory) gives z −7.19. Three oracle records stay in the manifest for localizing a future miss and are read by no test:
    `triposg_floor_chain` (every block output and arriving gradient), `triposg_floor_inner` (block 20's
    steps), and `triposg_floor_block` (block 20 alone on torch's float32 inputs).
  - The freezing policy (`NFKMLXTripoSGTrainable`):
    - `.attentionLoRA(rank:alpha:)`, the default at rank 16 → detours on `to_q`, `to_k`, `to_v`, and
      `to_out.0` of every self-attention and cross-attention (and scribble's second cross-attention), the names
      diffusers gives them and the targets the record trains;
    - `.attentionAndFeedForwardLoRA(rank:alpha:)` → also `ff.net.0.proj` and `ff.net.2`;
    - `.all` → every transformer weight, offline: at float32 the weights, their gradients, and AdamW's two
      moments hold 4 × 5.76 GB before any activation, past a 32 GB machine's 18.48 GB working set, as for
      TRELLIS's full fine-tune;
    - DINOv2 stays frozen, so each image's condition is computed once before training;
    - the autoencoder is untrainable here: no VAE objective, training code, or data pipeline is published, and
      MIDI-3D freezes it (`vae.requires_grad_(False)`). A detour over a bfloat16 base returns the base's type, as
      PEFT casts an adapter's sum back.
  - The data path from a consumer's mesh, after MIDI-3D's loader (`midi/data/multi_object.py`) and the release's
    `_sample_features` and `_encode`:
    - `NFKMLXTripoSGTraining.surface(of:count:seed:)` samples 20,480 points (`num_surface_samples_per_object`)
      over the triangles by area, each a uniform point on its triangle with the triangle's unit normal, as
      `trimesh.sample.sample_surface` with face normals does. The loader samples 500,000 and keeps 20,480
      without replacement, which draws from the same distribution. The mesh lies in the decoder's frame,
      glTF's, inside the ±1 cube; the loader normalizes nothing.
    - `NFKMLXTripoSGSurfaceEncoder.latent(of:draw:seed:)` draws 8,192 candidates (with replacement only where the
      surface holds fewer), keeps 2,048 by farthest-point sampling from the first candidate
      (`NFKTripoSGFarthestPoints`, `torch_cluster.fps` at evaluation), and encodes them over every surface point.
      A uniform first candidate is the distribution of the release's random start in training mode. The encoder's
      cross-attention runs over blocks of queries holding about 256 MB of scores, so the demo's 204,800 points
      encode without the 13.4 GB score matrix one pass would hold (`testTheSurfaceEncoderMatchesTheRecord` against `triposg_vae`'s
      `quant` and `posterior.*`).
    - `NFKMLXTripoSGPipeline.trainingConditions(images:prompts:)` prepares each image as the release does and
      loads BiRefNet, DINOv2, and scribble's CLIP once for the set.
  - The recipe, `NFKMLXTripoSGTraining.fineTune`, runs its freezing, optimizer, and schedule through
    `NFKMLXFineTune.run`, one example a step. Each block runs as a custom function whose primals are its trainable
    arrays, its input, and its skip, recomputed in the backward pass (`recomputesBlocksInBackward`, MIDI-3D's
    `gradient_checkpointing`); the conditions enter as constants. The 2,049-token self-attention and the
    cross-attention attend in blocks of 512 queries at float32 (`NFKMLXBlockedAttention`). The loss and the
    gradients equal the plain backward's (`testRecomputingTheBlocksKeepsTheLossAndGradients`,
    `testTheBlockedAttentionGivesTheFullAttentionsLossAndGradients`).
  - The round trip: `saveAdapters(of:to:baseModel:)` writes diffusers' layout (`transformer.<module>.lora_A.weight`, the
    rank and alpha in `lora_adapter_metadata`). `NFKMLXTripoSGLoadOptions.adapters`, the registry's
    `NFKModelLoadOptionAdapters`, and
    `backendWithVariant:directoryURL:birefnetWeightsURL:residency:adapterURLs:strengths:error:` hold the file
    beside the released transformer through `NFKMLXDiTAdapters`, at strengths `NFKParameterAdapterStrengths`
    sets per request. A transformer holding adapters holds every block, so a streamed residency is refused. A
    merged transformer saved with `NFKMLXWeights.save` reloads through `network(weightsURL:configuration:)`.
    `NFKMLXTripoSGFineTuning` (`fineTuneWithDirectoryURL:birefnetWeightsURL:meshes:images:prompts:options:adapterURL:error:`)
    runs the conditions, the latents, and the training in turn from Objective-C, with its settings on
    `NFKMLXTripoSGFineTuneOptions`.
  - Residency for training, one LoRA step at rank 16 on 2,048 latent tokens, MLX's peak as
    `testALoRAStepOnTheReleasedTransformerHoldsOneBlockAtATime` and
    `testHalfPrecisionAndEightBitBasesTrainWithinTheSixteenGigabyteTier` measure it (2026-11-28); the 4-bit row
    is a prediction:

    | Base | Weights | Peak | Tiers |
    | --- | --- | --- | --- |
    | float32 | 5.76 GB | 7.97 GB | 32 GB and 24 GB |
    | bfloat16 | 2.88 GB | 4.63 GB | 16 GB |
    | 8-bit, group 64 (QLoRA) | 1.62 GB | 3.90 GB | 16 GB |
    | 4-bit (QLoRA) | about 0.81 GB | about 2.4 GB | not offered at 8 GB: the peak sits at the tier's 2.43 GB |

    The peak beside the weights: the 21 block inputs (0.35 GB at float32), the ten held skips, one block's
    backward with its blocked attention (about 1 GB), and the adapters with their AdamW moments (0.12 GB at
    rank 16). Preparing the data runs before the transformer loads and stays below it: DINOv2 about 1.3 GB,
    the encoder about 0.4 GB over 20,480 points.
- `NFKMLXMIDI3DFactory` (`@objc`) — MIDI-3D (VAST-AI, Apache-2.0), a generator of a scene's objects from one
  photograph and its segmentation, built on TripoSG's transformer and autoencoder. The release is
  `VAST-AI/MIDI-3D` at `194c4af7` (bfloat16, read at float32; 5.07 GB as loaded); the reference is
  `VAST-AI-Research/MIDI-3D` at `b6ec9f6` (`scripts/inference_midi.py`). `+register` under `midi-3d`. The
  factories: `backendWithDirectoryURL:residency:error:` and its `precision:quantizationBits:` and
  `adapterURLs:strengths:` forms, and the download `backendWithRepo:revision:cacheDirectoryURL:residency:error:`
  with its `completionHandler:` peer. Inputs `NFKInputImage` and `NFKInputMask` (a label map; each nonzero label
  is one object, in ascending order), or phrases under `NFKInputPrompt` when `segmentation` holds an
  `NFKMLXGroundedSegmentation` (`backendWithDirectoryURL:residency:segmentation:error:`), whose palette label
  map stands in for the mask as MIDI-3D's `grounding_sam.py` builds it; outputs `NFKOutputMeshes` (one `NFKMesh` per object, in the scene's frame)
  and `NFKOutputMesh` (their merge); parameters `NFKMLXMIDI3DParameterKey` (steps 50, guidance 7, octree depth 8,
  the script's `--do-image-padding`) and `NFKParameterSeed` (42). `NFKMLXMIDI3D.swift` holds the release reader,
  the preparation, the CLIP encoder, and the extraction; `NFKMLXMIDI3DPipeline.swift` the stages,
  `NFKMLXMIDI3DBackend.swift` the backend and factories, and `NFKMLXMIDI3DTraining.swift` the customization.
  - The conditions, per object: CLIP ViT-L/14 with its projection (`image_encoder_1`, quick GELU, 224 bicubic
    with a center crop) embeds the object on white as one 768-wide token, the transformer's first
    cross-attention; DINOv2 ViT-L/14 without registers, its patch embedding widened to seven channels
    (`image_encoder_2`), reads the object on white, the whole scene (each at 512 bicubic with a center crop,
    ImageNet normalization), and the object's 0/1 mask resized by torch's nearest straight to 512 × 512, as
    1,297 tokens for the second cross-attention. Zeros of both are the unconditional input guidance pairs with.
  - The transformer is TripoSG's (21 blocks, width 2048, skips into blocks 11 to 20) with both cross-attentions.
    Blocks 8 to 12 run the multi-instance self-attention the script installs (`init_custom_adapter`): each
    object's queries attend to the keys and values of every object of its scene, concatenated in object order.
    A scene of n objects samples one batch of n latents, 2n under guidance, each guidance copy its own scene.
    The schedule is TripoSG's rectified flow (shift 2).
  - Extraction follows the release, object by object: the decoder's field on numpy's float32 grid of 257 points
    a side over ±1.005, the box of the points whose SDF is at most 0 grown by 0.05, the field again on a grid
    over that box, a 3 × 3 × 3 mean with zero padding (the release's "gaussian" at σ = 1), and scikit-image's
    Lewiner marching cubes at 0 with its default descent, then trimesh's vertex merge. An object with no
    occupied point reads the box the object before it read, as the release's loop variable carries it.
  - Universal runner: the loader lists no `modelTypes`. The release is a diffusers layout whose
    `model_index.json` names `MIDIPipeline` and states no `model_type`; `NFKMLXMIDI3DRelease` refuses a field of
    the pipeline, transformer, autoencoder, scheduler, CLIP, DINOv2, or either processor that it does not read
    (`model-resolver.md`).
  - Runtime: four stages (CLIP, DINOv2, the transformer, the decoder) held resident or staged, each released
    before the next loads. `.streamed` holds the transformer's first blocks that fit and reads the others from
    the release on every pass; `.paged` stages. The transformer's linear layers pack as TripoSG's do, and the
    factories load at bfloat16 and float16 as well; the catalog offers float32 alone (`familyProfiles["midi-3d"]`)
    until a parity check holds the half precisions, and streams the transformer in the 8 GB and 16 GB tiers. A
    key-value cache, a draft model, and streamed partial results do not apply, as for TripoSG.
  - Parity (float32 on the GPU against the reference's float32 CPU run, `NFKMLXMIDI3DParityTests`, scene
    `Cartoon-Style/00`, four objects). Each seam is held to twice the reference's own float32 distance from its
    float64 rerun, and an image-encoder seam to the farthest of its fixed-summation-order reruns.
    - Preparation: each object's image and mask and both towers' pixels match byte for byte, and the schedule's
      timesteps and sigmas match exactly.
    - Image encoders: CLIP's output 0.99999999999142 (0.58 times the reference's distance from float64) and
      DINOv2's 0.99999999995106 (1.58). DINOv2's embeddings stand at 2.58 and its layer 11 at 3.29 times, each
      within its farthest summation-order rerun. In the reference arithmetic DINOv2's output is
      0.99999999994791 (1.10). MLX's fused attention matches MLX Python's at both towers' shapes, 0 of
      1,402,880 and 0 of 263,168 values differing (`NFKMLXFloat32AttentionOrderTests`, run with
      IK_MLX_PRODUCT_ORDER=1).
    - Transformer, the recorded calls: the first call's output 0.99999999999955 and the last's
      0.99999999999858, every recorded seam at most 1.00 times its floor.
    - Sampler, 50 steps at guidance 7 from the recorded noise: the first guided velocity 0.99999999998750, the
      last 0.99778750616108 (1.31), and the final latents 0.99974059332358 (1.55).
    - Decoder: the quantized projection 0.99999999999983, the keys and values 0.99999999998957 (1.94), the
      occupancy logits 0.99999999999994 (1.08), and the smoothed field 0.99999999999962 (1.02).
    - Extraction: the fitted box bit for bit, marching cubes' vertices bit for bit and its faces identical, and
      the processed mesh bit for bit.
    - End to end from the recorded latents, each object's mesh has the reference's vertex and face counts:
      134,585 and 269,274; 286,902 and 573,812; 146,435 and 292,874; 179,678 and 359,420.
  - **Customization: LoRA over whole scenes.** MIDI-3D at `b6ec9f6` publishes its training configuration and
    data module, and its `training_step` reads `# coming soon!`. `NFKMLXMIDI3DTraining` runs
    `NFKMLXTripoSGTraining`'s assembled objective, measured against MIDI-3D's published pieces (see TripoSG's
    entry), over a batch of one scene: each object draws its own level and noise, both conditions drop to zeros
    together for the whole scene with probability 0.1, and the objects share the scene attention of blocks 8
    to 12. `instancesPerStep` pads a short scene with its own objects drawn with replacement, which attend
    alone, and keeps a random subset of a long one, as the data module's `padding` and
    `num_instances_per_batch` do. Each object's latents come from TripoSG's surface encoder over its mesh in the
    scene's frame. The recipe, `NFKMLXMIDI3DTraining.fineTune`, runs through `NFKMLXFineTune.run`;
    `NFKMLXMIDI3DFineTuning` (`fineTuneWithDirectoryURL:images:segmentations:meshes:options:adapterURL:error:`)
    runs the whole path from Objective-C, with its settings on `NFKMLXMIDI3DFineTuneOptions`, and the factory's
    `adapterURLs:strengths:` form holds the trained adapters beside the released transformer.
