# Garnet Metal renderer

`require "garnet-renderer-metal"` provides `Garnet::Metal::Renderer`, consuming the same [generic graphics values](../graphics/README.md) as [OpenGL](../renderer-gl/README.md). It has no ECS, decoder, GLFW or AppKit dependency and creates no device on require.

```crystal
require "garnet-renderer-metal"

renderer = Garnet::Metal::Renderer.new
begin
  # Application-owned Array(Graphics::Draw), using generic meshes/materials.
  output = renderer.render(draws, Garnet::Graphics::RenderTarget.new(256, 256))
  native = output.to_gpu(renderer) # already resident; no upload or readback
  pixels = renderer.readback(output) # explicit CPU Image, if needed
ensure
  renderer.close
end
```

This is an API sketch; [the complete window example](examples/primitives.cr) builds its own geometry and texture. The separate [AppKit shard](../appkit.cr/README.md) exports `AppKit::MetalWindow`, with main-thread event polling, backing-pixel dimensions and GPU presentation through `present(Metal::Texture)`. The renderer depends on the general-purpose [Metal shard](../metal.cr/README.md); its fixed graphics profile and shaders remain owned by Garnet. Rendering, uploads and readback use typed Crystal Metal objects; there is no renderer-specific native bridge.

## Resource and execution contract

The initial profile matches OpenGL: indexed XY/UV triangles, atlas regions including clockwise packing, copied transforms, tint, nearest/linear clamp sampling, sRGB/linear RGBA8 input and straight/premultiplied alpha. Output is top-left, linear, premultiplied RGBA8; each `render` produces a distinct immutable output version. Metal remaps the shared clip-depth convention internally.

Preparation opens and closes source IO only on a cache miss, validates decoded metadata, and copies through temporary staging allocations into private Metal textures/buffers. Neither the cache nor native wrapper retains decoded pixels. Memory-backed sources intentionally keep their original bytes; disk-backed sources do not. Native-source textures are reused on their producing renderer; unsupported foreign imports raise `Graphics::IncompatibleDevice`.

`Graphics::StreamingTexture` copies upload only what changed: after `StreamingTexture#update(rect, pixels)` the renderer copies each rectangle published since its last upload with a blit from a staging buffer (the whole frame when it fell behind or the stream is mipmapped). `spec/streaming_rects_spec.cr` covers padded rows and several rectangles between frames.

Texture descriptor and mesh-stream caches use weak source references guarded against identity reuse. `collect` sweeps expired entries; `evict` drops preparations. Retained native wrappers/output textures survive eviction. `close` ends the renderer session and invalidates retained outputs. Call it explicitly on the owner thread. The Metal shard owns native lifetimes through its typed objects and finalizers; native allocations held by surviving wrappers remain alive until those references are released. Run `collect` at maintenance points even when not repainting. `present` also sweeps automatically every `auto_collect_interval` (two seconds by default; `nil` disables it), so removing content from a scene is enough to release its GPU copies once the GC has reclaimed the source. GC timing is not a hard VRAM budget.

Render and presentation command buffers commit asynchronously and throttle to two presents in flight; explicit `readback` calls wait for completion before returning pixels. The offscreen renderer is owner-thread confined. The optional AppKit host requires the main thread.

Render passes release their descriptor, attachment references and finished
encoders immediately. Once a command buffer completes, the device reads
its timestamps and releases its native handle. Streaming through many
cells therefore does not rely on a garbage collection to drop references
to previous frame targets. Caller-owned texture handles keep their normal
lifetimes.

## Depth-tested 3D

`Renderer#render_3d` accepts indexed XYZ meshes (`Graphics::Mesh3D`), affine
object-to-world transforms and an application-supplied view-projection matrix.
`Math::Mat4.perspective` uses a right-handed view with −Z forward and clip
depth from 0 to w. The pass clears depth each time and returns a regular
GPU-resident `Graphics::Texture` that can be presented or used in 2D composition.

The shared `Renderer#render(frame)` path takes per-material textures and
fragment programs, lighting, shadows, instancing and skinning on Metal.
See the [shared 3D contract](../graphics/README.md#depth-tested-scenes)
for material and binding details. Meshes draw with the Metal Shading
Language that `garnet shaders build` generates from the shared Slang
programs (`Graphics::Shaders::Mesh3D` and each material's `Fragment3D`): one
per-draw `Draw3D` uniform buffer from a reused ring, a vertex descriptor for
the mesh streams, and textures and samplers at the reflected bindings.

The vertex descriptor has one buffer per stream, at attributes 0-8:
position, UV set 0, normal, joint indices and weights, colour, then
`Mesh3D#extra_uvs` (UV sets 1-3) at 6-8. A mesh uploads only the streams it
has; a shared zero buffer stands in for the rest. Materials pick a set per
texture with `Material3D#uv_set` and `MaterialMap3D#uv_set`.
`spec/uv_sets_spec.cr` renders every set and an occlusion map on set 1.

A target with `RenderTarget#msaa` above 1 renders into multisampled color
and `Depth32Float` textures, with pipelines built for that sample count. The
last pass resolves color into the returned texture (`MultisampleResolve`). When
SSAO, edge lines or soft materials read depth, the opaque pass stores its
depth and resolves sample 0 into the single-sampled depth texture they sample
(`StoreAndMultisampleResolve`). Counts the device lacks
(`supportsTextureSampleCount:`) are lowered to the largest one it supports.

[Waystone Lab](../example-waystone-lab/scene.cr) is an iOS
verification fixture for 3D scenery and a depth-tested 2D character.

## Debug views and GPU timings

`Frame3D#debug_view` (see the [shared contract](../graphics/README.md#debug-views-and-gpu-timings))
changes only the main scene pass; shadow, depth and mask passes render as
usual. Every batch then draws with the built-in mesh fragment shader, ignoring
custom `Fragment3D` programs. `Wireframe` sets the encoder's triangle fill
mode to `MTLTriangleFillModeLines`. `Overdraw` draws with the additive
pipeline (ONE, ONE) and a depth state that always passes and never writes,
so each layer adds to the pixel.

Custom `Vertex3D` shaders and their per-draw parameters run in debug views,
shadow and camera depth, outline masks, normal/roughness and velocity passes.
This keeps their silhouettes aligned with the lit image. Motion vectors still
depend on the current and previous clip positions supplied by the shader.

`renderer.gpu_timings` returns the renderer's `Graphics::GPUTimings`. While
`enabled?` is false nothing is measured. Once it is on, every render pass is
named after what it draws: `shadow`, `reflection`, `scene`, `ssao`, `edges`,
`outline` and `2d`.

Set `frame.profile_label` on a color view before submission to identify
its mesh work separately from other views in the same frame. For example,
`"material.preview.17"` can identify a single preview run. SSAO and edge
lines keep their own names. Read `number, passes = timings.snapshot` and
sum matching entries within one resolved frame if the view draws in
multiple phases. A new label for each run keeps delayed results distinct.

- On GPUs that sample timestamps at stage boundaries (Apple silicon), a
  `MTLCounterSampleBuffer` records the start of each pass's vertex stage and
  the end of its fragment stage.
- Elsewhere each pass gets its own command buffer, timed from its
  `GPUStartTime` to its `GPUEndTime`.

The SSAO and edge-line overlays then get their own encoders. A frame ends
when the outermost render call or `with_frame_targets` block returns. Its
timings resolve asynchronously from finished command buffers, and `latest`
is replaced once all of the frame's passes are back, usually one or two
frames later.

## Compressed and HDR textures

Precomputed textures (KTX2 files from the texture importer, `.hdr`/`.exr`
environment maps; see [graphics](../graphics/README.md#compressed-and-hdr-textures))
upload their stored mip levels in their own pixel format: `BC1`-`BC7` on
every Mac (and iOS GPUs reporting `supportsBCTextureCompression`), every
ASTC LDR block size on Apple-family GPUs (Apple silicon and iOS), and
`RGBA16Float` for HDR data. `renderer.supports?(format)` reports this; a
format the device lacks (ASTC on Intel Macs) is decoded to RGBA8 on the CPU
instead of failing. `spec/texture_formats_spec.cr` draws each format's mip
levels and compares them with their CPU decoding.

## Build and verification

Building the examples requires macOS, Crystal 1.19.1+, Xcode and a Metal-capable device. The renderer compiles its shaders at runtime. The AppKit example builds its own window bridge, and the [iPhone example](../engine/README.md#waystone-lab-for-iphone) uses UIKit and CAMetalLayer.

To run the window example from this shard's directory:

```sh
cd renderer-metal # from the workspace root
shards install
crystal run examples/primitives.cr
```

The example requires its own shard entrypoint by a relative path; dependencies use their shard exports. Set `GARNET_EXAMPLE_FRAMES=120` to exit after a bounded number of frames.

For the full verification commands, from the workspace root:

```sh
scripts/check-metal gpu
scripts/check-metal parity
scripts/check-metal build
GARNET_EXAMPLE_FRAMES=120 "${TMPDIR:-/tmp}/garnet-renderer-metal-example"
```

The GPU specs cover debug views (normals, albedo over a custom program, overdraw and wireframe), per-pass GPU timings, cache reuse, reader closure on success/failure, padded image rows, deformation stream sharing, output version retention, eviction, incompatible devices, unsupported extents and recovery. Parity renders the same atlas/filter/tint/transform fixture on Metal and OpenGL, then samples each native output in a second pass and compares all channels within two byte levels. Parity requires GLFW/OpenGL; standalone Metal does not.

The implementation follows Apple's [private-resource upload model](https://developer.apple.com/documentation/metal/copying-data-to-a-private-resource) and [custom Metal view presentation](https://developer.apple.com/documentation/metal/creating-a-custom-metal-view). Future targets can provide their own surface adapters without changing generic draw data.

## Mixed composition

This renderer also accepts `Graphics::Drawing`, including vector/mesh/image content, group opacity, alpha/luminance/inverted masks and viewport outputs. See [scene](../scene/README.md), [vector](../vector/README.md), and the [shared gallery](../graphics-testing/examples/composition.cr). Mask sampling and composition remain native GPU operations.

Gradient materials use local geometry coordinates and native fragment evaluation on this backend. Linear and centered radial gradients support pad/repeat/reflect spread and up to 16 stops. See the [shared paint contract](../graphics/README.md#gradient-paints) for interpolation and limits.

Image-pattern materials support per-axis repeat/reflect/pad/transparent addressing and local paint transforms. Native shaders honor atlas rotation/trim and filter premultiplied texels without atlas-neighbor bleed. Captured GPU textures are valid pattern sources; see the [image-pattern contract](../graphics/README.md#image-pattern-paints).

The shared composition pipeline also supports two-circle gradients, Gaussian blur, color-matrix effect chains and all sixteen isolated blend modes. See the [graphics effect contract](../graphics/README.md#group-effects-and-blending) for ordering, color space and limits. These are native GPU passes; optional Clipper2 geometry arrives as ordinary meshes.
