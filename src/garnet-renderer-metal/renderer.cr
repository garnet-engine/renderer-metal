module Garnet::Metal
  # Raised on the renderer thread when `#request_abort` cancels in-flight frame
  # preparation (e.g. parallel texture decode during window shutdown).
  class AbortedError < Exception
  end

  class NativeTexture
    getter device : Execution::Device
    getter handle : Execution::Texture
    getter info : Graphics::ImageInfo
    # :nodoc:
    # The `Graphics::StreamingTexture` revision this texture holds.
    property stream_revision = 0_u64

    def initialize(@device, @handle, @info)
    end

    # Number of mip levels allocated: 1, or the full chain for textures
    # created with `mipmaps: true`.
    def levels : Int32
      handle.handle.mipmap_level_count.to_i
    end
  end

  class TextureSource < Graphics::NativeTextureSource
    getter native : NativeTexture

    def initialize(@native)
    end
  end

  private class DynamicTextureSource < TextureSource
  end

  # Owner-thread API. The initial implementation completes every submission
  # before returning; staging memory and evicted resources are then safe to free.
  class Renderer
    include Graphics::DynamicTextures(DynamicTextureSource)
    include Graphics::DrawingRenderer
    include Graphics::ResidentCache

    # Stream pages are pooled outside the weak resource cache. Count each
    # shared allocation once, including during its in-flight submissions.
    def cached_resource_bytes : Int64
      super + @device.transient_buffer_bytes
    end

    private def trim_resident_storage : Nil
      super
      @device.trim_transient_buffers(resident_cache_budget - resource_residency.bytes)
    end

    private def maintain_render_storage : Nil
      trim_resident_storage
    end

    private def finish_cache_release : Nil
      nil
    end

    private def discard_cached_buffer(handle) : Nil
      handle.close
      nil
    end

    private def release_cached_texture(native : NativeTexture) : Nil
      native.handle.close
      nil
    end

    # Optional worker-pool hook `(count, body)` used to decode batches of
    # uncached 3D image textures in parallel on CPU workers before uploading
    # them to Metal on the renderer thread.
    property parallel_for : Proc(Int32, Proc(Int32, Nil), Nil)?

    # Bound parallel texture decode batches so peak staging memory stays modest
    # (4 × 2K RGBA8 = ~64 MB transient) while keeping worker threads saturated.
    private TEXTURE_DECODE_BATCH_SIZE = 4

    # Metal shared buffers allocate at least one 16 KiB IOAccelerator page on
    # Apple Silicon; accounting for page granularity keeps the residency budget
    # aligned with real physical footprint.
    private METAL_BUFFER_PAGE_BYTES = 16_384_i64

    private def stream_gpu_bytes(logical_bytes : Int64) : Int64
      return 0_i64 if logical_bytes <= 0
      ((logical_bytes + METAL_BUFFER_PAGE_BYTES - 1_i64) // METAL_BUFFER_PAGE_BYTES) * METAL_BUFFER_PAGE_BYTES
    end

    private class CacheEntry(T)
      getter source : WeakRef(T)
      getter handle : Execution::Buffer

      def initialize(value : T, @handle)
        @source = WeakRef(T).new(value)
      end
    end

    private class TextureEntry
      getter source : WeakRef(Graphics::TextureResource)
      getter native : NativeTexture

      def initialize(resource : Graphics::TextureResource, @native)
        @source = WeakRef.new(resource)
      end
    end

    @device : Execution::Device
    @textures = {} of UInt64 => TextureEntry
    @floats = {} of UInt64 => CacheEntry(Graphics::Stream(Float32))
    @indices = {} of UInt64 => CacheEntry(Graphics::Stream(UInt32))
    @storage_buffers = {} of UInt64 => Tuple(WeakRef(Graphics::StorageBuffer), Execution::Buffer)
    @storage_images = {} of UInt64 => Tuple(WeakRef(Graphics::StorageImage), Execution::Texture)
    @closed = false
    @aborted = Atomic(Bool).new(false)
    @owner = Thread.current
    @frame_targets : Graphics::TransientTargets?
    @borrowing_targets = false

    # Thread-safe shutdown signal: cancels any in-flight parallel texture
    # prewarm or frame preparation on the renderer thread so exit doesn't stall.
    def request_abort : Nil
      @aborted.set(true, :release)
    end

    # Reports whether `#request_abort` has been called.
    def aborted? : Bool
      @aborted.get(:acquire)
    end

    def features : Graphics::RendererFeatures
      Graphics::RendererFeatures.modern
    end

    def dispatch_compute(pass : Graphics::ComputePass) : Nil
      check
      bound = Array(Tuple(Int32, Execution::Device::ComputeResource)).new(pass.bindings.size)
      pass.bindings.each do |entry|
        resource : Execution::Device::ComputeResource = case value = entry.resource
        when Bytes                   then value
        when Graphics::StorageBuffer then prepare_storage_buffer(value)
        when Graphics::StorageImage  then prepare_storage_image(value)
        when Graphics::Texture       then prepare(value).handle
        else                              raise ArgumentError.new("Unsupported compute resource #{value.class}")
        end
        bound << {entry.binding, resource}
      end
      @device.dispatch_compute(pass.shader, {pass.groups_x, pass.groups_y, pass.groups_z}, bound)
    end

    def readback_storage(buffer : Graphics::StorageBuffer) : Bytes
      check
      key = Graphics.cache_key(buffer)
      if entry = @storage_buffers[key]?
        if entry[0].value.try(&.same?(buffer))
          return @device.read_storage_buffer(entry[1], buffer.byte_size)
        end
      end
      buffer.bytes.dup
    end

    private def prepare_storage_buffer(buffer : Graphics::StorageBuffer) : Execution::Buffer
      key = Graphics.cache_key(buffer)
      if entry = @storage_buffers[key]?
        return entry[1] if entry[0].value.try(&.same?(buffer))
        entry[1].close
        @storage_buffers.delete(key)
      end
      handle = @device.make_storage_buffer(buffer.bytes)
      @storage_buffers[key] = {WeakRef.new(buffer), handle}
      handle
    end

    private def prepare_storage_image(image : Graphics::StorageImage) : Execution::Texture
      key = Graphics.cache_key(image)
      if entry = @storage_images[key]?
        return entry[1] if entry[0].value.try(&.same?(image))
        entry[1].close
        @storage_images.delete(key)
      end
      handle = @device.make_storage_image(image.width, image.height, image.format)
      @storage_images[key] = {WeakRef.new(image), handle}
      handle
    end

    # Color outputs produced in the block may be overwritten by subsequent
    # frames. Present, composite or read them before returning from the block.
    # Outside this scope every render continues to produce a retained image.
    def with_frame_targets(&)
      check
      pool = @frame_targets ||= Graphics::TransientTargets.new(->(image : Graphics::Texture) { destroy_transient(image) })
      mark = pool.checkpoint
      previous = @borrowing_targets
      @borrowing_targets = true
      begin
        render_scope { yield }
      ensure
        @borrowing_targets = previous
        pool.release_since(mark)
      end
    end

    private def frame_output(target : Graphics::RenderTarget, &paint : Graphics::Texture? -> Graphics::Texture)
      pool = @frame_targets
      return paint.call(nil) unless @borrowing_targets && pool
      created = false
      output = pool.acquire(target) do
        created = true
        paint.call(nil)
      end
      created ? output : paint.call(output)
    end

    def initialize
      @device = ::Metal.autoreleasepool { Execution::Device.new }
      @device.timings = @gpu_timings
    end

    @gpu_timings = Graphics::GPUTimings.new

    def vram_bytes : Int64
      @closed ? 0_i64 : @device.allocated_bytes
    end

    # The GPU timing name for passes encoded in a `#timed_pass` block, which
    # overrides the name each pass would otherwise get.
    @timed_pass : String?

    # This renderer's per-pass GPU timings. Measuring starts once
    # `Graphics::GPUTimings#enabled=` turns it on; Metal counter samples
    # time each render pass where the GPU supports them, otherwise each
    # pass gets its own command buffer and is timed from start to end. A
    # frame ends with the outermost render call or `#with_frame_targets`
    # block and is published once all of its passes have finished.
    def gpu_timings : Graphics::GPUTimings?
      @gpu_timings
    end

    private def timed_pass(name : String, &)
      previous = @timed_pass
      @timed_pass = previous || name
      begin
        yield
      ensure
        @timed_pass = previous
      end
    end

    private def render_scope(&)
      outermost = !render_storage_active?
      begin
        super { yield }
      ensure
        @device.end_timing_frame if outermost && !@closed
      end
    end

    private def shadow_inputs_3d(frame : Graphics::Frame3D) : Tuple(Graphics::Texture, Array(Float32), Array(Float32))
      timed_pass("shadow") { super }
    end

    private def outline_3d(image : Graphics::Texture, mask : Graphics::Texture, target : Graphics::RenderTarget,
                           style : Graphics::Outline3D, *, scratch : Bool = false) : Graphics::Texture
      timed_pass("outline") { super }
    end

    def cached_texture_count : Int32
      @textures.size
    end

    def cached_stream_count : Int32
      @floats.size + @indices.size
    end

    def prepare(texture : Graphics::Texture) : NativeTexture
      check
      resource = texture.resource
      if source = resource.source.as?(Graphics::NativeTextureSource)
        return prepare_source(source, resource)
      end
      if entry = @textures[Graphics.cache_key(resource)]?
        if entry.source.value.try(&.same?(resource))
          cache_texture(resource)
          return entry.native
        end
        @textures.delete(Graphics.cache_key(resource))
        resource_residency.remove({0_u8, Graphics.cache_key(resource)})
      end
      native = prepare_source(resource.source, resource)
      @textures[Graphics.cache_key(resource)] = TextureEntry.new(resource, native)
      cache_texture(resource)
      native
    end

    def texture(native : NativeTexture) : Graphics::Texture
      check_native(native)
      Graphics::Texture.new(Graphics::TextureResource.new(native.info, TextureSource.new(native)))
    end

    # Allocates a writable RGBA8 texture owned by this renderer. Upload before sampling.
    def dynamic_texture(width : Int32, height : Int32, *, color_space = Graphics::ColorSpace::SRGB,
                        alpha_mode = Graphics::AlphaMode::Straight) : Graphics::Texture
      check
      info = Graphics::ImageInfo.new(width, height, color_space: color_space, alpha_mode: alpha_mode)
      handle = @device.dynamic_texture(width, height, color_space.srgb?)
      Graphics::Texture.new(Graphics::TextureResource.new(info, DynamicTextureSource.new(track(handle, info))))
    end

    private def copy_dynamic(native : NativeTexture) : NativeTexture
      track(@device.copy_dynamic(native.handle, native.info.color_space.srgb?), native.info)
    end

    # Replaces RGBA8 pixels in a top-left-origin rectangle without changing the texture.
    # *stride* is the source row pitch in bytes. Padding after the final row is optional.
    def update_texture(texture : Graphics::Texture, pixels : Bytes, *, x : Int32 = 0, y : Int32 = 0,
                       width : Int32 = texture.width, height : Int32 = texture.height, stride : Int32? = nil) : Nil
      native = dynamic_native(texture)
      upload = Graphics::PixelUpload.new(native.info, pixels, x, y, width, height, stride)
      @device.update_texture(native.handle, upload.packed, x, y, width, height)
    end

    # Native `id<MTLCommandQueue>` used by this renderer so window hosts can
    # present rendered textures in strict FIFO GPU order on the same queue.
    def command_queue_handle : Void*
      check
      @device.command_queue_handle
    end

    # The host owns the drawable and supplies its framebuffer-only texture.
    def present(texture : Graphics::Texture, drawable : ::Metal::Drawable, destination : ::Metal::Texture) : Nil
      # Metal completes the submission before `present` returns, so explicit
      # releases from the previous frame are safe to free afterwards.
      release_cycle { @device.present(prepare(texture).handle, drawable, destination) }
      auto_collect
    end

    def render(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget) : Graphics::Texture
      check
      render_scope { frame_output(target) { |destination| render_into(draws, target, destination) } }
    end

    private def supports_drawing_scissor? : Bool
      true
    end

    @prepared_2d = [] of Tuple(Graphics::Draw, Execution::Buffer, UInt64, Execution::Buffer, UInt64, Execution::Buffer, UInt64, NativeTexture, NativeTexture?, NativeTexture?, NativeTexture?)

    private def align16(value : Int32) : Int32
      (value + 15) & ~15
    end

    private def copy_stream_into(stream : Graphics::Stream(T), ptr : UInt8*, offset : Int32) : Nil forall T
      byte_size = stream.size * sizeof(T)
      return if byte_size <= 0
      dest = Slice.new(ptr + offset, byte_size)
      if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian
        stream.source.open do |io|
          io.read_fully(dest)
          raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
        end
      else
        staging = IO::Memory.new(byte_size)
        stream.each { |value| staging.write_bytes(value, IO::ByteFormat::SystemEndian) }
        dest.copy_from(staging.to_slice)
      end
    end

    private def render_into(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget, destination : Graphics::Texture?) : Graphics::Texture
      check
      # Finish source reads and uploads before starting the render pass. Retain
      # native wrappers until encoding completes, even for temporary draw input.
      transient_bytes = 0
      draws.each do |draw|
        next unless draw.transient?
        transient_bytes += align16(draw.mesh.positions.size * sizeof(Float32))
        transient_bytes += align16(draw.mesh.uvs.size * sizeof(Float32))
        transient_bytes += align16(draw.mesh.indices.size * sizeof(UInt32))
      end

      tbuf : Execution::Buffer? = nil
      tptr = Pointer(UInt8).null
      tcursor = 0
      if transient_bytes > 0
        tb = @device.acquire_transient_buffer(transient_bytes)
        tptr = tb.handle.contents.as(UInt8*)
        raise "Transient buffer is not CPU accessible" if tptr.null?
        tbuf = tb
      end

      prepared = @prepared_2d
      prepared.clear
      handle = nil.as(Execution::Texture?)
      begin
        draws.each do |draw|
          if draw.transient? && (tb = tbuf)
            pos_off = tcursor
            copy_stream_into(draw.mesh.positions, tptr, pos_off)
            tcursor += align16(draw.mesh.positions.size * sizeof(Float32))
            uv_off = tcursor
            copy_stream_into(draw.mesh.uvs, tptr, uv_off)
            tcursor += align16(draw.mesh.uvs.size * sizeof(Float32))
            idx_off = tcursor
            copy_stream_into(draw.mesh.indices, tptr, idx_off)
            tcursor += align16(draw.mesh.indices.size * sizeof(UInt32))
            prepared << {draw, tb, pos_off.to_u64, tb, uv_off.to_u64, tb, idx_off.to_u64,
                         prepare(draw.material.region.texture),
                         draw.material.secondary_texture.try { |texture| prepare(texture) },
                         draw.mesh.vertex_tint.try { |tint| prepare(tint.texture) },
                         draw.material.aux_texture.try { |texture| prepare(texture) }}
          else
            prepared << {draw, upload(draw.mesh.positions, @floats), 0_u64, upload(draw.mesh.uvs, @floats), 0_u64,
                         upload(draw.mesh.indices, @indices), 0_u64, prepare(draw.material.region.texture),
                         draw.material.secondary_texture.try { |texture| prepare(texture) },
                         draw.mesh.vertex_tint.try { |tint| prepare(tint.texture) },
                         draw.material.aux_texture.try { |texture| prepare(texture) }}
          end
        end
        handle = @device.begin_render(target.width, target.height, destination.try { |value| prepare(value).handle },
          format: target.format, name: @timed_pass || "2d")
        scissor = nil.as(Graphics::DrawingScissor?)
        ::Metal.autoreleasepool do
          prepared.each do |entry|
            draw, positions, pos_off, uvs, uv_off, indices, idx_off, native, mask_native, vertex_tint, aux_native = entry
            if (clip = draw.drawing_scissor) != scissor
              if clip
                @device.set_scissor(clip.left, clip.top, clip.right, clip.bottom)
              else
                @device.set_scissor(0, 0, target.width, target.height)
              end
              scissor = clip
            end
            material = draw.material
            uniforms = @uniforms_2d.draw(draw, native.info, mask_native.try(&.info), vertex_tint: !vertex_tint.nil?)
            @device.draw(positions, uvs, indices, draw.mesh.index_count.to_u32,
              native.handle, uniforms, sampler_2d(material, native), mask_native.try(&.handle), vertex_tint.try(&.handle), draw.blend,
              Graphics::Draw2DFragment.stage_for(material), params: @uniforms_2d.params, aux: aux_native.try(&.handle),
              default_params: @uniforms_2d.default_paint_params?,
              stable_params: @uniforms_2d.stable_paint_params?,
              positions_offset: pos_off, uvs_offset: uv_off, indices_offset: idx_off)
          end
        end
        @device.end_render
        if destination
          handle = nil
          return destination
        end
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        native = track(handle, info)
        handle = nil
        texture(native)
      ensure
        @prepared_2d.clear
        @device.abort_render
        handle.try(&.close) unless destination
      end
    end

    def readback(texture : Graphics::Texture) : Graphics::Image
      raise ArgumentError.new("Tone map before RGBA8 readback") unless texture.resource.info.format.rgba8?
      native = prepare(texture)
      info = native.info
      bytes = @device.readback(native.handle)
      Graphics::Image.new(info.width, info.height, bytes, color_space: info.color_space, alpha_mode: info.alpha_mode)
    end

    def collect
      check
      @device.settle_completed
      release_cycle { }
      @textures.reject! do |key, entry|
        dead = entry.source.value.nil?
        if dead
          resource_residency.remove({0_u8, key})
          entry.native.handle.close
        end
        dead
      end
      collect_streams(@floats, 1_u8)
      collect_streams(@indices, 2_u8)
      @storage_buffers.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].close if dead
        dead
      end
      @storage_images.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].close if dead
        dead
      end
      trim_resident_storage
    end

    def evict
      check
      clear_transient_targets
      @frame_targets.try(&.clear)
      @textures.each_value { |entry| entry.native.handle.close }
      @textures.clear
      @storage_buffers.each_value { |entry| entry[1].close }
      @storage_buffers.clear
      @storage_images.each_value { |entry| entry[1].close }
      @storage_images.clear
      delete_streams(@floats)
      delete_streams(@indices)
      resource_residency.clear
    end

    private def destroy_transient(texture : Graphics::Texture) : Nil
      prepare(texture).handle.close
      nil
    end

    private def release_untracked_texture(value) : Bool
      return false unless value.is_a?(Graphics::TextureResource)
      source = value.source
      return false unless source.is_a?(TextureSource)
      native = source.native
      return false unless native.device.same?(@device)
      native.handle.close
      true
    end

    # Reports whether `#close` has run.
    def closed? : Bool
      @closed
    end

    # Releases the renderer's GPU resources on its owner thread. Repeated
    # calls have no effect; later rendering raises `Graphics::ClosedError`.
    def close
      return if @closed
      drop_releases
      evict
      @device.close
      @closed = true
    end

    # Metal maps clip depth to [0, w] with NDC y up, like OpenGL's rows.
    @uniforms_2d = Graphics::Draw2DUniforms.new(zero_to_one_depth: true)

    private def check
      raise Graphics::ClosedError.new("Renderer is closed") if @closed
      raise Graphics::Error.new("Renderer used outside owner thread") unless Thread.current == @owner
    end

    private def check_native(native : NativeTexture)
      check
      unless native.device.same?(@device) && !native.device.closed?
        raise Graphics::IncompatibleDevice.new("Texture belongs to another or closed device")
      end
    end

    # Total GPU time, in seconds, of every command buffer this renderer's
    # device has seen finish. Each renderer owns its device, so two renderers
    # count separately; a profiler's difference between two reads is the
    # GPU's work in between.
    def gpu_seconds : Float64
      @device.gpu_seconds
    end

    # The highest sampler anisotropy Metal supports; `Sampler3D#anisotropy`
    # and `Sampler#anisotropy` are clamped to it.
    def max_anisotropy : Int32
      Execution::Device::MAX_ANISOTROPY
    end

    # The 2D sampler a draw uses: mip filtering and anisotropy only on a
    # mipmapped texture, and never for image patterns, which address texels
    # themselves.
    private def sampler_2d(material : Graphics::Material, native : NativeTexture) : Graphics::Sampler
      sampler = material.sampler
      return sampler if native.handle.levels > 1 && !material.pattern
      sampler.mip.none? && sampler.anisotropy == 1 ? sampler : Graphics::Sampler.new(sampler.filter)
    end

    private def track(handle : Execution::Texture, info : Graphics::ImageInfo) : NativeTexture
      native = NativeTexture.new(@device, handle, info)
      native
    end

    private def prepare_source(source : Graphics::NativeTextureSource, resource) : NativeTexture
      raise Graphics::IncompatibleDevice.new("No native texture import path for this source")
    end

    private def prepare_source(source : Graphics::StorageImageSource, resource) : NativeTexture
      NativeTexture.new(@device, prepare_storage_image(source.image), resource.info)
    end

    # Allocates (once, cached like decoded textures) and refreshes the GPU
    # copy of a `Graphics::StreamingTexture`.
    private def prepare_source(source : Graphics::StreamingSource, resource) : NativeTexture
      key = Graphics.cache_key(resource)
      entry = @textures[key]?
      info = resource.info

      if source.stream.has_iosurface?
        existing = (entry && entry.source.value.try(&.same?(resource))) ? entry.native : nil
        uploaded = existing ? existing.stream_revision : 0_u64
        replaced : NativeTexture? = nil
        new_rev = source.stream.iosurface_since(uploaded) do |io_surface, plane|
          wrapped = @device.iosurface_texture(io_surface, plane, info.width, info.height, info.color_space.srgb?, format: info.format)
          existing.try(&.handle.close)
          replaced = track(wrapped, info)
        end
        native = if rep = replaced
                   rep.stream_revision = new_rev
                   @textures[key] = TextureEntry.new(resource, rep)
                   rep
                 elsif ex = existing
                   ex
                 else
                   created = track(@device.dynamic_texture(info.width, info.height, info.color_space.srgb?, resource.mip_levels, format: info.format), info)
                   @textures[key] = TextureEntry.new(resource, created)
                   created
                 end
        cache_texture(resource)
        return native
      end

      native = if entry && entry.source.value.try(&.same?(resource))
                 entry.native
               else
                 created = track(@device.dynamic_texture(info.width, info.height, info.color_space.srgb?, resource.mip_levels, format: info.format), info)
                 @textures[key] = TextureEntry.new(resource, created)
                 created
               end
      cache_texture(resource)
      # Only the rectangles published since this copy (or the whole frame).
      native.stream_revision = source.stream.upload_since(native.stream_revision) do |pixels, rect|
        packed = Graphics::PixelUpload.region(info, pixels, rect).packed
        @device.update_texture(native.handle, packed, rect.x, rect.y, rect.width, rect.height, bytes_per_pixel: info.format.bytes_per_pixel)
      end
      native
    end

    private def prepare_source(source : TextureSource, resource) : NativeTexture
      check_native(source.native)
      raise ArgumentError.new("Native texture metadata mismatch") unless source.native.info == resource.info
      source.native
    end

    # Whether this device samples *format* natively. Textures in other
    # formats are decoded to RGBA8 on the CPU when prepared.
    def supports?(format : Graphics::TextureFormat) : Bool
      check
      @device.supports?(format)
    end

    private def prepare_source(source : Content::Source, resource) : NativeTexture
      raise AbortedError.new if aborted?
      return prepare_levels(resource) if resource.layout
      decoder = resource.decoder || raise ArgumentError.new("Byte content requires an image decoder")
      image = source.open { |io| decoder.decode(io) }
      raise AbortedError.new if aborted?
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      raise Content::ChangedSource.new("Decoded image metadata changed") unless info == resource.info
      bytes = packed_rgba8(image)
      handle = @device.upload_texture(image.width, image.height, image.color_space.srgb?, bytes, resource.mip_levels)
      track(handle, info)
    end

    private def packed_rgba8(image : Graphics::Image) : Bytes
      raw = image.bytes
      row_bytes = image.width * 4
      return raw if image.row_stride == row_bytes
      packed = Bytes.new(row_bytes * image.height)
      image.height.times do |y|
        packed[y * row_bytes, row_bytes].copy_from(raw[y * image.row_stride, row_bytes])
      end
      packed
    end

    # Decodes uncached 3D image textures in bounded parallel batches using
    # `#parallel_for` (when wired) and uploads each batch to Metal on the
    # renderer thread, preventing single-threaded PNG decode stalls on first
    # frame while keeping peak staging memory bounded.
    private def prewarm_textures_3d(phases : Tuple(Array(Graphics::DrawBatch3D), Array(Graphics::DrawBatch3D))) : Nil
      check_not_aborted
      pf = @parallel_for
      return unless pf

      uncached = collect_uncached_3d_textures(phases)
      return if uncached.size < 2

      offset = 0
      while offset < uncached.size
        check_not_aborted
        count = {TEXTURE_DECODE_BATCH_SIZE, uncached.size - offset}.min
        decoded = decode_texture_batch(pf, uncached, offset, count)
        upload_decoded_texture_batch(uncached, offset, decoded)
        offset += count
      end
      check_not_aborted
      # Reclaim transient decoded RGBA8 staging buffers after a large startup/scene burst.
      GC.collect if uncached.size >= 8
    end

    private def check_not_aborted : Nil
      raise AbortedError.new if aborted?
    end

    private def collect_uncached_3d_textures(
      phases : Tuple(Array(Graphics::DrawBatch3D), Array(Graphics::DrawBatch3D)),
    ) : Array(Graphics::TextureResource)
      uncached = [] of Graphics::TextureResource
      seen = Set(UInt64).new
      {phases[0], phases[1]}.each do |phase_batches|
        phase_batches.each do |batch|
          mat = batch.draw.material
          collect_uncached_texture(mat.texture, seen, uncached)
          mat.physical_maps.each { |map| collect_uncached_texture(map.try(&.texture), seen, uncached) }
          collect_uncached_texture(mat.lightmap.try(&.texture), seen, uncached)
        end
      end
      uncached
    end

    private def decode_texture_batch(
      pf : Proc(Int32, Proc(Int32, Nil), Nil),
      uncached : Array(Graphics::TextureResource),
      base : Int32,
      count : Int32,
    ) : Array(Tuple(Graphics::ImageInfo, Bytes)?)
      decoded = Array(Tuple(Graphics::ImageInfo, Bytes)?).new(count, nil)
      pf.call(count, ->(idx : Int32) do
        unless aborted?
          res = uncached[base + idx]
          decoded[idx] = decode_texture_bytes(res)
        end
        nil
      end)
      check_not_aborted
      decoded
    end

    private def upload_decoded_texture_batch(
      uncached : Array(Graphics::TextureResource),
      base : Int32,
      decoded : Array(Tuple(Graphics::ImageInfo, Bytes)?),
    ) : Nil
      decoded.each_with_index do |result, idx|
        check_not_aborted
        next unless result
        res = uncached[base + idx]
        info, bytes = result
        key = Graphics.cache_key(res)
        next if (existing = @textures[key]?) && existing.source.value.try(&.same?(res))
        handle = @device.upload_texture(info.width, info.height, info.color_space.srgb?, bytes, res.mip_levels)
        native = track(handle, info)
        @textures[key] = TextureEntry.new(res, native)
        cache_texture(res)
      end
    end

    private def collect_uncached_texture(
      texture : Graphics::Texture?,
      seen : Set(UInt64),
      out_list : Array(Graphics::TextureResource),
    ) : Nil
      return unless texture
      res = texture.resource
      return if res.layout || res.decoder.nil?
      return unless res.source.is_a?(Content::Source)
      key = Graphics.cache_key(res)
      return unless seen.add?(key)
      if (entry = @textures[key]?) && entry.source.value.try(&.same?(res))
        return
      end
      out_list << res
    end

    private def decode_texture_bytes(res : Graphics::TextureResource) : Tuple(Graphics::ImageInfo, Bytes)?
      source = res.source.as?(Content::Source) || return
      decoder = res.decoder || return
      image = source.open { |io| decoder.decode(io) }
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      return unless info == res.info
      {info, packed_rgba8(image)}
    rescue
      # Defer errors to the deterministic single-threaded `prepare` path.
      nil
    end

    # Uploads a precomputed texture's stored levels (block-compressed or
    # half-float), decoding them to RGBA8 first when the device lacks the
    # format.
    private def prepare_levels(resource : Graphics::TextureResource) : NativeTexture
      data = Graphics.upload_data(resource) { |format| @device.supports?(format) }
      handle = @device.upload_levels(data.format, resource.info.color_space.srgb?, data.width, data.height, data.levels)
      track(handle, resource.info)
    end

    private def upload(stream : Graphics::Stream(T), cache) : Execution::Buffer forall T
      key = Graphics.cache_key(stream)
      if entry = cache[key]?
        if entry.source.value.try(&.same?(stream))
          cache_stream(stream)
          return entry.handle
        end
        entry.handle.close
        cache.delete(key)
        forget_stream(stream)
      end
      handle = if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian && stream.size > 0
                 # The stream's little-endian bytes straight into the buffer.
                 @device.upload_buffer(stream.size * sizeof(T)) do |memory|
                   stream.source.open do |io|
                     io.read_fully(memory)
                     raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
                   end
                 end
               else
                 staging = IO::Memory.new
                 stream.each { |value| staging.write_bytes(value, IO::ByteFormat::SystemEndian) }
                 @device.upload_buffer(staging.to_slice)
               end
      cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, handle)
      cache_stream(stream)
      handle
    end

    private def collect_streams(cache, kind : UInt8)
      cache.reject! do |key, entry|
        dead = entry.source.value.nil?
        resource_residency.remove({kind, key}) if dead
        entry.handle.close if dead
        dead
      end
    end

    private def delete_streams(cache)
      cache.each_value { |entry| entry.handle.close }
      cache.clear
    end
  end
end
