module Garnet::Metal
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
    @closed = false
    @owner = Thread.current
    @frame_targets : Graphics::TransientTargets?
    @borrowing_targets = false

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

    @prepared_2d = [] of Tuple(
      Graphics::Draw,
      Execution::Buffer,
      Execution::Buffer,
      Execution::Buffer,
      NativeTexture,
      NativeTexture?,
      NativeTexture?,
    )

    private def render_into(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget, destination : Graphics::Texture?) : Graphics::Texture
      check
      # Finish source reads and uploads before starting the render pass. Retain
      # native wrappers until encoding completes, even for temporary draw input.
      prepared = @prepared_2d
      prepared.clear
      draws.each do |draw|
        prepared << {draw, upload(draw.mesh.positions, @floats), upload(draw.mesh.uvs, @floats),
                     upload(draw.mesh.indices, @indices), prepare(draw.material.region.texture),
                     draw.material.secondary_texture.try { |texture| prepare(texture) },
                     draw.mesh.vertex_tint.try { |tint| prepare(tint.texture) }}
      end
      handle = nil.as(Execution::Texture?)
      begin
        handle = @device.begin_render(target.width, target.height, destination.try { |value| prepare(value).handle }, format: target.format)
        prepared.each do |entry|
          draw, positions, uvs, indices, native, mask_native, vertex_tint = entry
          material = draw.material
          region = material.region
          info = native.info
          params = @draw_scratch
          params.clear
          16.times { |k| params << draw.transform.unsafe_fetch(k) }
          params << region.x.to_f32 / info.width << region.y.to_f32 / info.height
          params << region.width.to_f32 / info.width << region.height.to_f32 / info.height
          params << material.tint.red << material.tint.green << material.tint.blue << material.tint.alpha
          params << (region.rotated ? 1_f32 : 0_f32) << (info.alpha_mode.premultiplied? ? 1_f32 : 0_f32)
          params << (material.mask.try(&.shader_mode) || 0_f32) << (mask_native.try(&.info.alpha_mode.premultiplied?) ? 1_f32 : 0_f32)
          @device.draw(positions, uvs, indices, draw.mesh.index_count.to_u32,
            native.handle, params, sampler_2d(material, native), mask_native.try(&.handle), paint_parameters(material), vertex_tint.try(&.handle), draw.blend)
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
      trim_resident_storage
    end

    def evict
      check
      clear_transient_targets
      @frame_targets.try(&.clear)
      @textures.each_value { |entry| entry.native.handle.close }
      @textures.clear
      delete_streams(@floats)
      delete_streams(@indices)
      resource_residency.clear
    end

    private def destroy_transient(texture : Graphics::Texture) : Nil
      prepare(texture).handle.close
      nil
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

    # Native uniform layout: metadata, geometry, two affine rows, sixteen
    # straight colors and packed stop offsets, followed by pattern and effect data.
    private def paint_parameters(material : Graphics::Material) : Array(Float32)
      data = gradient_parameters(material.gradient)
      case effect = material.effect
      when Graphics::ToneMap
        data[116] = 5_f32
        data[117] = effect.exposure
        data[118] = effect.mode.value.to_f32
      when Graphics::Vignette
        data[116] = 11_f32
        data[117] = effect.intensity
        data[118] = effect.smoothness
        data[119] = effect.roundness
        data[120] = effect.color.red
        data[121] = effect.color.green
        data[122] = effect.color.blue
      when Graphics::Antialias
        data[116] = 6_f32
      when Graphics::BlendPass
        raise ArgumentError.new("Blend passes cannot have a coverage mask") if material.mask
        data[116] = 3_f32
        data[117] = effect.mode.value.to_f32
      when Graphics::DisplacementPass
        raise ArgumentError.new("Displacement passes cannot have a coverage mask") if material.mask
        data[116] = 4_f32
        data[117] = effect.red.x
        data[118] = effect.red.y
        data[119] = effect.green.x
        data[120] = effect.green.y
      when Graphics::ColorMatrix
        data[116] = 1_f32
        data[120, 20] = effect.values
      when Graphics::BlurPass
        data[116] = 2_f32
        data[117] = effect.sigma
        data[118] = effect.horizontal? ? 1_f32 : 0_f32
      when Graphics::BloomExtractPass
        data[116] = 7_f32
        data[117] = effect.threshold
        data[118] = effect.knee
      when Graphics::BloomCombinePass
        raise ArgumentError.new("Bloom passes cannot have a coverage mask") if material.mask
        data[116] = 8_f32
        data[117] = effect.intensity
      when Graphics::DepthOfField
        raise ArgumentError.new("Depth-of-field passes cannot have a coverage mask") if material.mask
        data[116] = 9_f32
        data[117] = effect.focus_distance
        data[118] = effect.focus_range
        data[119] = effect.near
        data[120] = effect.far
        data[121] = effect.near_radius
        data[122] = effect.far_radius
        data[123] = effect.orthographic? ? 1_f32 : 0_f32
      when Graphics::ColorLUT
        raise ArgumentError.new("Color LUT passes cannot have a coverage mask") if material.mask
        data[116] = 10_f32
        data[117] = effect.size.to_f32
        data[118] = effect.intensity
        data[119] = effect.srgb_input? ? 1_f32 : 0_f32
      when Nil
      else
        raise ArgumentError.new("Unsupported material effect #{effect.class}")
      end
      if pattern = material.pattern
        region = pattern.region
        t = pattern.transform
        data[96, 4] = [pattern.width, pattern.height, pattern.extend_x.value.to_f32, pattern.extend_y.value.to_f32]
        data[100, 4] = [t.a, t.c, t.e, 0_f32]
        data[104, 4] = [t.b, t.d, t.f, 0_f32]
        data[108, 4] = [region.original_width.to_f32, region.original_height.to_f32, region.trim_x.to_f32, region.trim_y.to_f32]
        data[112, 4] = [region.texture.width.to_f32, region.texture.height.to_f32, 1_f32, pattern.sampler.filter.linear? ? 1_f32 : 0_f32]
      end
      data
    end

    # Paint uniforms are copied into the encoder as each draw is encoded, so
    # one scratch array serves every draw (and no draw allocates its own).
    @paint_scratch = Array(Float32).new(140, 0_f32)
    @draw_scratch = Array(Float32).new(28, 0_f32)

    private def gradient_parameters(gradient : Graphics::Gradient?) : Array(Float32)
      data = @paint_scratch
      data.fill(0_f32)
      return data unless gradient
      stops = gradient.stops
      raise ArgumentError.new("This renderer supports at most 16 gradient stops") if stops.size > 16
      data[1] = gradient.spread.value.to_f32
      data[2] = stops.size.to_f32
      data[3] = gradient.interpolation.value.to_f32
      case gradient
      when Graphics::LinearGradient
        data[0] = 1_f32
        data[4, 4] = [gradient.x0, gradient.y0, gradient.x1, gradient.y1]
      when Graphics::TwoCircleGradient
        data[0] = 3_f32
        data[4, 4] = [gradient.x1, gradient.y1, gradient.radius1, gradient.radius0]
      when Graphics::RadialGradient
        data[0] = 2_f32
        data[4, 4] = [gradient.x, gradient.y, gradient.radius, 0_f32]
      else
        raise ArgumentError.new("Unsupported gradient type")
      end
      t = gradient.transform
      data[8, 4] = [t.a, t.c, t.e, 0_f32]
      data[12, 4] = [t.b, t.d, t.f, 0_f32]
      if gradient.is_a?(Graphics::TwoCircleGradient)
        data[11] = gradient.x0
        data[15] = gradient.y0
      end
      stops.each_with_index do |stop, i|
        c = stop.color
        data[16 + i*4, 4] = [c.red, c.green, c.blue, c.alpha]
        data[80 + i] = stop.offset
      end
      data
    end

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

    # Allocates (once, cached like decoded textures) and refreshes the GPU
    # copy of a `Graphics::StreamingTexture`.
    private def prepare_source(source : Graphics::StreamingSource, resource) : NativeTexture
      key = Graphics.cache_key(resource)
      entry = @textures[key]?
      info = resource.info
      native = if entry && entry.source.value.try(&.same?(resource))
                 entry.native
               else
                 created = track(@device.dynamic_texture(info.width, info.height, info.color_space.srgb?, resource.mip_levels), info)
                 @textures[key] = TextureEntry.new(resource, created)
                 created
               end
      cache_texture(resource)
      native.stream_revision = source.stream.upload_since(native.stream_revision) do |pixels|
        @device.update_texture(native.handle, pixels, 0, 0, info.width, info.height)
      end
      native
    end

    private def prepare_source(source : TextureSource, resource) : NativeTexture
      check_native(source.native)
      raise ArgumentError.new("Native texture metadata mismatch") unless source.native.info == resource.info
      source.native
    end

    private def prepare_source(source : Content::Source, resource) : NativeTexture
      decoder = resource.decoder || raise ArgumentError.new("Byte content requires an image decoder")
      image = source.open { |io| decoder.decode(io) }
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      raise Content::ChangedSource.new("Decoded image metadata changed") unless info == resource.info
      payload = image.pixels.to_a
      bytes = Bytes.new(image.width * image.height * 4)
      image.height.times do |y|
        (image.width * 4).times { |x| bytes[y * image.width * 4 + x] = payload[y * image.row_stride + x] }
      end
      handle = @device.upload_texture(image.width, image.height, image.color_space.srgb?, bytes, resource.mip_levels)
      track(handle, info)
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
