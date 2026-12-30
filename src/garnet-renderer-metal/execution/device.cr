module Garnet::Metal::Execution
  alias M = ::Metal
  private alias Draw2DShaders = Garnet::Graphics::Shaders::Draw2D

  abstract class Resource
    getter device : Device
    @released = false

    def initialize(@device)
    end

    def closed? : Bool
      @released || device.closed?
    end

    abstract def close
  end

  class Buffer < Resource
    getter handle : M::Buffer

    def initialize(device, @handle)
      super(device)
    end

    def close
      return if @released
      @handle.close
      @released = true
    end
  end

  class Texture < Resource
    getter handle : M::Texture
    getter width : Int32
    getter height : Int32
    # Allocated mip levels (`mipmapLevelCount`).
    getter levels : Int32

    def initialize(device, @handle, @width, @height, @levels = 1)
      super(device)
    end

    def close
      return if @released
      @handle.close
      @released = true
    end
  end

  class Device
    # Default paint parameters for draws without a paint (read-only).
    IMAGE_BINDING_2D = Draw2DShaders::BINDINGS["image"].to_u64
    MASK_BINDING_2D  = Draw2DShaders::BINDINGS["maskImage"].to_u64
    DRAW_BINDING_2D  = Draw2DShaders::BINDINGS["draw"].to_u64
    TINT_BINDING_2D  = Draw2DShaders::BINDINGS["vertexTint"].to_u64
    AUX_BINDING_2D   = Draw2DShaders::BINDINGS["auxImage"].to_u64
    # Every 2D fragment stage's own parameter block shares this index.
    PARAMS_BINDING_2D = Graphics::Draw2DUniforms::PARAMS_BINDING.to_u64
    # Vertex streams follow the shader's buffer bindings.
    VERTEX_BUFFER_BASE_2D = 16_u64

    def self.color_pixel_format(format : Graphics::ColorFormat) : M::PixelFormat
      case format
      in .rgba8?         then M::PixelFormat::RGBA8Unorm
      in .rgba16_f?      then M::PixelFormat::RGBA16Float
      in .r8?            then M::PixelFormat::R8Unorm
      in .rg8?           then M::PixelFormat::RG8Unorm
      in .rg16_f?        then M::PixelFormat::RG16Float
      in .r11_g11_b10_f? then M::PixelFormat::RG11B10Float
      end
    end

    getter? closed = false

    # Resident GPU memory currently allocated by this Metal device, in bytes.
    def allocated_bytes : Int64
      @closed ? 0_i64 : @device.current_allocated_size.to_i64
    end

    @owner = Thread.current
    @device : M::Device
    @queue : M::CommandQueue
    @draw2d_vertex : M::Function
    # One Metal function per 2D fragment stage, compiled on first use.
    @fragments_2d = {} of Graphics::Draw2DStage => M::Function
    @present_vertex : M::Function?
    @present_fragment : M::Function?
    @pipelines = {} of Tuple(Graphics::ColorFormat, Graphics::Draw2DStage, Graphics::DirectBlend) => M::RenderPipelineState
    @presentation_pipelines = {} of M::PixelFormat => M::RenderPipelineState
    @compute_pipelines = {} of String => M::ComputePipelineState
    @nearest : M::SamplerState
    @linear : M::SamplerState
    @samplers_2d = {} of Graphics::Sampler => M::SamplerState
    @command : M::CommandBuffer?
    @encoder : M::RenderCommandEncoder?
    @active_output : Texture?
    @active_format = Graphics::ColorFormat::RGBA8
    @bound_pipeline_2d : Tuple(Graphics::Draw2DStage, Graphics::DirectBlend)? = nil
    @bound_positions_2d : Buffer? = nil
    @bound_positions_offset_2d : UInt64 = 0_u64
    @bound_uvs_2d : Buffer? = nil
    @bound_uvs_offset_2d : UInt64 = 0_u64
    @bound_tex_2d : Texture? = nil
    @bound_mask_2d : Texture? = nil
    @bound_tint_2d : Texture? = nil
    @bound_aux_2d : Texture? = nil
    @bound_sampler_2d : Graphics::Sampler? = nil
    @bound_params_2d_ptr : Pointer(UInt8)? = nil
    @bound_params_2d_size = 0
    @transient_pool = [] of Tuple(M::CommandBuffer?, Buffer)
    @active_transient_buffer : Buffer? = nil
    getter transient_buffer_bytes = 0_i64

    def initialize
      @device = M::Device.default
      @queue = @device.new_command_queue.not_nil!
      @draw2d_vertex = function_2d(Draw2DShaders::DRAW2D_VERTEX)
      setup_2d_pipelines(Graphics::ColorFormat::RGBA8, Graphics::Draw2DFragment::Draw)
      sampler = M::SamplerDescriptor.new
      sampler.s_address_mode = M::SamplerAddressMode::ClampToEdge
      sampler.t_address_mode = M::SamplerAddressMode::ClampToEdge
      sampler.min_filter = M::SamplerMinMagFilter::Nearest
      sampler.mag_filter = M::SamplerMinMagFilter::Nearest
      @nearest = @device.new_sampler_state_with_descriptor(sampler).not_nil!
      sampler.min_filter = M::SamplerMinMagFilter::Linear
      sampler.mag_filter = M::SamplerMinMagFilter::Linear
      @linear = @device.new_sampler_state_with_descriptor(sampler).not_nil!
    end

    # A shared buffer of *size* bytes, filled in place by the block (which
    # gets its memory), with no staging copy on the CPU either.
    def upload_buffer(size : Int32, & : Bytes ->) : Buffer
      M.autoreleasepool do
        check
        raise ArgumentError.new("Invalid buffer extent") if size <= 0 || size.to_u64 > @device.max_buffer_length
        output = @device.new_buffer(size.to_u64)
        pointer = output.contents
        raise "Buffer is not CPU accessible" if pointer.null?
        yield Slice.new(pointer.as(UInt8*), size)
        Buffer.new(self, output)
      end
    end

    def upload_buffer(bytes : Bytes) : Buffer
      M.autoreleasepool do
        check
        raise ArgumentError.new("Invalid buffer extent") if bytes.empty? || bytes.size.to_u64 > @device.max_buffer_length
        # Apple GPUs share memory with the CPU: a shared buffer is read in
        # place, with no staging copy or blit submission.
        output = @device.new_buffer(bytes.size.to_u64)
        output.write(bytes)
        Buffer.new(self, output)
      end
    end

    private def make_texture(width : Int32, height : Int32, srgb : Bool, target : Bool, *, hdr = false,
                             color_format : Graphics::ColorFormat? = nil, levels = 1, storage = false) : Texture
      raise ArgumentError.new("Texture extent exceeds Metal baseline limit") unless 0 < width <= 16384 && 0 < height <= 16384
      descriptor = M::TextureDescriptor.new
      descriptor.texture_type = M::TextureType::Type2D
      descriptor.width = width.to_u64
      descriptor.height = height.to_u64
      # The sRGB format makes sampling and mip generation filter in linear light.
      descriptor.pixel_format = if fmt = color_format
                                  Device.color_pixel_format(fmt)
                                elsif hdr
                                  M::PixelFormat::RGBA16Float
                                elsif srgb
                                  M::PixelFormat::RGBA8Unorm_sRGB
                                else
                                  M::PixelFormat::RGBA8Unorm
                                end
      descriptor.mipmap_level_count = levels.to_u64
      descriptor.storage_mode = M::StorageMode::Private
      usage = M::TextureUsage::ShaderRead
      usage |= M::TextureUsage::RenderTarget if target
      usage |= M::TextureUsage::ShaderWrite if storage
      descriptor.usage = usage
      Texture.new(self, @device.new_texture(descriptor), width, height, levels)
    end

    def make_storage_buffer(bytes : Bytes) : Buffer
      M.autoreleasepool do
        check
        alloc = {bytes.size, 4}.max
        raise ArgumentError.new("Invalid storage buffer extent") if alloc.to_u64 > @device.max_buffer_length
        output = @device.new_buffer(alloc.to_u64)
        output.write(bytes) unless bytes.empty?
        Buffer.new(self, output)
      end
    end

    def read_storage_buffer(buffer : Buffer, size : Int32) : Bytes
      M.autoreleasepool do
        check_resource(buffer)
        @pending.last?.try(&.wait_until_completed)
        settle
        return Bytes.empty if size <= 0
        buffer.handle.read(size)
      end
    end

    def make_storage_image(width : Int32, height : Int32, format : Graphics::ColorFormat) : Texture
      M.autoreleasepool do
        check
        make_texture(width, height, false, false, color_format: format, storage: true)
      end
    end

    alias ComputeResource = Bytes | Buffer | Texture

    def dispatch_compute(shader : Graphics::ComputeShader, groups : Tuple(Int32, Int32, Int32),
                         bindings : Array(Tuple(Int32, ComputeResource))) : Nil
      M.autoreleasepool do
        check
        raise Graphics::Error.new("Compute dispatch during an active render pass") if @active_output
        pipeline = compute_pipeline(shader)
        command = @queue.command_buffer.not_nil!
        encoder = command.compute_encoder
        temp_buffers = [] of M::Buffer
        begin
          encoder.pipeline = pipeline
          bindings.each do |(slot, resource)|
            bind_compute_resource(encoder, slot.to_u64, resource, temp_buffers)
          end
          wg = shader.workgroup_size
          encoder.dispatch_threadgroups(
            M::Size.new(width: groups[0].to_u64, height: groups[1].to_u64, depth: groups[2].to_u64),
            M::Size.new(width: wg[0].to_u64, height: wg[1].to_u64, depth: wg[2].to_u64)
          )
        ensure
          finish_encoder(encoder)
        end
        complete(command)
        temp_buffers.each(&.close)
      end
    end

    private def bind_compute_resource(encoder : M::ComputeCommandEncoder, slot : UInt64,
                                      resource : ComputeResource, temp_buffers : Array(M::Buffer)) : Nil
      case resource
      when Bytes
        if resource.size <= 4096
          encoder.set_bytes_length_at_index(resource.to_unsafe.as(Void*), resource.size.to_u64, slot)
          M.keep_alive(resource)
        else
          buf = @device.new_buffer(resource.size.to_u64)
          buf.write(resource)
          temp_buffers << buf
          encoder.buffer(buf, 0_u64, slot)
        end
      when Buffer
        check_resource(resource)
        encoder.buffer(resource.handle, 0_u64, slot)
      when Texture
        check_resource(resource)
        encoder.set_texture_at_index(resource.handle, slot)
        encoder.set_sampler_state_at_index(@nearest, slot)
      end
    end

    private def compute_pipeline(shader : Graphics::ComputeShader) : M::ComputePipelineState
      source = metal_source(shader)
      key = "#{shader.metal_function}:#{source.hash}"
      @compute_pipelines[key] ||= begin
        fn = @device.new_library(source).new_function(shader.metal_function)
        begin
          @device.new_compute_pipeline(fn)
        ensure
          fn.close
        end
      end
    end

    # Uploads level 0 and, with *levels* > 1, generates the rest of the chain.
    def upload_texture(width : Int32, height : Int32, srgb : Bool, bytes : Bytes, levels = 1) : Texture
      raise ArgumentError.new("Pixel extent mismatch") unless bytes.size.to_i64 == width.to_i64 * height * 4
      output = dynamic_texture(width, height, srgb, levels)
      update_texture(output, bytes, 0, 0, width, height)
      output
    rescue error
      output.try(&.close)
      raise error
    end

    # Whether the device samples *format*: BCn on Macs (and iOS GPUs that
    # report BC support), ASTC on Apple-family GPUs (Apple silicon, not
    # Intel Macs), RGBA8 and RGBA16F everywhere.
    def supports?(format : Graphics::TextureFormat) : Bool
      return true unless format.compressed?
      if format.astc?
        @astc ||= @device.supports_family(M::GPUFamily::Apple2) ? 1 : 0
        return @astc == 1
      end
      @bc ||= @device.supports_family(M::GPUFamily::Mac2) || @device.supports_bc_texture_compression ? 1 : 0
      @bc == 1
    end

    @astc : Int32?
    @bc : Int32?

    # Creates a texture in *format* (sRGB per *srgb* where the format has
    # an sRGB variant) and uploads each of *levels*, tightly packed rows of
    # texels or blocks, largest first.
    def upload_levels(format : Graphics::TextureFormat, srgb : Bool, width : Int32, height : Int32, levels : Array(Bytes)) : Texture
      M.autoreleasepool do
        check
        raise ArgumentError.new("Texture extent exceeds Metal baseline limit") unless 0 < width <= 16384 && 0 < height <= 16384
        descriptor = M::TextureDescriptor.new
        descriptor.texture_type = M::TextureType::Type2D
        descriptor.width = width.to_u64
        descriptor.height = height.to_u64
        descriptor.pixel_format = Device.pixel_format(format, srgb)
        descriptor.mipmap_level_count = levels.size.to_u64
        descriptor.storage_mode = M::StorageMode::Private
        descriptor.usage = M::TextureUsage::ShaderRead
        output = Texture.new(self, @device.new_texture(descriptor), width, height, levels.size)
        begin
          stage_levels(output, format, levels)
          output
        rescue error
          output.close
          raise error
        end
      end
    end

    private def stage_levels(output : Texture, format : Graphics::TextureFormat, levels : Array(Bytes)) : Nil
      staging = @device.new_buffer(levels.sum(0_i64) { |level| (level.size + 255) & ~255 }.to_u64)
      begin
        offsets = [] of Int64
        cursor = 0_i64
        levels.each do |level|
          offsets << cursor
          staging.write(level, cursor)
          cursor += (level.size + 255) & ~255
        end
        blit do |encoder|
          levels.each_with_index do |level, index|
            level_width, level_height = {output.width >> index, 1}.max, {output.height >> index, 1}.max
            row = ((level_width + format.block_width - 1) // format.block_width) * format.block_bytes
            encoder.copy_from_buffer_source_offset_source_bytes_per_row_source_bytes_per_image_source_size_to_texture_destination_slice_destination_level_destination_origin(
              staging, offsets[index].to_u64, row.to_u64, level.size.to_u64, size(level_width, level_height), output.handle,
              0_u64, index.to_u64, M::Origin.new(x: 0_u64, y: 0_u64))
          end
        end
      ensure
        staging.close
      end
    end

    # The Metal pixel format of *format*, its sRGB variant when *srgb* and
    # the format has one.
    def self.pixel_format(format : Graphics::TextureFormat, srgb : Bool) : M::PixelFormat
      case format
      when .rgba8?    then srgb ? M::PixelFormat::RGBA8Unorm_sRGB : M::PixelFormat::RGBA8Unorm
      when .rgba16_f? then M::PixelFormat::RGBA16Float
      when .bc1?      then srgb ? M::PixelFormat::BC1_RGBA_sRGB : M::PixelFormat::BC1_RGBA
      when .bc3?      then srgb ? M::PixelFormat::BC3_RGBA_sRGB : M::PixelFormat::BC3_RGBA
      when .bc4?      then M::PixelFormat::BC4_RUnorm
      when .bc5?      then M::PixelFormat::BC5_RGUnorm
      when .bc7?      then srgb ? M::PixelFormat::BC7_RGBAUnorm_sRGB : M::PixelFormat::BC7_RGBAUnorm
      else                 astc_pixel_format(format, srgb)
      end
    end

    private ASTC_SRGB = [186, 187, 188, 189, 190, 192, 193, 194, 195, 196, 197, 198, 199, 200]

    private def self.astc_pixel_format(format : Graphics::TextureFormat, srgb : Bool) : M::PixelFormat
      index = format.value - Graphics::TextureFormat::ASTC4x4.value
      # LDR formats are their sRGB counterparts + 18 (204 is ASTC_4x4_LDR).
      M::PixelFormat.new((ASTC_SRGB[index] + (srgb ? 0 : 18)).to_u64)
    end

    def dynamic_texture(width : Int32, height : Int32, srgb : Bool, levels = 1, *, format : Graphics::ColorFormat = Graphics::ColorFormat::RGBA8) : Texture
      M.autoreleasepool do
        check
        cf = (format == Graphics::ColorFormat::RGBA8) ? nil : format
        make_texture(width, height, srgb, false, color_format: cf, levels: levels)
      end
    end

    def iosurface_texture(io_surface : Pointer(Void), plane : Int32, width : Int32, height : Int32, srgb : Bool, *, format : Graphics::ColorFormat = Graphics::ColorFormat::RGBA8) : Texture
      M.autoreleasepool do
        check
        raise ArgumentError.new("Texture extent exceeds Metal baseline limit") unless 0 < width <= 16384 && 0 < height <= 16384
        descriptor = M::TextureDescriptor.new
        descriptor.texture_type = M::TextureType::Type2D
        descriptor.width = width.to_u64
        descriptor.height = height.to_u64
        descriptor.pixel_format = if format != Graphics::ColorFormat::RGBA8
                                    Device.color_pixel_format(format)
                                  elsif srgb
                                    M::PixelFormat::RGBA8Unorm_sRGB
                                  else
                                    M::PixelFormat::RGBA8Unorm
                                  end
        descriptor.mipmap_level_count = 1_u64
        descriptor.storage_mode = M::StorageMode::Shared
        descriptor.usage = M::TextureUsage::ShaderRead
        surf = M::IOSurface.from_native(io_surface, owned: false) || raise Graphics::Error.new("Null IOSurface pointer")
        tex = @device.new_texture_with_descriptor_iosurface_plane(descriptor, surf, plane.to_u64) ||
              raise Graphics::Error.new("Failed to wrap IOSurface plane #{plane} as Metal texture")
        Texture.new(self, tex, width, height, 1)
      end
    end

    def copy_dynamic(texture : Texture, srgb : Bool) : Texture
      M.autoreleasepool do
        check_resource(texture)
        output = make_texture(texture.width, texture.height, srgb, false)
        begin
          blit { |encoder| encoder.copy_from_texture_to_texture(texture.handle, output.handle) }
          output
        rescue error
          output.close
          raise error
        end
      end
    end

    def update_texture(texture : Texture, bytes : Bytes, x : Int32, y : Int32, width : Int32, height : Int32, *, bytes_per_pixel : Int32 = 4) : Nil
      M.autoreleasepool do
        check_resource(texture)
        row_bytes = width * bytes_per_pixel
        row = (row_bytes + 255) & ~255
        staging = @device.new_buffer((row * height).to_u64)
        begin
          if row == row_bytes
            staging.write(bytes, 0)
          else
            height.times { |row_y| staging.write(bytes[row_y * row_bytes, row_bytes], row_y * row) }
          end
          blit do |encoder|
            encoder.copy_from_buffer_source_offset_source_bytes_per_row_source_bytes_per_image_source_size_to_texture_destination_slice_destination_level_destination_origin(
              staging, 0_u64, row.to_u64, (row * height).to_u64, size(width, height), texture.handle, 0_u64, 0_u64, M::Origin.new(x: x.to_u64, y: y.to_u64))
            # Rebuild the chain from the new level 0 (every upload of a
            # mipmapped texture replaces the whole image).
            encoder.generate_mipmaps_for_texture(texture.handle) if texture.levels > 1
          end
        ensure
          staging.close
        end
      end
    end

    # The Metal bindings retain every native wrapper, including the
    # attachment array and its entries. Drop those references as soon
    # as the encoder has copied the descriptor. A single HDR attachment
    # can outweigh a whole GC cycle of ordinary Crystal allocations.
    private def with_render_pass(&)
      pass = M::RenderPassDescriptor.new
      colors = pass.color_attachments
      color = colors.object_at_indexed_subscript(0_u64)
      yield pass, color
    ensure
      color.try(&.close)
      colors.try(&.close)
      pass.try(&.close)
    end

    private def finish_encoder(encoder)
      encoder.end_encoding
    ensure
      encoder.close
    end

    # Acquires a reusable shared GPU buffer of at least *bytes_needed* bytes for
    # ephemeral per-frame geometry (such as `DrawBatcher2D` merged runs), avoiding
    # per-frame `MTLBuffer` allocations and residency WeakRef churn.
    def acquire_transient_buffer(bytes_needed : Int32) : Buffer
      M.autoreleasepool do
        check
        raise ArgumentError.new("Invalid transient buffer extent") if bytes_needed <= 0 || bytes_needed.to_u64 > @device.max_buffer_length
        settle
        idle_idx = @transient_pool.index { |entry| entry[0].nil? }
        if idle_idx
          _, existing = @transient_pool.delete_at(idle_idx)
          if existing.handle.length >= bytes_needed.to_u64
            @active_transient_buffer = existing
            return existing
          end
          discard_transient(existing)
        end
        # Round up to 64 KiB (minimum 256 KiB) so occasional growth stays stable.
        alloc_size = {bytes_needed, 262_144}.max
        alloc_size = (alloc_size + 65_535) & ~65_535
        buf = Buffer.new(self, @device.new_buffer(alloc_size.to_u64))
        @transient_buffer_bytes += buf.handle.length.to_i64
        @active_transient_buffer = buf
        buf
      end
    end

    private def discard_transient(buffer : Buffer) : Nil
      @transient_buffer_bytes -= buffer.handle.length.to_i64
      buffer.close
    end

    def trim_transient_buffers(budget : Int64) : Nil
      return if @transient_buffer_bytes <= budget
      @transient_pool.reject! do |command, buffer|
        next false if command || @transient_buffer_bytes <= budget
        discard_transient(buffer)
        true
      end
    end

    def settle_completed : Nil
      check
      settle
    end

    # Starts a 2D render pass, timed as *name* while `#timing?`.
    def begin_render(width : Int32, height : Int32, destination : Texture? = nil, *, format = Graphics::ColorFormat::RGBA8,
                     name : String? = "2d") : Texture
      M.autoreleasepool do
        check
        raise Graphics::Error.new("Render already active") if @active_output
        drop_open_timing
        if destination
          check_resource(destination)
          raise ArgumentError.new("Render destination extent mismatch") unless destination.width == width && destination.height == height
        end
        output = destination || make_texture(width, height, false, true, color_format: format)
        command, encoder = with_render_pass do |pass, attachment|
          attachment.texture = output.handle
          attachment.load_action = M::LoadAction::Clear
          attachment.store_action = M::StoreAction::Store
          attachment.clear_color = M::ClearColor.new
          timed_encoder(@queue.command_buffer.not_nil!, pass, name)
        end
        encoder.set_render_pipeline_state(pipeline_2d(format, Graphics::Draw2DFragment::Draw, Graphics::DirectBlend::SourceOver))
        encoder.set_cull_mode(M::CullMode::None)
        encoder.set_viewport(M::Viewport.new(width: width.to_f64, height: height.to_f64, zfar: 1_f64))
        encoder.set_scissor_rect(M::ScissorRect.new(x: 0_u64, y: 0_u64, width: width.to_u64, height: height.to_u64))
        encoder.set_vertex_sampler_state_at_index(@nearest, TINT_BINDING_2D)
        encoder.set_fragment_sampler_state_at_index(@nearest, AUX_BINDING_2D)
        @command, @encoder, @active_output, @active_format = command, encoder, output, format
        reset_2d_bindings
        @bound_pipeline_2d = {Graphics::Draw2DFragment::Draw, Graphics::DirectBlend::SourceOver}
        output
      end
    end

    def set_scissor(left : Int32, top : Int32, right : Int32, bottom : Int32) : Nil
      check
      encoder = @encoder || raise Graphics::Error.new("No active render pass")
      output = @active_output || raise Graphics::Error.new("No active render pass")
      x0 = left.clamp(0, output.width)
      y0 = top.clamp(0, output.height)
      x1 = right.clamp(x0, output.width)
      y1 = bottom.clamp(y0, output.height)
      encoder.set_scissor_rect(M::ScissorRect.new(x: x0.to_u64, y: y0.to_u64, width: (x1 - x0).to_u64, height: (y1 - y0).to_u64))
    end

    # Encodes one 2D draw. *uniforms* is the packed
    # `Graphics::Shaders::Draw2D::Draw2D` block (`Graphics::Draw2DUniforms`),
    # *fragment* the stage that draws it (`Graphics::Draw2DFragment.for`) and
    # *params* that stage's parameter block (`Graphics::Draw2DUniforms#params`;
    # empty for a stage without one).
    def draw(positions : Buffer, uvs : Buffer, indices : Buffer, count : UInt32, texture : Texture, uniforms : Bytes, sampler : Graphics::Sampler, mask : Texture? = nil, vertex_tint : Texture? = nil, blend = Graphics::DirectBlend::SourceOver,
             fragment : Graphics::Draw2DStage = Graphics::Draw2DFragment::Draw, *, params : Bytes = Bytes.empty, aux : Texture? = nil, default_params : Bool = false, stable_params : Bool = default_params,
             positions_offset : UInt64 = 0_u64, uvs_offset : UInt64 = 0_u64, indices_offset : UInt64 = 0_u64)
      check
      encoder = @encoder || raise Graphics::Error.new("No active render pass")
      raise ArgumentError.new("Expected a #{Draw2DShaders::Draw2D::SIZE}-byte Draw2D block") unless uniforms.size == Draw2DShaders::Draw2D::SIZE
      check_2d_resources(positions, uvs, indices, texture, mask, vertex_tint, aux)
      bind_2d_pipeline_and_geometry(encoder, fragment, blend, positions, positions_offset, uvs, uvs_offset)
      block = DRAW_BINDING_2D
      encoder.vertex_bytes(uniforms, block)
      encoder.fragment_bytes(uniforms, block)
      bind_2d_params(encoder, params, stable_params)
      bind_2d_textures(encoder, texture, mask, vertex_tint, aux, sampler)
      encoder.draw_indexed_primitives_index_count_index_type_index_buffer_index_buffer_offset(M::PrimitiveType::Triangle, count.to_u64, M::IndexType::UInt32, indices.handle, indices_offset)
    end

    private def check_2d_resources(positions : Buffer, uvs : Buffer, indices : Buffer, texture : Texture,
                                   mask : Texture?, vertex_tint : Texture?, aux : Texture?) : Nil
      check_resource(positions)
      check_resource(uvs)
      check_resource(indices)
      check_resource(texture)
      check_resource(mask) if mask
      check_resource(vertex_tint) if vertex_tint
      check_resource(aux) if aux
      raise ArgumentError.new("Cannot sample active render target") if @active_output.try(&.same?(texture))
    end

    private def bind_2d_pipeline_and_geometry(encoder : M::RenderCommandEncoder, fragment : Graphics::Draw2DStage,
                                              blend : Graphics::DirectBlend, positions : Buffer, positions_offset : UInt64,
                                              uvs : Buffer, uvs_offset : UInt64) : Nil
      pipeline_key = {fragment, blend}
      unless pipeline_key == @bound_pipeline_2d
        encoder.set_render_pipeline_state(pipeline_2d(@active_format, fragment, blend))
        @bound_pipeline_2d = pipeline_key
      end
      unless positions.same?(@bound_positions_2d) && positions_offset == @bound_positions_offset_2d
        encoder.set_vertex_buffer_offset_at_index(positions.handle, positions_offset, VERTEX_BUFFER_BASE_2D)
        @bound_positions_2d = positions
        @bound_positions_offset_2d = positions_offset
      end
      unless uvs.same?(@bound_uvs_2d) && uvs_offset == @bound_uvs_offset_2d
        encoder.set_vertex_buffer_offset_at_index(uvs.handle, uvs_offset, VERTEX_BUFFER_BASE_2D + 1)
        @bound_uvs_2d = uvs
        @bound_uvs_offset_2d = uvs_offset
      end
    end

    private def bind_2d_params(encoder : M::RenderCommandEncoder, params : Bytes, stable_params : Bool) : Nil
      return if params.empty?
      if stable_params
        ptr = params.to_unsafe
        sz = params.size
        unless @bound_params_2d_ptr == ptr && @bound_params_2d_size == sz
          encoder.fragment_bytes(params, PARAMS_BINDING_2D)
          @bound_params_2d_ptr = ptr
          @bound_params_2d_size = sz
        end
      else
        encoder.fragment_bytes(params, PARAMS_BINDING_2D)
        @bound_params_2d_ptr = nil
        @bound_params_2d_size = 0
      end
    end

    private def bind_2d_textures(encoder : M::RenderCommandEncoder, texture : Texture, mask : Texture?,
                                 vertex_tint : Texture?, aux : Texture?, sampler : Graphics::Sampler) : Nil
      tint_tex = vertex_tint || texture
      unless tint_tex.same?(@bound_tint_2d)
        encoder.set_vertex_texture_at_index(tint_tex.handle, TINT_BINDING_2D)
        @bound_tint_2d = tint_tex
      end
      unless texture.same?(@bound_tex_2d)
        encoder.set_fragment_texture_at_index(texture.handle, IMAGE_BINDING_2D)
        @bound_tex_2d = texture
      end
      mask_tex = mask || texture
      unless mask_tex.same?(@bound_mask_2d)
        encoder.set_fragment_texture_at_index(mask_tex.handle, MASK_BINDING_2D)
        @bound_mask_2d = mask_tex
      end
      aux_tex = aux || texture
      unless aux_tex.same?(@bound_aux_2d)
        encoder.set_fragment_texture_at_index(aux_tex.handle, AUX_BINDING_2D)
        @bound_aux_2d = aux_tex
      end
      unless sampler == @bound_sampler_2d
        filter = sampler_2d(sampler)
        encoder.set_fragment_sampler_state_at_index(filter, IMAGE_BINDING_2D)
        encoder.set_fragment_sampler_state_at_index(filter, MASK_BINDING_2D)
        @bound_sampler_2d = sampler
      end
    end

    private def reset_2d_bindings : Nil
      @bound_pipeline_2d = nil
      @bound_positions_2d = nil
      @bound_positions_offset_2d = 0_u64
      @bound_uvs_2d = nil
      @bound_uvs_offset_2d = 0_u64
      @bound_tex_2d = nil
      @bound_mask_2d = nil
      @bound_tint_2d = nil
      @bound_aux_2d = nil
      @bound_sampler_2d = nil
      @bound_params_2d_ptr = nil
      @bound_params_2d_size = 0
    end

    def end_render
      M.autoreleasepool do
        begin
          check
          encoder = @encoder || raise Graphics::Error.new("No active render pass")
          @encoder = nil
          finish_encoder(encoder)
          command = @command.not_nil!
          @command = nil
          if buffer = @active_transient_buffer
            @active_transient_buffer = nil
            @transient_pool << {command, buffer}
          end
          complete(command)
        ensure
          abort_render
        end
      end
    end

    def abort_render
      M.autoreleasepool do
        check
        @encoder.try { |encoder| finish_encoder(encoder) }
        @command.try(&.close)
        @encoder = nil
        @command = nil
        if buffer = @active_transient_buffer
          @active_transient_buffer = nil
          @transient_pool << {nil, buffer}
        end
        @active_output = nil
        reset_2d_bindings
        drop_open_timing
      end
    end

    def readback(texture : Texture) : Bytes
      M.autoreleasepool do
        check_resource(texture)
        raise Graphics::Error.new("Readback during a render pass") if @active_output
        row = (texture.width * 4 + 255) & ~255
        staging = @device.new_buffer((row * texture.height).to_u64)
        begin
          blit(wait: true) do |encoder|
            encoder.copy_from_texture_source_slice_source_level_source_origin_source_size_to_buffer_destination_offset_destination_bytes_per_row_destination_bytes_per_image(
              texture.handle, 0_u64, 0_u64, M::Origin.new, size(texture.width, texture.height), staging, 0_u64, row.to_u64, (row * texture.height).to_u64)
          end
          ptr = staging.contents.as(UInt8*)
          raise "Buffer is not CPU accessible" if ptr.null?
          stride = texture.width * 4
          bytes = Bytes.new(stride * texture.height)
          texture.height.times do |y|
            bytes[y * stride, stride].copy_from(Slice.new(ptr + y * row, stride))
          end
          M.keep_alive(staging)
          bytes
        ensure
          staging.close
        end
      end
    end

    def present(texture : Texture, drawable : M::Drawable, destination : M::Texture) : Nil
      M.autoreleasepool do
        check_resource(texture)
        raise Graphics::Error.new("Presentation during a render pass") if @active_output
        unless destination.device.to_unsafe == @device.to_unsafe
          raise Graphics::IncompatibleDevice.new("Drawable belongs to another Metal device")
        end
        pipeline = presentation_pipeline(destination.pixel_format)
        command = @queue.command_buffer.not_nil!
        encoder = with_render_pass do |pass, attachment|
          attachment.texture = destination
          attachment.load_action = M::LoadAction::DontCare
          attachment.store_action = M::StoreAction::Store
          command.render_command_encoder_with_descriptor(pass).not_nil!
        end
        encoder.set_render_pipeline_state(pipeline)
        encoder.set_fragment_texture_at_index(texture.handle, IMAGE_BINDING_2D)
        encoder.set_fragment_sampler_state_at_index(@linear, IMAGE_BINDING_2D)
        encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
        finish_encoder(encoder)
        command.present_drawable(drawable)
        complete(command)
        throttle(command)
      end
    end

    # Native `id<MTLCommandQueue>` used by this device so external window
    # presenters can encode presentation passes on the same queue in strict
    # GPU execution order with zero cross-queue data races.
    def command_queue_handle : Void*
      check
      @queue.to_unsafe
    end

    def close
      M.autoreleasepool do
        return if closed?
        check
        abort_render
        @pending.last?.try(&.wait_until_completed)
        @pending.each(&.close)
        @pending.clear
        @presents.each(&.close)
        @presents.clear
        @active_transient_buffer.try(&.close)
        @active_transient_buffer = nil
        @transient_pool.each(&.[1].close)
        @transient_pool.clear
        @transient_buffer_bytes = 0_i64
        close_timing
        @pipelines.each_value(&.close)
        @compute_pipelines.each_value(&.close)
        @compute_pipelines.clear
        close_3d
        @presentation_pipelines.each_value(&.close)
        @draw2d_vertex.close
        @fragments_2d.each_value(&.close)
        @present_vertex.try(&.close)
        @present_fragment.try(&.close)
        @nearest.close
        @linear.close
        @samplers_2d.each_value(&.close)
        @queue.close
        @device.close
        @closed = true
      end
    end

    private def pipeline_2d(format : Graphics::ColorFormat, fragment : Graphics::Draw2DStage, mode : Graphics::DirectBlend) : M::RenderPipelineState
      @pipelines[{format, fragment, mode}]? || begin
        setup_2d_pipelines(format, fragment)
        @pipelines[{format, fragment, mode}]
      end
    end

    # Builds *fragment*'s pipelines for *format*, one per blend mode.
    private def setup_2d_pipelines(format : Graphics::ColorFormat, fragment : Graphics::Draw2DStage) : Nil
      M.autoreleasepool do
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = @draw2d_vertex
        entry = fragment.is_a?(Graphics::Fragment2D) ? fragment : fragment.shader
        descriptor.fragment_function = @fragments_2d[fragment] ||= function_2d(entry)
        descriptor.vertex_descriptor = vertex_descriptor_2d
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = Device.color_pixel_format(format)
        attachment.blending_enabled = true
        attachment.source_alpha_blend_factor = M::BlendFactor::One
        Graphics::DirectBlend.each do |mode|
          attachment.source_rgb_blend_factor = mode.multiply? ? M::BlendFactor::DestinationColor : M::BlendFactor::One
          attachment.destination_rgb_blend_factor = case mode
                                                    when .additive? then M::BlendFactor::One
                                                    when .screen?   then M::BlendFactor::OneMinusSourceColor
                                                    else                 M::BlendFactor::OneMinusSourceAlpha
                                                    end
          attachment.destination_alpha_blend_factor = mode.additive? ? M::BlendFactor::One : M::BlendFactor::OneMinusSourceAlpha
          @pipelines[{format, fragment, mode}] = @device.new_render_pipeline(descriptor)
        end
      end
    end

    private def function_2d(entry : Graphics::Draw2DEntry | Graphics::Fragment2D) : M::Function
      M.autoreleasepool do
        @device.new_library(metal_source(entry)).new_function(entry.metal_function)
      end
    end

    # Positions and UVs: one float2 stream each, after the bound buffers.
    private def vertex_descriptor_2d : M::VertexDescriptor
      descriptor = M::VertexDescriptor.new
      2.times do |location|
        attribute = descriptor.attributes.object_at_indexed_subscript(location.to_u64)
        attribute.format = M::VertexFormat::Float2
        attribute.offset = 0_u64
        attribute.buffer_index = VERTEX_BUFFER_BASE_2D + location
        layout = descriptor.layouts.object_at_indexed_subscript(VERTEX_BUFFER_BASE_2D + location)
        layout.stride = 8_u64
        layout.step_function = M::VertexStepFunction::PerVertex
        layout.step_rate = 1_u64
      end
      descriptor
    end

    private def presentation_pipeline(format : M::PixelFormat) : M::RenderPipelineState
      @presentation_pipelines[format] ||= begin
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = @present_vertex ||= function_2d(Draw2DShaders::PRESENT_VERTEX)
        descriptor.fragment_function = @present_fragment ||= function_2d(Draw2DShaders::PRESENT_FRAGMENT)
        descriptor.color_attachments.object_at_indexed_subscript(0_u64).pixel_format = format
        @device.new_render_pipeline(descriptor)
      end
    end

    # The highest sampler anisotropy Metal supports.
    MAX_ANISOTROPY = 16

    # Clamp-to-edge sampler for 2D draws. Mip levels and anisotropy only
    # apply when the caller passes them for a mipmapped texture.
    private def sampler_2d(settings : Graphics::Sampler) : M::SamplerState
      return settings.filter.linear? ? @linear : @nearest if settings.mip.none? && settings.anisotropy == 1
      @samplers_2d[settings] ||= begin
        descriptor = M::SamplerDescriptor.new
        descriptor.s_address_mode = M::SamplerAddressMode::ClampToEdge
        descriptor.t_address_mode = M::SamplerAddressMode::ClampToEdge
        filter = settings.filter.linear? ? M::SamplerMinMagFilter::Linear : M::SamplerMinMagFilter::Nearest
        descriptor.min_filter = filter
        descriptor.mag_filter = filter
        descriptor.mip_filter = mip_filter(settings.mip)
        descriptor.max_anisotropy = settings.anisotropy.clamp(1, MAX_ANISOTROPY).to_u64
        @device.new_sampler_state_with_descriptor(descriptor).not_nil!
      end
    end

    private def mip_filter(mip : Graphics::MipFilter) : M::SamplerMipFilter
      case mip
      in .none?    then M::SamplerMipFilter::NotMipmapped
      in .nearest? then M::SamplerMipFilter::Nearest
      in .linear?  then M::SamplerMipFilter::Linear
      end
    end

    private def size(width, height)
      M::Size.new(width: width.to_u64, height: height.to_u64, depth: 1_u64)
    end

    private def blit(wait = false, &)
      command = @queue.command_buffer.not_nil!
      encoder = command.blit_encoder
      begin
        yield encoder
      ensure
        finish_encoder(encoder)
      end
      complete(command, wait)
    end

    # Committed command buffers not yet seen to finish, oldest first.
    @pending = Deque(M::CommandBuffer).new
    # Presentation command buffers still in flight, oldest first.
    @presents = Deque(M::CommandBuffer).new

    # Commits `command` without waiting. One queue runs command buffers in
    # commit order and each retains the resources it references, so later
    # work sees earlier results and closing a resource early is safe. Only a
    # CPU read of GPU output (`wait: true`) has to block.
    private def complete(command, wait = false)
      command.commit
      track_timing(command)
      @pending << command
      command.wait_until_completed if wait
      settle
    end

    # Total GPU time, in seconds, of every command buffer this device has
    # seen finish: a profiler's difference between two reads is the GPU's
    # work in between, which frame timing alone can't separate from waiting.
    getter gpu_seconds = 0.0

    # Drops finished command buffers and reports any that failed.
    private def settle : Nil
      M.autoreleasepool do
        while command = @pending.first?
          status = command.status
          break unless status.completed? || status.error?
          begin
            # A command buffer owns its bound resources. Resolve timestamps
            # while it is valid, then release it without waiting for the GC.
            resolve_timings unless @timed.empty?
            raise Graphics::BackendError.new("Metal submission failed") if status.error?
            @gpu_seconds += {command.gpu_end_time - command.gpu_start_time, 0.0}.max
          ensure
            # Keep the command pending until both GPU time and pass counters
            # have been read. The timing resolver may drop its last reference.
            @pending.shift
            release_transient_for(command)
            close_if_unused(command)
          end
        end
      end
    end

    private def release_transient_for(command : M::CommandBuffer) : Nil
      i = 0
      while i < @transient_pool.size
        if @transient_pool[i][0].same?(command)
          @transient_pool[i] = {nil, @transient_pool[i][1]}
        end
        i += 1
      end
      j = 0
      while j < @uniform_ring_3d.size
        buf, cap, last = @uniform_ring_3d[j]
        if last.same?(command)
          @uniform_ring_3d[j] = {buf, cap, nil}
        end
        j += 1
      end
      # Trim excess idle transient buffers (keep at most 2 idle buffers).
      idle = 0
      @transient_pool.reject! do |entry|
        if entry[0].nil?
          idle += 1
          if idle > 2
            discard_transient(entry[1])
            true
          else
            false
          end
        else
          false
        end
      end
    end

    private def close_if_unused(command : M::CommandBuffer) : Nil
      return if timed_holding?(command)
      return if @presents.any?(&.same?(command))
      command.close
    end

    # Keeps at most `frames` presentations queued ahead of the GPU.
    private def throttle(command, frames = 2) : Nil
      @presents << command
      while @presents.size > frames
        previous = @presents.shift
        previous.wait_until_completed unless previous.closed?
        close_if_unused(previous) unless @pending.any?(&.same?(previous))
      end
    end

    private def check
      raise Graphics::ClosedError.new("Metal device is closed") if closed?
      raise Graphics::Error.new("Metal device used outside owner thread") unless Thread.current == @owner
    end

    private def check_resource(resource : Resource)
      check
      raise Graphics::IncompatibleDevice.new("Resource belongs to another or closed Metal device") unless resource.device.same?(self) && !resource.closed?
    end
  end
end
