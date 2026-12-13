require "spec"
require "../src/garnet-renderer-metal"
require "garnet-graphics-testing"
# Fragment programs generated from spec/fixtures/shaders by `garnet shaders build`.
require "./fixtures/*"

alias G = Garnet::Graphics

class CountedSource < Garnet::Content::Source
  getter opens = 0
  getter readers = [] of IO

  def open : IO
    @opens += 1
    io = IO::Memory.new(Bytes[255, 0, 0, 128], false)
    @readers << io
    io
  end
end

def pixel(image, x, y)
  values = image.pixels.to_a
  values[(y * image.width + x) * 4, 4]
end

describe Garnet::Metal::Renderer do
  it "allocates mipmapped textures in the image's colour-space format" do
    renderer = Garnet::Metal::Renderer.new
    begin
      {G::ColorSpace::Linear, G::ColorSpace::SRGB}.each do |space|
        texture = G::Texture.new(G::Image.new(300, 40, Bytes.new(300 * 40 * 4), color_space: space), mipmaps: true)
        handle = renderer.prepare(texture).handle.handle
        handle.mipmap_level_count.should eq(9)
        handle.pixel_format.should eq(space.srgb? ? ::Metal::PixelFormat::RGBA8Unorm_sRGB : ::Metal::PixelFormat::RGBA8Unorm)
      end
      renderer.max_anisotropy.should eq(16)
    ensure
      renderer.close
    end
  end

  it "reuses transient buffers across submissions and preserves the draw offsets" do
    renderer = Garnet::Metal::Renderer.new
    begin
      target = G::RenderTarget.new(4, 4)
      stream = G::StreamingTexture.new(1, 1, color_space: G::ColorSpace::Linear)
      material = G::Material.new(stream.region)
      mesh = Garnet::Graphics::Testing.quad
      draws = [G::Draw.new(mesh, material, transient: true), G::Draw.new(mesh, material, transient: true)]
      6.times do |i|
        color = Bytes[i.to_u8 * 30_u8, 64, 128, 255]
        stream.update(color)
        output = renderer.render(draws, target)
        pixel(renderer.readback(output), 2, 2).should eq(color.to_a)
        renderer.collect
        renderer.cached_resource_bytes.should be >= 262_144_i64
      end
      renderer.resident_cache_budget = 0_i64
      renderer.cached_resource_bytes.should eq(0_i64)
    ensure
      renderer.close
    end
  end

  it "uploads a StreamingTexture's latest published pixels once per revision" do
    renderer = Garnet::Metal::Renderer.new
    begin
      stream = G::StreamingTexture.new(1, 1, color_space: G::ColorSpace::Linear)
      target = G::RenderTarget.new(4, 4)
      stream.update(Bytes[255, 0, 0, 255])
      first = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(stream.region))], target)
      pixel(renderer.readback(first), 2, 2).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      native = renderer.prepare(stream.texture)
      native.stream_revision.should eq(stream.revision)
      stream.write { |pixels| pixels.copy_from(Bytes[0, 255, 0, 255]) }
      second = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(stream.region))], target)
      pixel(renderer.readback(second), 2, 2).should eq([0_u8, 255_u8, 0_u8, 255_u8])
      renderer.prepare(stream.texture).should be(native)
      renderer.cached_texture_count.should be > 0
    ensure
      renderer.close
    end
  end

  it "prepares once, releases readers and retains native output across eviction" do
    renderer = Garnet::Metal::Renderer.new
    begin
      source = CountedSource.new
      info = G::ImageInfo.new(1, 1, color_space: G::ColorSpace::Linear)
      texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
      source.opens.should eq(0)
      native = texture.to_gpu(renderer)
      texture.to_gpu(renderer).same?(native).should be_true
      source.opens.should eq(1)
      source.readers.all?(&.closed?).should be_true
      draw = G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(G::TextureRegion.new(texture)))
      output = renderer.render([draw], G::RenderTarget.new(8, 8))
      output.resource.source.should be_a(G::NativeTextureSource)
      pixel(renderer.readback(output), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      held = output.to_gpu(renderer)
      renderer.evict
      output.to_gpu(renderer).same?(held).should be_true
      reused = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(G::TextureRegion.new(output)))], G::RenderTarget.new(8, 8))
      pixel(renderer.readback(reused), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      blank = renderer.render([] of G::Draw, G::RenderTarget.new(8, 8))
      pixel(renderer.readback(blank), 4, 4).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      pixel(renderer.readback(output), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      renderer.collect
      other = Garnet::Metal::Renderer.new
      begin
        expect_raises(G::IncompatibleDevice) { output.to_gpu(other) }
      ensure
        other.close
      end
    ensure
      renderer.close
    end
    renderer.close
    expect_raises(Exception, /closed/) { renderer.render([] of G::Draw, G::RenderTarget.new(1, 1)) }
  end

  it "shares unchanged mesh streams and respects padded top-left image rows" do
    renderer = Garnet::Metal::Renderer.new
    begin
      image = G::Image.new(1, 2, Bytes[255, 0, 0, 255, 9, 9, 9, 9, 0, 0, 255, 255, 9, 9, 9, 9], row_stride: 8)
      texture = G::Texture.new(image)
      mesh = Garnet::Graphics::Testing.quad
      draw = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(texture)))
      result = renderer.readback(renderer.render([draw], G::RenderTarget.new(8, 8)))
      pixel(result, 4, 0).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(result, 4, 7).should eq([0_u8, 0_u8, 255_u8, 255_u8])
      renderer.cached_stream_count.should eq(3)
      draw.mesh = mesh.with_positions(G::Stream(Float32).new(mesh.positions.map { |v| v * 0.5_f32 }))
      result = renderer.readback(renderer.render([draw], G::RenderTarget.new(8, 8)))
      pixel(result, 0, 0).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      renderer.cached_stream_count.should eq(4)
    ensure
      renderer.close
    end
  end
end

class TruncatedSource < Garnet::Content::Source
  getter readers = [] of IO

  def open : IO
    io = IO::Memory.new(Bytes[1, 2], false)
    @readers << io
    io
  end
end

describe "Metal failure recovery" do
  it "closes failed readers, leaves no cached texture and accepts the next render" do
    renderer = Garnet::Metal::Renderer.new
    begin
      source = TruncatedSource.new
      info = G::ImageInfo.new(1, 1)
      texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
      expect_raises(IO::EOFError) { texture.to_gpu(renderer) }
      source.readers.all?(&.closed?).should be_true
      renderer.cached_texture_count.should eq(0)
      expect_raises(Exception, /limit/) do
        renderer.render([] of G::Draw, G::RenderTarget.new(16385, 1))
      end
      output = renderer.render([] of G::Draw, G::RenderTarget.new(2, 2))
      pixel(renderer.readback(output), 0, 0).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      renderer.close
      expect_raises(Exception, /closed/) { output.to_gpu(renderer) }
    ensure
      renderer.close
    end
  end
end

describe "Metal 3D rendering" do
  it "selects a custom fragment program per material and binds its parameters" do
    renderer = Garnet::Metal::Renderer.new
    begin
      custom = G::Fragment3D.new(MetalSpecShaders::ParameterColor::PARAMETER_COLOR_FRAGMENT,
        MetalSpecShaders::ParameterColor::ParameterColorParameters)
      blue = MetalSpecShaders::ParameterColor::ParameterColorParameters.new
      blue.color = StaticArray[0_f32, 0_f32, 1_f32, 1_f32]
      matrix = Garnet::Math::Mat4
      left = matrix.identity.translate(-1_f32, 1_f32, -1_f32).scale(1_f32, 2_f32, 1_f32)
      mesh = G::Mesh3D::PLANE
      draws = [
        G::Draw3D.new(mesh, left, material: G::Material3D.new(program: custom, parameters: G::ShaderParameters.new(blue))),
        G::Draw3D.new(mesh, left.translate(1_f32, 0_f32, 0_f32), material: G::Material3D.new(unlit: true)),
      ]
      frame = G::Frame3D.new(draws, matrix.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32), G::RenderTarget.new(16, 16))
      image = renderer.readback(renderer.render(frame))
      pixel(image, 4, 8).should eq([0_u8, 0_u8, 255_u8, 255_u8])
      pixel(image, 12, 8).should eq([255_u8, 255_u8, 255_u8, 255_u8])
    ensure
      renderer.close
    end
  end

  it "samples per-draw textures and uses the material's alpha and depth policy" do
    renderer = Garnet::Metal::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      mesh = G::Mesh3D.new(
        G::Stream(Float32).new([-1_f32, -1_f32, 0_f32, 1_f32, -1_f32, 0_f32,
                                1_f32, 1_f32, 0_f32, -1_f32, 1_f32, 0_f32]),
        G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
        uvs: G::Stream(Float32).new([0_f32, 1_f32, 1_f32, 1_f32, 1_f32, 0_f32, 0_f32, 0_f32]))
      rgba = Bytes[255, 0, 0, 0, 255, 0, 0, 255]
      texture = G::Texture.new(G::Image.new(2, 1, rgba, color_space: G::ColorSpace::Linear))
      background = G::Material3D.new(tint: Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32), unlit: true)
      mask = G::Material3D.new(texture: texture, unlit: true, alpha: :cutout)
      translucent = G::Material3D.new(tint: Garnet::Color.new(0_f32, 1_f32, 0_f32, 0.5_f32), unlit: true, alpha: :blend)
      draws = [
        G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, -3_f32), material: background),
        G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, -2_f32), material: mask),
        G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, -1_f32), material: translucent),
      ]
      camera = matrix.orthographic(4_f32, 4_f32, 0.1_f32, 10_f32)
      image = renderer.readback(renderer.render(G::Frame3D.new(draws, camera, G::RenderTarget.new(32, 32))))
      pixel(image, 12, 16).should eq([0_u8, 128_u8, 128_u8, 255_u8])
      pixel(image, 20, 16).should eq([128_u8, 128_u8, 0_u8, 255_u8])
    ensure
      renderer.close
    end
  end

  it "uses perspective and depth to resolve opaque meshes in either submission order" do
    renderer = Garnet::Metal::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      camera = matrix.perspective((Math::PI / 2).to_f32, 1_f32, 0.1_f32, 20_f32)
      mesh = G::Mesh3D.new(
        G::Stream(Float32).new([-1_f32, -1_f32, 0_f32, 1_f32, -1_f32, 0_f32,
                                1_f32, 1_f32, 0_f32, -1_f32, 1_f32, 0_f32]),
        G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]))
      red = Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)
      blue = Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32)
      green = Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32)
      near = G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, -2_f32), red)
      far = G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, -4_f32).scale(3_f32, 3_f32), blue)
      behind_camera = G::Draw3D.new(mesh, matrix.identity.translate(0_f32, 0_f32, 1_f32), green)
      target = G::RenderTarget.new(64, 64)

      [[near, far, behind_camera], [far, behind_camera, near]].each do |draws|
        image = renderer.readback(renderer.render_3d(draws, target, camera))
        center = pixel(image, 32, 32)
        center[0].should be > 80
        center[1, 3].should eq([0_u8, 0_u8, 255_u8])
        edge = pixel(image, 52, 32)
        edge[0, 2].should eq([0_u8, 0_u8])
        edge[2].should be > 80
        pixel(image, 2, 32).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      end

      # The next pass clears depth even when reusing the same extent.
      far_only = renderer.readback(renderer.render_3d([far], target, camera))
      pixel(far_only, 32, 32)[2].should be > 80

      # A material program discards the near quad's left half, uncovering the far one.
      cutout = G::Fragment3D.new(MetalSpecShaders::LeftCutout::LEFT_CUTOUT_FRAGMENT)
      half = G::Draw3D.new(near.mesh, near.transform, material: G::Material3D.new(tint: red, program: cutout))
      backdrop = G::Draw3D.new(far.mesh, far.transform, material: G::Material3D.new(tint: blue, unlit: true))
      image = renderer.readback(renderer.render_3d([half, backdrop], target, camera))
      pixel(image, 24, 32).should eq([0_u8, 0_u8, 255_u8, 255_u8])
      pixel(image, 40, 32).should eq([0_u8, 255_u8, 0_u8, 255_u8])
    ensure
      renderer.close
    end
  end
  it "draws outline shells at a constant pixel width and contour lines from depth" do
    renderer = Garnet::Metal::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      stream = G::Stream(Float32)
      camera = matrix.perspective((Math::PI / 2).to_f32, 2_f32, 0.1_f32, 50_f32)
      corners = [-1_f32, -1_f32, 0_f32, 1_f32, -1_f32, 0_f32, 1_f32, 1_f32, 0_f32, -1_f32, 1_f32, 0_f32]
      indices = G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
      square = G::Mesh3D.new(stream.new(corners), indices, normals: stream.new(corners))
      target = G::RenderTarget.new(160, 80)
      plain = G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), unlit: true)
      shell = G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), unlit: true, outline_pixels: 2)
      lit = ->(image : G::Image) { (0...160).count { |x| pixel(image, x, 40)[0] > 128 } }
      {-3_f32, -12_f32}.each do |z|
        at = matrix.identity.translate(0_f32, 0_f32, z)
        widths = {plain, shell}.map do |material|
          lit.call(renderer.readback(renderer.render_3d([G::Draw3D.new(square, at, material: material)], target, camera, outline_scale: 2)))
        end
        (widths[1] - widths[0]).should be_close(8, 1)
      end
      wall = G::Draw3D.new(G::Mesh3D.new(stream.new(corners.map_with_index { |v, i| i % 3 == 2 ? v : v * 60 }), indices),
        matrix.identity.translate(0_f32, 0_f32, -20_f32), material: G::Material3D.new(unlit: true))
      near = G::Draw3D.new(square, matrix.identity.translate(0_f32, 0_f32, -3_f32), material: G::Material3D.new(unlit: true))
      edges = {G::Edges3D.new(contour_pixels: 2), camera.inverse?.not_nil!}
      image = renderer.readback(renderer.render_3d([wall, near], target, camera, edges: edges))
      (0...160).count { |x| pixel(image, x, 40)[0] < 60 }.should be_close(4, 1)
    ensure
      renderer.close
    end
  end
end

describe "Metal 3D multisampling" do
  it "multisamples 3D frames at 4x and resolves depth for SSAO, edge lines and soft depth" do
    renderer = Garnet::Metal::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      stream = G::Stream(Float32)
      channel = ->(image : G::Image, offset : Int32) do
        (0...image.height).flat_map { |y| (0...image.width).map { |x| image.pixels[y * image.row_stride + x * 4 + offset].to_i } }
      end
      ortho = matrix.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32)
      tilted = matrix.identity.translate(0_f32, 0_f32, -2_f32).rotate_z(0.37_f32).translate(-0.5_f32, 0.5_f32, 0_f32)
      quad = G::Draw3D.new(G::Mesh3D::PLANE, tilted, material: G::Material3D.new(unlit: true))
      hard, smooth = {1, 4}.map do |msaa|
        channel.call(renderer.readback(renderer.render(G::Frame3D.new([quad], ortho, G::RenderTarget.new(32, 32, msaa: msaa)))), 3)
      end
      hard.all? { |alpha| alpha == 0 || alpha == 255 }.should be_true
      smooth.count { |alpha| 0 < alpha < 255 }.should be > 20
      smooth.zip(hard).count { |multi, single| (multi == 0 || multi == 255) && multi != single }.should eq(0)

      # SSAO and edge lines over a floor meeting a wall read a resolve of the multisampled depth.
      eye = Garnet::Math::Vec3.new(0_f32, 1.5_f32, 1_f32)
      camera = matrix.perspective((Math::PI / 3).to_f32, 1_f32, 0.2_f32, 30_f32) *
               matrix.look_at(eye, Garnet::Math::Vec3.new(0_f32, -0.5_f32, -4_f32), Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      indices = G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
      floor = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, -1_f32, 2_f32, -8_f32, -1_f32, 2_f32]), indices)
      wall = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, 5_f32, -4_f32, -8_f32, 5_f32, -4_f32]), indices)
      white = G::Material3D.new(unlit: true)
      scene = [G::Draw3D.new(floor, material: white), G::Draw3D.new(wall, material: white)]
      ssao = G::SSAO3D.new(radius: 1.5_f32, intensity: 1.1_f32, bias: 0.03_f32, samples: 12)
      edges = G::Edges3D.new(contour_pixels: 1, crease_pixels: 1, crease_angle: 45)
      single, multi = {1, 4}.map do |msaa|
        frame = G::Frame3D.new(scene, camera, G::RenderTarget.new(48, 48, msaa: msaa), Garnet::Color::BLACK, eye: eye, ssao: ssao, edges: edges)
        channel.call(renderer.readback(renderer.render(frame)), 0)
      end
      multi.min.should be < 200
      multi[48 * 6 + 24].should be > 240
      (single.zip(multi).sum { |low, high| (low - high).abs } / single.size.to_f).should be < 8.0

      # A soft blended quad feathers where it meets an opaque ramp, from resolved scene depth.
      ramp = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -2_f32, 2_f32, -2_f32, -8_f32, 2_f32, 2_f32, -8_f32, -2_f32, 2_f32, -2_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32), unlit: true))
      soft = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -3_f32, 2_f32, -2_f32, -3_f32, 2_f32, 2_f32, -3_f32, -2_f32, 2_f32, -3_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), alpha: :blend, unlit: true, soft_depth: 2_f32))
      feathered = channel.call(renderer.readback(renderer.render(G::Frame3D.new([ramp, soft], matrix.orthographic(4_f32, 4_f32, 0.1_f32, 20_f32),
        G::RenderTarget.new(64, 64, msaa: 4), Garnet::Color::BLACK))), 0)
      feathered[64 * 32 + 13].should be < 60
      feathered[64 * 32 + 54].should eq(255)
    ensure
      renderer.close
    end
  end

  it "clips nested rectangular drawings with hardware scissor without scratch targets" do
    renderer = Garnet::Metal::Renderer.new
    begin
      renderer.transient_active_limit = 0_i64
      red = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)))
      end
      stops = [G::GradientStop.new(0_f32, Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32)),
               G::GradientStop.new(1_f32, Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32))]
      grad = G::LinearGradient.new(0_f32, 0_f32, 24_f32, 0_f32, stops)
      bg = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), gradient: grad))
      end
      inner = G::RectangleClipOp.new(red, G::RectangleClip.new(12_f32, 12_f32), Garnet::Math::Mat4.identity.translate(8_f32, 6_f32))
      outer = G::RectangleClipOp.new(G::Drawing.adopt([inner.as(G::DrawingOp)]), G::RectangleClip.new(16_f32, 16_f32), Garnet::Math::Mat4.identity)
      drawing = G::Drawing.adopt([G::PictureOp.new(bg).as(G::DrawingOp), outer.as(G::DrawingOp)])
      image = renderer.readback(renderer.render(drawing, G::RenderTarget.new(24, 24), samples: 1))
      pixel(image, 10, 10).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(image, 15, 15).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(image, 18, 10)[0].should eq(0_u8)
      pixel(image, 2, 2)[2].should be > 150_u8
    ensure
      renderer.close
    end
  end

  it "accounts for 16 KiB Metal buffer pages and queues ephemeral 2D batch streams for release" do
    renderer = Garnet::Metal::Renderer.new
    begin
      mat = G::Material.new(G::TextureRegion.new(G::Drawing.white), tint: Garnet::Color::WHITE)
      drawing = G::Drawing.record do |canvas|
        4.times do |i|
          canvas.save do
            canvas.translate(i * 4_f32, 0_f32)
            canvas.scale(3_f32, 3_f32)
            canvas.draw_mesh(G::Drawing::QUAD, mat)
          end
        end
      end
      renderer.render(drawing, G::RenderTarget.new(32, 32), samples: 1)
      # Three ephemeral CPU streams share the page-aligned Metal upload pool.
      renderer.pending_releases.should eq(3)
      renderer.cached_resource_bytes.should be >= 3_i64 * 16_384_i64
    ensure
      renderer.close
    end
  end

  it "pre-decodes uncached 3D textures through parallel_for including padded row strides" do
    renderer = Garnet::Metal::Renderer.new
    begin
      batches = [] of Int32
      renderer.parallel_for = ->(count : Int32, body : Proc(Int32, Nil)) do
        batches << count
        count.times { |idx| body.call(idx) }
      end

      # Build two distinct textures: one tightly packed (64x4) and one with padded row_stride (4x4, stride 24)
      packed_pixels = Bytes.new(64 * 4 * 4)
      (64 * 4).times do |i|
        packed_pixels[i * 4] = 255_u8
        packed_pixels[i * 4 + 3] = 255_u8
      end
      red_tex = G::Texture.new(G::Image.new(64, 4, packed_pixels), mipmaps: true)

      padded_stride = 24
      padded_pixels = Bytes.new(padded_stride * 4, 0_u8)
      4.times do |y|
        4.times do |x|
          off = y * padded_stride + x * 4
          padded_pixels[off + 1] = 255_u8
          padded_pixels[off + 3] = 255_u8
        end
      end
      green_tex = G::Texture.new(G::Image.new(4, 4, padded_pixels, row_stride: padded_stride))

      matrix = Garnet::Math::Mat4
      ortho = matrix.orthographic(4_f32, 2_f32, 0.1_f32, 10_f32)
      left = G::Draw3D.new(G::Mesh3D::PLANE, matrix.identity.translate(-1_f32, 0_f32, -2_f32),
        material: G::Material3D.new(texture: red_tex, unlit: true))
      right = G::Draw3D.new(G::Mesh3D::PLANE, matrix.identity.translate(1_f32, 0_f32, -2_f32),
        material: G::Material3D.new(texture: green_tex, unlit: true))
      target = G::RenderTarget.new(64, 32)

      img = renderer.readback(renderer.render_3d([left, right], target, ortho))
      batches.should eq([2])
      pixel(img, 16, 16)[0].should be > 200_u8
      pixel(img, 16, 16)[1].should eq(0_u8)
      pixel(img, 48, 16)[1].should be > 200_u8
      pixel(img, 48, 16)[0].should eq(0_u8)

      # Second frame finds both textures cached and skips parallel_for
      renderer.render_3d([left, right], target, ortho)
      batches.should eq([2])
    ensure
      renderer.close
    end
  end

  it "aborts parallel 3D texture prewarm immediately when request_abort is called" do
    renderer = Garnet::Metal::Renderer.new
    begin
      batches = 0
      renderer.parallel_for = ->(count : Int32, body : Proc(Int32, Nil)) do
        batches += 1
        renderer.request_abort
        count.times { |idx| body.call(idx) }
      end

      matrix = Garnet::Math::Mat4
      ortho = matrix.orthographic(4_f32, 2_f32, 0.1_f32, 10_f32)
      draws = (0...8).map do |index|
        pixels = Bytes.new(4 * 4 * 4, 255_u8)
        tex = G::Texture.new(G::Image.new(4, 4, pixels))
        G::Draw3D.new(G::Mesh3D::PLANE, matrix.identity.translate(index.to_f32 * 0.2_f32, 0_f32, -2_f32),
          material: G::Material3D.new(texture: tex, unlit: true))
      end
      target = G::RenderTarget.new(32, 32)

      expect_raises(Garnet::Metal::AbortedError) do
        renderer.render_3d(draws, target, ortho)
      end
      renderer.aborted?.should be_true
      # Only the first batch started before abort stopped the loop (not all 8 textures)
      batches.should eq(1)
    ensure
      renderer.close
    end
  end
end
