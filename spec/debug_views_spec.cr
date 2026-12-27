require "spec"
require "garnet-graphics-testing/vertex_shift"
require "../src/garnet-renderer-metal"
require "./fixtures/*"

private alias G = Garnet::Graphics
private alias Mat4 = Garnet::Math::Mat4
private alias Vec3 = Garnet::Math::Vec3

# A 2×2 quad in the XZ plane facing +Y, centred on the origin.
private UP_QUAD = G::Mesh3D.new(
  G::Stream(Float32).new([-1_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32, 0_f32, -1_f32, -1_f32, 0_f32, -1_f32]),
  G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
  normals: G::Stream(Float32).new([0_f32, 1_f32, 0_f32] * 4))

# Looks straight down from +Y, with -Z toward the top of the image.
private def top_down_camera(size = 2_f32) : Mat4
  Mat4.orthographic(size, size, 0.1_f32, 20_f32) *
    Mat4.look_at(Vec3.new(0_f32, 10_f32, 0_f32), Vec3.new(0_f32, 0_f32, 0_f32), Vec3.new(0_f32, 0_f32, -1_f32))
end

private def debug_pixel(image : G::Image, x : Int32, y : Int32) : Array(Int32)
  values = image.pixels.to_a
  values[(y * image.width + x) * 4, 4].map(&.to_i)
end

private def render_view(renderer, draws, view : G::DebugView3D, size = 2_f32, pixels = 16) : G::Image
  frame = G::Frame3D.new(draws, top_down_camera(size), G::RenderTarget.new(pixels, pixels), debug_view: view)
  renderer.readback(renderer.render(frame))
end

private def with_renderer(&)
  renderer = Garnet::Metal::Renderer.new
  begin
    yield renderer
  ensure
    renderer.close
  end
end

describe "Metal debug views" do
  it "keeps per-draw vertex offsets in debug and auxiliary passes" do
    renderer = Garnet::Metal::Renderer.new
    begin
      Garnet::Graphics::Testing.vertex_shift_frames.each do |pass, frame|
        image = renderer.readback(renderer.render(frame))
        pixels = image.pixels.to_a
        clear = pixels[0, 4]
        covered = [4, 16, 28].map { |x| pixels[16 * image.row_stride + x * 4, 4] != clear }
        covered.should eq([true, false, true]), "#{pass} coverage was #{covered}"
      end
    ensure
      renderer.close
    end
  end

  it "shades an up-facing plane with its world-space normal" do
    with_renderer do |renderer|
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: G::Material3D.new(tint: Garnet::Color.new(0.2_f32, 0.1_f32, 0.9_f32)))]
      red, green, blue, alpha = debug_pixel(render_view(renderer, draws, :normals), 8, 8)
      red.should be_close(128, 2)
      green.should eq(255)
      blue.should be_close(128, 2)
      alpha.should eq(255)
    end
  end

  it "ignores custom fragment programs and shows albedo unlit" do
    with_renderer do |renderer|
      # The program alone would paint the quad blue.
      program = G::Fragment3D.new(MetalSpecShaders::ParameterColor::PARAMETER_COLOR_FRAGMENT,
        MetalSpecShaders::ParameterColor::ParameterColorParameters)
      blue = MetalSpecShaders::ParameterColor::ParameterColorParameters.new
      blue.color = StaticArray[0_f32, 0_f32, 1_f32, 1_f32]
      material = G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32), program: program,
        parameters: G::ShaderParameters.new(blue))
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: material)]
      debug_pixel(render_view(renderer, draws, :lit), 8, 8).should eq([0, 0, 255, 255])
      debug_pixel(render_view(renderer, draws, :albedo), 8, 8).should eq([255, 0, 0, 255])
    end
  end

  it "adds every layer in the overdraw view, with no depth test" do
    with_renderer do |renderer|
      material = G::Material3D.new
      # Two quads, the second shifted right and below the first: they overlap
      # on the right half of the first.
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: material),
               G::Draw3D.new(UP_QUAD, Mat4.identity.translate(1_f32, -1_f32, 0_f32), material: material)]
      image = render_view(renderer, draws, :overdraw, size: 4_f32)
      single = debug_pixel(image, 5, 8)
      double = debug_pixel(image, 9, 8)
      single[0].should be > 0
      double[0].should be > single[0]
      double[0].should be_close(single[0] * 2, 2)
    end
  end

  it "draws only triangle edges in the wireframe view" do
    with_renderer do |renderer|
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity.scale(0.8_f32, 1_f32, 0.8_f32), material: G::Material3D.new(unlit: true))]
      solid = render_view(renderer, draws, :lit, pixels: 32)
      wire = render_view(renderer, draws, :wireframe, pixels: 32)
      covered = ->(image : G::Image) { (0...32 * 32).count { |index| image.pixels.to_a[index * 4 + 3] > 0 } }
      solid_count = covered.call(solid)
      wire_count = covered.call(wire)
      wire_count.should be > 0
      wire_count.should be < solid_count // 2
      # Off the diagonal and edges, inside the quad: filled when solid, empty as wireframe.
      debug_pixel(solid, 10, 20)[3].should eq(255)
      debug_pixel(wire, 10, 20)[3].should eq(0)
    end
  end
end

describe "Metal GPU timings" do
  it "keeps a nested preview separate from UI timings and subsequent scene draws" do
    with_renderer do |renderer|
      timings = renderer.gpu_timings.should_not be_nil
      timings.enabled = true
      frame = G::Frame3D.new([G::Draw3D.new(UP_QUAD)], top_down_camera, G::RenderTarget.new(16, 16))
      frame.profile_label = "material.preview.17"
      drawing = G::Drawing.record do |canvas|
        canvas.draw_view(frame, Garnet::Math::Rect.new(0_f32, 0_f32, 16_f32, 16_f32))
      end
      6.times do
        renderer.with_pass_hint("editor.ui") { renderer.readback(renderer.render(drawing, frame.target, samples: 1)) }
      end
      _, passes = timings.snapshot
      passes.count(&.name.==("material.preview.17")).should eq(1)
      passes.map(&.name).should contain("2d")
      frame.profile_label = nil
      6.times { renderer.readback(renderer.render(frame)) }
      timings.latest.map(&.name).should eq(["scene"])
    end
  end

  it "times the scene pass once enabled" do
    with_renderer do |renderer|
      timings = renderer.gpu_timings.should_not be_nil
      timings.enabled = true
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: G::Material3D.new)]
      frame = G::Frame3D.new(draws, top_down_camera, G::RenderTarget.new(16, 16))
      6.times { renderer.readback(renderer.render(frame)) }
      timings.frames.should be > 0
      scene = timings.latest.find { |pass| pass.name == "scene" }.should_not be_nil
      scene.milliseconds.should be >= 0
    end
  end

  it "times SSAO and edge lines as their own passes" do
    with_renderer do |renderer|
      timings = renderer.gpu_timings.should_not be_nil
      timings.enabled = true
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: G::Material3D.new)]
      frame = G::Frame3D.new(draws, top_down_camera, G::RenderTarget.new(16, 16), edges: G::Edges3D.new, ssao: G::SSAO3D.new)
      6.times { renderer.readback(renderer.render(frame)) }
      names = timings.latest.map(&.name)
      names.should eq(["scene", "ssao", "edges", "scene"])
      frame.profile_label = "material.preview.18"
      6.times { renderer.readback(renderer.render(frame)) }
      timings.latest.map(&.name).should eq(["material.preview.18", "ssao", "edges", "material.preview.18"])
      timings.latest.all? { |pass| pass.milliseconds >= 0 }.should be_true
    end
  end

  it "measures nothing while disabled" do
    with_renderer do |renderer|
      timings = renderer.gpu_timings.should_not be_nil
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: G::Material3D.new)]
      frame = G::Frame3D.new(draws, top_down_camera, G::RenderTarget.new(16, 16))
      4.times { renderer.readback(renderer.render(frame)) }
      timings.latest.should be_empty
      timings.frames.should eq(0)
    end
  end

  it "clears its timings once disabled" do
    with_renderer do |renderer|
      timings = renderer.gpu_timings.should_not be_nil
      timings.enabled = true
      draws = [G::Draw3D.new(UP_QUAD, Mat4.identity, material: G::Material3D.new)]
      frame = G::Frame3D.new(draws, top_down_camera, G::RenderTarget.new(16, 16))
      4.times { renderer.readback(renderer.render(frame)) }
      timings.latest.should_not be_empty
      timings.enabled = false
      renderer.readback(renderer.render(frame))
      timings.latest.should be_empty
    end
  end
end
