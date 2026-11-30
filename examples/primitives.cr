require "../src/garnet-renderer-metal"
require "appkit"

alias G = Garnet::Graphics

# The same backend-neutral values used by an OpenGL application.
texture = G::Texture.new(G::Image.new(2, 2, Bytes[
  255, 90, 30, 255, 40, 220, 180, 255,
  60, 100, 255, 255, 230, 200, 60, 255,
]))
mesh = G::Mesh.new(
  G::Stream(Float32).new([-1_f32, 1_f32, -1_f32, -1_f32, 1_f32, 1_f32, 1_f32, -1_f32]),
  G::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
  G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]))
material = G::Material.new(G::TextureRegion.new(texture))
limit = ENV["GARNET_EXAMPLE_FRAMES"]?.try(&.to_i)
frames = 0
AppKit::MetalWindow.open(720, 480, "Garnet • Metal primitives") do |window|
  renderer = Garnet::Metal::Renderer.new
  begin
    while window.poll_events
      width, height = window.framebuffer_size
      if width > 0 && height > 0
        transform = Garnet::Math::Mat4.identity.scale(0.5_f32 * height / width, 0.5_f32).rotate_z(frames * 0.01_f32)
        output = renderer.render([G::Draw.new(mesh, material, transform)], G::RenderTarget.new(width, height))
        native = output.to_gpu(renderer).handle
        window.present(native.handle)
        renderer.collect
        frames += 1
      end
      break if limit && frames >= limit
      sleep (1.0 / 60).seconds
    end
  ensure
    renderer.close
  end
end
puts "Presented #{frames} Metal frames"
