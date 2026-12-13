require "spec"
require "../src/garnet-renderer-metal"

private alias FrameGraphics = Garnet::Graphics

# Large intermediate GPU attachments don't count towards the Crystal
# allocator's collection threshold. The renderer must retire them even
# when the scene is static enough that a GC cycle never runs.
private def render_and_discard(renderer, size)
  target = FrameGraphics::RenderTarget.new(size, size)
  renderer.with_frame_targets do
    scene = renderer.render_3d([] of FrameGraphics::Draw3D, target, Garnet::Math::Mat4.identity)
    overlay = FrameGraphics::Drawing.record do |canvas|
      canvas.draw_image(FrameGraphics::TextureRegion.new(scene), size, size)
    end
    output = renderer.render(overlay, target, samples: 1)
    renderer.readback(output)
    renderer.prepare(scene).handle.close
  end
  renderer.evict
end

describe "Metal frame residency" do
  it "releases discarded scene and composite targets after completion, before a GC sweep" do
    renderer = Garnet::Metal::Renderer.new
    2.times { render_and_discard(renderer, 512) }
    GC.collect
    before = renderer.vram_bytes
    GC.disable
    begin
      16.times { render_and_discard(renderer, 512) }
      # Allow driver bookkeeping plus a few scratch textures. Retaining
      # either the 3D colour or composite per frame would grow by 16 MiB.
      (renderer.vram_bytes - before).should be < 6_i64 * 1024 * 1024
    ensure
      GC.enable
    end
  ensure
    renderer.try &.close
  end
end
