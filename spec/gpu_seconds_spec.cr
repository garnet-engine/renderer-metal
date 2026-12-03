require "spec"
require "../src/garnet-renderer-metal"
require "garnet-graphics-testing"

{% if flag?(:darwin) %}
  describe "Garnet::Metal::Renderer#gpu_seconds" do
    it "counts GPU time per renderer" do
      first = Garnet::Metal::Renderer.new
      second = Garnet::Metal::Renderer.new
      begin
        first.gpu_seconds.should eq(0.0)
        second.gpu_seconds.should eq(0.0)
        target = Garnet::Graphics::RenderTarget.new(64, 64)
        draw = Garnet::Graphics::Draw.new(Garnet::Graphics::Testing.quad, Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Texture.new(Garnet::Graphics::Image.new(1, 1, Bytes.new(4, 255_u8))))))
        3.times { first.readback(first.render([draw], target)) }
        first.gpu_seconds.should be > 0.0
        second.gpu_seconds.should eq(0.0)
        before = first.gpu_seconds
        second.readback(second.render([draw], target))
        second.gpu_seconds.should be > 0.0
        first.gpu_seconds.should eq(before)
      ensure
        second.close
        first.close
      end
    end
  end
{% end %}
