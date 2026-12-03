module Garnet::Metal::Execution
  class Device
    # Samples in the counter sample buffer: two per timed render pass.
    TIMING_SAMPLES = 2048
    # `MTLCounterDontSample`: leaves a stage boundary unsampled.
    DONT_SAMPLE = UInt64::MAX
    # `MTLCounterErrorValue`: a sample the GPU could not take.
    SAMPLE_ERROR = UInt64::MAX

    # One timed render pass. *sample* is the first of its two counter
    # samples, or -1 when the pass has its command buffer to itself and is
    # timed by `GPUStartTime`/`GPUEndTime`.
    private record TimedPass, name : String, sample : Int32

    # A committed command buffer's timed passes and the frame they belong to.
    private record TimedCommand, command : M::CommandBuffer, passes : Array(TimedPass), frame : UInt64

    # The per-pass timings this device measures into, set by the renderer.
    setter timings : Graphics::GPUTimings?
    # Whether timings were measured at the last frame end (to clear them once
    # measuring stops).
    @timing_active = false
    # Counter sampling when the device samples timestamps at stage
    # boundaries; nil until first needed, false when unsupported.
    @counter_timing : Bool?
    @sample_buffer : M::CounterSampleBuffer?
    @sample_cursor = 0
    # Passes encoded into the command buffer not yet committed.
    @open_passes = [] of TimedPass
    # Committed command buffers whose timings have not resolved, oldest first.
    @timed = Deque(TimedCommand).new
    @timing_frame = 0_u64
    @resolved = [] of Graphics::GPUPassTiming
    @resolved_frame = 0_u64
    # GPU ticks to nanoseconds, calibrated against the CPU clock.
    @calibration : Tuple(UInt64, UInt64)?
    @nanoseconds_per_tick = 1.0

    # Whether passes are being timed.
    def timing? : Bool
      @timings.try(&.enabled?) || false
    end

    # Ends a frame of timed passes: the passes committed since the previous
    # call are published together once they all resolve. When timing has been
    # turned off, drops what was measured.
    def end_timing_frame : Nil
      timings = @timings || return
      if timings.enabled?
        @timing_active = true
        @timing_frame += 1
        resolve_timings
      elsif @timing_active
        @timing_active = false
        @timed.clear
        @open_passes.clear
        @resolved.clear
        @resolved_frame = @timing_frame
        timings.clear
      end
    end

    # Creates the render encoder for *pass* in *command*, timing it as *name*
    # when timing is on. Without counter sampling each timed pass needs its
    # own command buffer: *command* is committed and a fresh one returned
    # when it already holds a pass of another name.
    private def timed_encoder(command : M::CommandBuffer, pass : M::RenderPassDescriptor,
                              name : String?) : Tuple(M::CommandBuffer, M::RenderCommandEncoder)
      if name && timing?
        if counter_timing?
          @open_passes << TimedPass.new(name, attach_samples(pass))
        else
          if (open = @open_passes.first?) && open.name != name
            complete(command)
            command = @queue.command_buffer || raise Graphics::BackendError.new("Metal could not create a command buffer")
          end
          @open_passes << TimedPass.new(name, -1) if @open_passes.empty?
        end
      end
      encoder = command.render_command_encoder_with_descriptor(pass) ||
                raise Graphics::BackendError.new("Metal could not create a render encoder")
      {command, encoder}
    end

    # Hands the timed passes of *command* (just committed) to the resolver.
    private def track_timing(command : M::CommandBuffer) : Nil
      return if @open_passes.empty?
      @timed << TimedCommand.new(command, @open_passes, @timing_frame)
      @open_passes = [] of TimedPass
    end

    # Forgets passes of a command buffer that was never committed.
    private def drop_open_timing : Nil
      @open_passes.clear unless @open_passes.empty?
    end

    # Reads the timings of finished command buffers, publishing each frame
    # once all of its passes are back.
    private def resolve_timings : Nil
      while entry = @timed.first?
        status = entry.command.status
        break unless status.completed? || status.error?
        @timed.shift
        publish_resolved if entry.frame != @resolved_frame
        @resolved_frame = entry.frame
        next if status.error?
        resolve_command(entry)
      end
      frame_done = @resolved_frame < @timing_frame && @timed.first?.try(&.frame) != @resolved_frame
      publish_resolved if frame_done
    end

    # Adds *entry*'s passes to the frame being resolved, joining consecutive
    # passes of one name (the raw and blur halves of SSAO) into one.
    private def resolve_command(entry : TimedCommand) : Nil
      last = nil.as(String?)
      entry.passes.each do |timed|
        milliseconds = pass_milliseconds(entry.command, timed)
        if timed.name == last
          joined = @resolved.pop
          milliseconds += joined.milliseconds
        end
        @resolved << Graphics::GPUPassTiming.new(timed.name, milliseconds)
        last = timed.name
      end
    end

    private def publish_resolved : Nil
      return if @resolved.empty?
      @timings.try(&.publish(@resolved))
      @resolved = [] of Graphics::GPUPassTiming
    end

    private def pass_milliseconds(command : M::CommandBuffer, timed : TimedPass) : Float64
      if timed.sample < 0
        return {command.gpu_end_time - command.gpu_start_time, 0.0}.max * 1000.0
      end
      start, finish = read_samples(timed.sample)
      return 0.0 if start == SAMPLE_ERROR || finish == SAMPLE_ERROR || start == 0 || finish <= start
      (finish - start).to_f64 * @nanoseconds_per_tick / 1_000_000.0
    end

    # Whether render passes are timed with counter samples at stage
    # boundaries, creating the sample buffer the first time.
    private def counter_timing? : Bool
      enabled = @counter_timing
      return enabled unless enabled.nil?
      @counter_timing = make_sample_buffer
    end

    private def make_sample_buffer : Bool
      return false unless @device.supports_counter_sampling(M::CounterSamplingPoint::AtStageBoundary)
      sets = @device.counter_sets || return false
      set = (0_u64...sets.size).map { |index| sets[index] }.find { |candidate| candidate.name == "timestamp" }
      return false unless set
      descriptor = M::CounterSampleBufferDescriptor.new
      descriptor.counter_set = set
      descriptor.storage_mode = M::StorageMode::Shared
      descriptor.sample_count = TIMING_SAMPLES.to_u64
      @sample_buffer = @device.new_counter_sample_buffer_with_descriptor_error(descriptor, M::ObjectPointer(M::NativeError).null)
      return false unless @sample_buffer
      calibrate
      true
    end

    # Points *pass*'s start-of-vertex and end-of-fragment samples at the next
    # two free slots and returns the first.
    private def attach_samples(pass : M::RenderPassDescriptor) : Int32
      index = @sample_cursor
      @sample_cursor = (@sample_cursor + 2) % TIMING_SAMPLES
      wait_for_sample(index)
      attachment = pass.sample_buffer_attachments.object_at_indexed_subscript(0_u64)
      attachment.sample_buffer = @sample_buffer
      attachment.start_of_vertex_sample_index = index.to_u64
      attachment.end_of_vertex_sample_index = DONT_SAMPLE
      attachment.start_of_fragment_sample_index = DONT_SAMPLE
      attachment.end_of_fragment_sample_index = (index + 1).to_u64
      index
    end

    # Waits for (and resolves) the command buffer still writing sample
    # *index*, so a wrapped-around pass never overwrites unread samples.
    private def wait_for_sample(index : Int32) : Nil
      while (entry = @timed.first?) && entry.passes.any? { |timed| timed.sample == index }
        entry.command.wait_until_completed
        resolve_timings
      end
    end

    private def read_samples(index : Int32) : Tuple(UInt64, UInt64)
      buffer = @sample_buffer || return {SAMPLE_ERROR, SAMPLE_ERROR}
      data = buffer.resolve_counter_range(::LibMetal::Range.new(location: index.to_u64, length: 2_u64)) ||
             return {SAMPLE_ERROR, SAMPLE_ERROR}
      return {SAMPLE_ERROR, SAMPLE_ERROR} if data.send("length", UInt64) < 16
      values = data.send("bytes", Pointer(Void)).as(UInt64*)
      recalibrate
      {values[0], values[1]}
    end

    # Records a CPU/GPU timestamp pair; later pairs give the GPU tick length.
    # Apple GPUs tick in nanoseconds, the starting assumption.
    private def calibrate : Nil
      cpu = 0_u64
      gpu = 0_u64
      @device.sample_timestamps_gpu_timestamp(pointerof(cpu), pointerof(gpu))
      @calibration = {cpu, gpu}
      @nanoseconds_per_tick = 1.0
    end

    # Refines the GPU tick length from the calibration pair and a fresh one
    # (CPU timestamps are in nanoseconds), once at least 10 ms separate them.
    private def recalibrate : Nil
      first = @calibration || return
      cpu = 0_u64
      gpu = 0_u64
      @device.sample_timestamps_gpu_timestamp(pointerof(cpu), pointerof(gpu))
      cpu_elapsed = (cpu &- first[0]).to_f64
      gpu_elapsed = (gpu &- first[1]).to_f64
      return unless cpu_elapsed >= 10_000_000 && gpu_elapsed > 0
      @nanoseconds_per_tick = cpu_elapsed / gpu_elapsed
    end

    private def close_timing : Nil
      @timed.clear
      @open_passes.clear
      @sample_buffer.try(&.close)
      @sample_buffer = nil
    end
  end
end
