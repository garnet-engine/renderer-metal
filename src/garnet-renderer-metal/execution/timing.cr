module Garnet::Metal::Execution
  class Device
    # Samples in the counter sample buffer: four per timed render pass
    # (start/end of vertex and start/end of fragment stages).
    TIMING_SAMPLES   = 4096
    SAMPLES_PER_PASS =    4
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
    # GPU ticks to nanoseconds, calibrated against the CPU monotonic clock.
    @calibration : Tuple(UInt64, UInt64)?
    @calibration_ticks : Int64 = 0_i64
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
        @timed.each do |entry|
          entry.command.close unless @pending.any?(&.same?(entry.command)) || @presents.any?(&.same?(entry.command))
        end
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

    private def timed_holding?(command : M::CommandBuffer) : Bool
      !@timed.empty? && @timed.any?(&.command.same?(command))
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
        if status.error?
          entry.command.close unless @pending.any?(&.same?(entry.command)) || @presents.any?(&.same?(entry.command))
          next
        end
        resolve_command(entry)
        entry.command.close unless @pending.any?(&.same?(entry.command)) || @presents.any?(&.same?(entry.command))
      end
      frame_done = @resolved_frame < @timing_frame && @timed.first?.try(&.frame) != @resolved_frame
      publish_resolved if frame_done
    end

    # Adds *entry*'s passes to the frame being resolved, joining consecutive
    # passes of one name (the raw and blur halves of SSAO) into one.
    private def resolve_command(entry : TimedCommand) : Nil
      last = nil.as(String?)
      entry.passes.each do |timed|
        milliseconds, vertex_ms, fragment_ms, start_ns = pass_timings(entry.command, timed)
        if timed.name == last
          joined = @resolved.pop
          milliseconds += joined.milliseconds
          vertex_ms = sum_optional(joined.vertex_milliseconds, vertex_ms)
          fragment_ms = sum_optional(joined.fragment_milliseconds, fragment_ms)
          start_ns = joined.start_ns || start_ns
        end
        @resolved << Graphics::GPUPassTiming.new(timed.name, milliseconds,
          vertex_milliseconds: vertex_ms, fragment_milliseconds: fragment_ms, start_ns: start_ns)
        last = timed.name
      end
    end

    private def sum_optional(left : Float64?, right : Float64?) : Float64?
      return left + right if left && right
      left || right
    end

    private def publish_resolved : Nil
      return if @resolved.empty?
      @timings.try(&.publish(@resolved))
      @resolved = [] of Graphics::GPUPassTiming
    end

    private def pass_timings(command : M::CommandBuffer, timed : TimedPass) : Tuple(Float64, Float64?, Float64?, Int64?)
      if timed.sample < 0
        gpu_start = command.gpu_start_time
        total = {command.gpu_end_time - gpu_start, 0.0}.max * 1000.0
        start_ns = gpu_start > 0.0 ? (gpu_start * 1_000_000_000.0).to_i64 : nil
        return {total, nil, nil, start_ns}
      end
      vs, ve, fs, fe = read_samples(timed.sample)
      return {0.0, nil, nil, nil} if vs == SAMPLE_ERROR || fe == SAMPLE_ERROR || vs == 0 || fe <= vs
      scale = @nanoseconds_per_tick / 1_000_000.0
      total = (fe - vs).to_f64 * scale
      vertex = (ve != SAMPLE_ERROR && ve > vs) ? (ve - vs).to_f64 * scale : nil
      fragment = (fs != SAMPLE_ERROR && fe > fs) ? (fe - fs).to_f64 * scale : nil
      start_ns = if cal = @calibration
                   gpu_delta = vs.to_i64 &- cal[1].to_i64
                   @calibration_ticks + (gpu_delta.to_f64 * @nanoseconds_per_tick).to_i64
                 end
      {total, vertex, fragment, start_ns}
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

    # Points *pass*'s vertex and fragment stage boundaries at the next four
    # free slots and returns the first.
    private def attach_samples(pass : M::RenderPassDescriptor) : Int32
      index = @sample_cursor
      @sample_cursor = (@sample_cursor + SAMPLES_PER_PASS) % TIMING_SAMPLES
      wait_for_sample(index)
      attachment = pass.sample_buffer_attachments.object_at_indexed_subscript(0_u64)
      attachment.sample_buffer = @sample_buffer
      attachment.start_of_vertex_sample_index = index.to_u64
      attachment.end_of_vertex_sample_index = (index + 1).to_u64
      attachment.start_of_fragment_sample_index = (index + 2).to_u64
      attachment.end_of_fragment_sample_index = (index + 3).to_u64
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

    private def read_samples(index : Int32) : Tuple(UInt64, UInt64, UInt64, UInt64)
      buffer = @sample_buffer || return {SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR}
      data = buffer.resolve_counter_range(::LibMetal::Range.new(location: index.to_u64, length: SAMPLES_PER_PASS.to_u64)) ||
             return {SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR}
      return {SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR, SAMPLE_ERROR} if data.send("length", UInt64) < (SAMPLES_PER_PASS * 8)
      values = data.send("bytes", Pointer(Void)).as(UInt64*)
      recalibrate
      {values[0], values[1], values[2], values[3]}
    end

    # Records a CPU/GPU timestamp pair; later pairs give the GPU tick length.
    # Apple GPUs tick in nanoseconds, the starting assumption.
    private def calibrate : Nil
      cpu = 0_u64
      gpu = 0_u64
      @calibration_ticks = Crystal::System::Time.ticks.to_i64!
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
