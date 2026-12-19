from evaluation import memory


def _sampler(readings):
    values = iter(readings)
    return memory.PeakSampler(lambda: next(values), scope="process", source="test", interval=60)


def test_peak_is_the_maximum_of_valid_process_readings():
    sampler = _sampler([100.0, 900.0, 400.0, 500.0])
    with sampler:
        sampler.sample()
        sampler.sample()
    result = sampler.result()
    assert result["peakMb"] == 900.0 and result["scope"] == "process" and result["complete"] is True
    assert result["samples"] == 4


def test_any_unavailable_reading_makes_the_measurement_incomplete():
    sampler = _sampler([100.0, None, 300.0])
    with sampler:
        sampler.sample()
    result = sampler.result()
    assert result["complete"] is False and result["peakMb"] == 300.0


def test_never_available_gives_no_peak():
    sampler = _sampler([None, None])
    with sampler:
        pass
    assert sampler.result()["peakMb"] is None and sampler.result()["complete"] is False


def test_sampler_takes_a_reading_at_start_and_stop_even_for_a_short_run():
    sampler = _sampler([1.0, 2.0])
    with sampler:
        pass
    assert sampler.result()["samples"] == 2


def test_result_declares_scope_and_source():
    sampler = memory.PeakSampler(lambda: 1.0, scope="whole_gpu", source="nvidia-smi", interval=60)
    with sampler:
        pass
    assert (sampler.result()["scope"], sampler.result()["source"]) == ("whole_gpu", "nvidia-smi")


def test_process_probe_reads_only_the_requested_pid():
    out = "111, 500\n222, 1500\n"
    assert memory.parse_process_memory(out, 222) == 1500.0
    assert memory.parse_process_memory(out, 333) is None


def test_process_probe_treats_not_available_as_unmeasured():
    assert memory.parse_process_memory("222, [N/A]\n", 222) is None
    assert memory.parse_process_memory("", 222) is None
    assert memory.parse_process_memory("garbage", 222) is None