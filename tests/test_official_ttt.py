from measure_before_adapt_mri.official_ttt import _should_stop


def test_self_validation_stops_only_after_window_worsens() -> None:
    assert not _should_stop([1.0, 0.9, 0.8, 0.7], epoch=3, window_size=1)
    assert not _should_stop([1.0, 0.9, 0.8, 0.7], epoch=4, window_size=1)
    assert _should_stop([1.0, 0.9, 0.8, 0.9], epoch=4, window_size=1)


def test_self_validation_compares_adjacent_full_windows() -> None:
    improving = [1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6]
    worsening = [1.2, 1.1, 1.0, 0.9, 0.8, 0.9, 1.0]
    assert not _should_stop(improving, epoch=7, window_size=2)
    assert _should_stop(worsening, epoch=7, window_size=2)
