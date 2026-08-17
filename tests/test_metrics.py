from trjdat.utils.metrics import delta_f1_pp, attack_success_rate

def test_delta_f1_points():
    assert abs(delta_f1_pp(.891,.835)-5.6) < 1e-9

def test_asr_denominator_is_clean_correct():
    y=[1,0,1,0]; clean=[1,0,0,0]; attacked=[0,0,1,1]
    # clean-correct indices 0,1,3; attacked wrong at 0 and 3 => 2/3
    assert abs(attack_success_rate(y,clean,attacked)-2/3) < 1e-9
