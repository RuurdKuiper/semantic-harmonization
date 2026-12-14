from experiments.appendix_review_20261214.update import transform_numbers,FORWARD,REVERSE,expand_numbers


def test_table_renumbering_preserves_figure_numbers_and_link_labels():
    original=r'Appendix Tables A6--A7; Figures A1 and A2; Table A18; Table~\ref{tab:related-work}; \renewcommand{\thetable}{A17}'
    changed=transform_numbers(original,FORWARD)
    assert changed==r'Appendix Tables A2--A3; Figures A1 and A2; Table A14; Table~\ref{tab:related-work}; \renewcommand{\thetable}{A13}'
    assert transform_numbers(changed,REVERSE)==original


def test_table_number_replacements_do_not_cascade():
    assert transform_numbers('Tables A10--A15',FORWARD)=='Tables A6--A11'
    assert expand_numbers('Tables A6--A11')==[6,7,8,9,10,11]
