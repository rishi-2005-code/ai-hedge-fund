import json

import numpy as np
import pandas as pd
import pytest

from v2.portfolio.__main__ import main
from v2.portfolio.simulation import SimulationResult


def test_demo_table_compares_all_variants(capsys):
    main(["--demo", "--compare"])
    text = capsys.readouterr().out
    for label in ["Synthetic demo", "Momentum", "Mean reversion", "Equal weight (hold)", "Ending equity"]:
        assert label in text


def test_csv_simulation_exports_replayable_audit_log(tmp_path, capsys):
    path = tmp_path / "prices.csv"
    frame = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=100),
                          "A": np.arange(100, 200), "B": np.arange(200, 100, -1)})
    frame.iloc[::-1].to_csv(path, index=False)
    main(["--csv", str(path), "--allow-short", "--compare", "--json",
          "--capital", "5000", "--fee-bps", "7", "--max-position", "0.15"])
    report = json.loads(capsys.readouterr().out)
    assert report["synthetic"] is False
    assert set(report["comparisons"]) == {"Momentum", "Mean reversion"}
    result = SimulationResult.model_validate(report["result"])
    assert result.marks[0].cash == 5000
    assert result.settings.limits.max_position == .15
    assert result.settings.fee_bps == 7
    assert result.rebalances[0].decision.target.weights["B"] < 0
    assert result.rebalances[0].decision.views["A"].signals["momentum"].reasoning


@pytest.mark.parametrize("content", [
    "date,A,a\n2024-01-01,100,110", "date,A\n2024-01-01,1,2", "ticker,close\nA,1",
    "date,date\n2024-01-01,10", "date,A\n2024-01-02,",
])
def test_malformed_csv_exits_without_a_report(content, tmp_path, capsys):
    path = tmp_path / "invalid.csv"
    path.write_text(content)
    with pytest.raises(SystemExit) as error:
        main(["--csv", str(path), "--json"])
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
