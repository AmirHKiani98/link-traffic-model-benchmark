import pandas as pd

from src.evaluation.revision_tables import correction_ladder, error_identity


def matched(tmp_path):
    rows = []
    observed = [(5, 1), (6, 2), (4, 3)]  # (vehicles at the interval end, departures); inflows 3 and 1
    for k, (vehicles, departures) in enumerate(observed):
        row = {"recording": "r", "link_id": 1, "interval_start_s": 5.0 * k, "interval_end_s": 5.0 * (k + 1),
               "observed_link_vehicles": vehicles, "observed_boundary_count": departures}
        # ctm: departure error -1 offset by +1 vehicle (identity holds)
        row.update(ctm_link_vehicles=vehicles + 1, ctm_boundary_count=departures - 1)
        # pq: admits one vehicle fewer than observed in the last interval
        row.update(pq_link_vehicles=vehicles - (k == 2), pq_boundary_count=departures)
        rows.append(row)
    path = tmp_path / "matched.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_error_identity_counts_inflow_cuts(tmp_path):
    table = error_identity(matched(tmp_path), models=("ctm", "pq")).set_index("model")
    assert table.loc["CTM", "rows"] == 2  # the first interval has no observed start count
    assert table.loc["CTM", "identity_holds"] == 2
    assert table.loc["PQ", "identity_holds"] == 1
    assert table.loc["PQ", "inflow_cut"] == 1
    assert table.loc["PQ", "identity_fails_without_inflow_change"] == 0


def _matched(folder, ctm_vehicles, observed_vehicles):
    rows = []
    for i, (ctm, observed) in enumerate(zip(ctm_vehicles, observed_vehicles)):
        row = {"recording": "d1_x", "link_id": 1, "interval_start_s": 5.0 * i, "link_length_m": 100.0}
        for who, vehicles in [("observed", observed)] + [(m, ctm) for m in ("ctm", "pq", "sq", "ltm", "pw")]:
            row |= {f"{who}_link_vehicles": vehicles, f"{who}_density_veh_km": vehicles * 10.0,
                    f"{who}_boundary_count": 1.0, f"{who}_flow_veh_h": 720.0}
        rows.append(row)
    (folder / "matched").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "matched" / "matched_evaluation.csv", index=False)


def test_correction_ladder_reports_change(tmp_path):
    _matched(tmp_path / "a", ctm_vehicles=[2.0, 4.0], observed_vehicles=[0.0, 0.0])
    _matched(tmp_path / "b", ctm_vehicles=[1.0, 4.0], observed_vehicles=[0.0, 1.0])
    table = correction_ladder([("before", tmp_path / "a"), ("after", tmp_path / "b")])
    ctm = table[(table.model == "CTM") & (table.metric == "density_veh_km")].set_index("step")
    assert ctm.loc["before", "pooled_equal_recording_mae"] == 30.0
    assert ctm.loc["after", "pooled_equal_recording_vehicle_mae"] == 2.0
    assert ctm.loc["after", "change_from_previous_step"] == 2.0 / 3.0 - 1
    assert ctm.loc["after", "prediction_rows_changed"] == 1
    assert ctm.loc["after", "observation_rows_changed"] == 1
    flow = table[(table.model == "CTM") & (table.metric == "flow_veh_h")].set_index("step")
    assert flow.loc["after", "pooled_equal_recording_mae"] == 0.0


def test_stops_counts_vehicles_below_threshold_in_last_cell(tmp_path):
    from src.evaluation.revision_tables import stops
    rows = [  # track, link, cell, speed (km/h)
        (1, 1, 1, 0.0), (1, 1, 2, 10.0),   # stopped in the first cell only
        (2, 1, 2, 0.2), (2, 1, 2, 5.0),    # stopped in the last cell
        (3, 1, 2, 0.5),                    # at the threshold: not stopped
    ]
    path = tmp_path / "d1_x_fully_process_vehicles_abc.csv"
    pd.DataFrame(rows, columns=["track_id", "link_id", "cell_id", "speed"]).to_csv(path, index=False)
    table = stops([path], links=(1,))
    assert table.recording.iloc[0] == "d1_x"
    assert table.through_vehicles.iloc[0] == 3
    assert table.stopped_in_last_cell.iloc[0] == 1
