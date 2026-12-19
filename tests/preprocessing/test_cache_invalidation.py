"""Old derived trajectory caches are discarded without deleting raw data."""

from types import SimpleNamespace

from src.preprocessing.data_loader import DataLoader


def test_preprocessing_schema_invalidates_derived_files_only(tmp_path):
    stem = "d1_20181029_0800_0830"
    raw = tmp_path / f"{stem}.csv"
    old = tmp_path / f"{stem}_exploded.csv"
    model_dir = tmp_path / "CTM"
    model_dir.mkdir()
    result = model_dir / f"{stem}_old.json"
    raw.write_text("raw")
    old.write_text("stale")
    result.write_text("stale")
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.fp_location = ["d1"]
    loader.fp_date = ["20181029"]
    loader.fp_time = ["0800_0830"]
    loader._invalidate_stale_preprocessing_cache()
    assert raw.exists()
    assert not old.exists()
    assert not result.exists()
    loader._mark_preprocessing_cache_current()
    old.write_text("new")
    loader._invalidate_stale_preprocessing_cache()
    assert old.exists()


def test_fresh_recording_keeps_files_created_during_preprocessing(tmp_path, monkeypatch):
    stem = "d1_20181030_0830_0900"
    stale = tmp_path / f"{stem}_old.csv"
    created = tmp_path / f"{stem}_fully_process_vehicles_geo.csv"
    stale.write_text("stale")

    def download(self):
        created.write_text("fresh")
        self.files_dict[("d1", "20181030", "0830_0900")] = str(created)

    def load(self):
        assert created.read_text() == "fresh"

    monkeypatch.setattr(DataLoader, "_download_all_files", download)
    monkeypatch.setattr(DataLoader, "_load_dataframe", load)
    DataLoader(fp_location="d1", fp_date="20181030", fp_time="0830_0900",
               geo_loader=object(), params=SimpleNamespace(cache_dir=str(tmp_path)))

    assert not stale.exists()
    assert created.exists()
    assert (tmp_path / f"{stem}_preprocessing_version.json").exists()
