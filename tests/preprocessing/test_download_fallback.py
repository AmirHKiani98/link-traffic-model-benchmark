"""An EPFL 'Empty Dataset' response triggers the selective archive fallback."""

from types import SimpleNamespace

import pytest

from src.preprocessing.data_loader import DataLoader


@pytest.mark.parametrize("body", [b"Empty Dataset", b"<html>Accept terms</html>"])
def test_invalid_epfl_response_is_replaced_by_zenodo_csv(tmp_path, monkeypatch, body):
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.base_url = "https://open-traffic.epfl.ch/wp-content/uploads/mydownloads.php"

    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_content(self, chunk_size):
            yield body

    response = Response()
    monkeypatch.setattr("src.preprocessing.data_loader.requests.post", lambda *args, **kwargs: response)

    def fake_zenodo(location, date, time, destination):
        with open(destination, "wb") as output:
            output.write(b"track_id; type; traveled_d; avg_speed; lat; lon; speed; lon_acc; lat_acc; time\n1; Car\n")
        return destination

    monkeypatch.setattr("src.preprocessing.data_loader.download_csv_from_zenodo", fake_zenodo)
    result = loader._download_file("d1", "20181024", "0830_0900")
    assert result.endswith("d1_20181024_0830_0900.csv")
    assert open(result, "rb").read().startswith(b"track_id; type; traveled_d; avg_speed;")
    assert not (tmp_path / "d1_20181024_0830_0900.csv.part").exists()
