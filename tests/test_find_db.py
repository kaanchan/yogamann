"""The yogamann.db lookup never climbs to the drive root (#50)."""
from db import find_db_path


def _png(folder):
    folder.mkdir(parents=True)
    return folder / "render.png"


def test_inside_repo_without_db_stops_at_repo_root(tmp_path):
    repo = tmp_path / "repo"
    png = _png(repo / "output" / "run")
    assert find_db_path(png, repo) == repo.resolve() / "yogamann.db"


def test_outside_repo_without_db_returns_none(tmp_path):
    png = _png(tmp_path / "elsewhere" / "run")
    assert find_db_path(png, tmp_path / "repo") is None


def test_outside_repo_finds_db_in_ancestor(tmp_path):
    png = _png(tmp_path / "library" / "a" / "b")
    db = tmp_path / "library" / "yogamann.db"
    db.touch()
    assert find_db_path(png, tmp_path / "repo") == db.resolve()
