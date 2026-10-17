"""macOS writes `._<name>` beside every file copied to the data SSD; listings must skip them."""

from gyrorestore.data import listing


def test_listing_skips_appledouble_and_hidden_files(tmp_path):
    for name in ("000014.png", "._000014.png", ".DS_Store", "000015.png"):
        (tmp_path / name).write_bytes(b"x")
    assert len(list(tmp_path.glob("*.png"))) == 3  # the hazard: "*.png" matches "._000014.png"
    assert sorted(p.name for p in listing(tmp_path.glob("*.png"))) == ["000014.png", "000015.png"]
    assert sorted(p.name for p in listing(tmp_path.iterdir())) == ["000014.png", "000015.png"]
