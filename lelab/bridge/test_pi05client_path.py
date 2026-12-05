import app


def test_pi05client_defaults_to_sibling_directory(monkeypatch):
    monkeypatch.delenv('LELAB_PI05CLIENT_DIR', raising=False)
    assert app.pi05client_root() == app.ROOT/'PI05client'


def test_pi05client_path_can_be_configured(monkeypatch, tmp_path):
    client = tmp_path/'PI05client'
    monkeypatch.setenv('LELAB_PI05CLIENT_DIR', str(client))
    assert app.pi05client_root() == client.resolve()
