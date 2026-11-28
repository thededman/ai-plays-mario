import hashlib

from mario import romcheck


def test_nes_sha1_skips_header():
    body = b"\x01\x02\x03" * 100
    data = b"NES\x1a" + b"\x00" * 12 + body
    assert romcheck.nes_sha1(data) == hashlib.sha1(body).hexdigest()


def test_known_cartridges():
    assert "facee9c577a5262dbe33ac4930bb0b58c8c037f7" in romcheck.expected_hashes(romcheck.PLAIN)
    assert "36e695ba6cacc8a5098fb67d9c1f8e6828d6c2c6" in romcheck.expected_hashes(romcheck.COMBO)


def test_no_rom_says_where(tmp_path, monkeypatch):
    monkeypatch.setattr(romcheck, "is_ready", lambda cart: False)
    st = romcheck.check(tmp_path)
    assert not st.ok and str(tmp_path) in st.message


def test_unknown_rom_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(romcheck, "is_ready", lambda cart: False)
    (tmp_path / "other.nes").write_bytes(b"NES\x1a" + b"\x00" * 100)
    st = romcheck.check(tmp_path)
    assert not st.ok and "not a cartridge" in st.message


def test_known_rom_is_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(romcheck, "is_ready", lambda cart: False)
    body = b"made-up body"
    monkeypatch.setattr(romcheck, "expected_hashes", lambda cart: {hashlib.sha1(body).hexdigest()} if cart is romcheck.COMBO else set())
    installed = []
    monkeypatch.setattr(romcheck, "install", lambda cart, data: installed.append(cart))
    (tmp_path / "mine.nes").write_bytes(b"NES\x1a" + b"\x00" * 12 + body)
    st = romcheck.check(tmp_path)
    assert st.ok and st.cartridge is romcheck.COMBO and installed == [romcheck.COMBO]
