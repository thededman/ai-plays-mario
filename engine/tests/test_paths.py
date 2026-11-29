import json
import os
import subprocess
import sys


def _paths_in(env_extra: dict) -> dict:
    code = (
        "import json; from mario import paths, romcheck, store; paths.seed_integrations();"
        "print(json.dumps({k: str(getattr(paths, k)) for k in ('RUNS_DIR', 'ROMS_DIR', 'CUSTOM_DIR')}"
        " | {'romcheck': str(romcheck.CUSTOM_DIR), 'store': str(store.RUNS_DIR)}))"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MARIO_")} | env_extra
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_the_desktop_app_keeps_everything_in_its_data_folder(tmp_path):
    p = _paths_in({"MARIO_DATA_DIR": str(tmp_path)})
    assert p["RUNS_DIR"] == str(tmp_path / "runs") == p["store"]
    assert p["ROMS_DIR"] == str(tmp_path / "roms")
    assert p["CUSTOM_DIR"] == str(tmp_path / "integrations") == p["romcheck"]
    game = tmp_path / "integrations" / "SuperMarioBrosDuckHunt-Nes"
    assert sorted(f.name for f in game.iterdir()) == ["data.json", "metadata.json", "rom.sha", "scenario.json"]


def test_davids_checkout_is_unchanged():
    p = _paths_in({})
    assert p["RUNS_DIR"].endswith("/runs") and p["ROMS_DIR"].endswith("/roms")
    assert p["CUSTOM_DIR"].endswith("/engine/integrations")
