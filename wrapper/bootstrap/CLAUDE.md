# Bootstrap / Installation (`wrapper/bootstrap/`)
Aus der Root-`CLAUDE.md` verschoben (2026-11-13). Das Instanz-Lock wohnt in `src/instance.py`,
die Erkennung in `src/gpu_detect.py` (siehe `wrapper/src/CLAUDE.md`).

## Installation
- **uv ist gepinnt (`UV_VERSION`, 0.13.17, mit SHA256; seit 2026-12-30, Nutzer-Report RX 9070 XT).** uv >= 0.14
  lehnt Wheels mit ungültigen Skriptnamen ab, ohne Schalter dagegen; AMDs `rocm_sdk_core` (7.2.1, auch 7.14.x)
  hat `amdclang++` → jede neue rocm_win-Installation scheiterte. Vor dem Anheben prüfen, ob AMD die Wheels
  neu veröffentlicht hat (ROCm/TheRock#10863, #10995). Version und Prüfsummen stehen auch in
  `install_win.ps1`, `install_linux.sh` und `Dockerfile`; `test_bootstrap_uv.py` vergleicht sie.
  - Ort `.uv/<version>/`, NICHT `.uv/uv.exe`: dorthin legt der C#-Installer das jeweils neueste uv und startet
    uns damit, unter Windows ist es also unser laufender Elternprozess und nicht ersetzbar. Es bleibt liegen.
  - Der Marker `uv.done` zählt nicht mehr, nur die Datei. Ein uv aus dem PATH wird nur übernommen, wenn seine
    KOPIE genau die gepinnte Version meldet (PATH-Einträge können Shims sein).
- **GPU-Probe auf rocm_win** (`_check_gpu`, in `step_deps` direkt nach der torch-Prüfung): Details
  `docs/claude/torch-compat.md` › GPU-Probe.
- **Der Server stirbt vor `ready` → genau ein fatales Event** (`boot.server_died` mit Exit-Code), außer der Server
  hat selbst schon eins geschickt (`_StartOutcome` liest seine NDJSON-Zeilen mit). Windows-Absturzcodes gehen
  als signed 32 bit an den Host: `SystemExit(0xC0000005)` würde zu -1 überlaufen („code -1“ im Report).
  `PYTHONFAULTHANDLER=1` ist für den Server gesetzt, sonst hinterlässt ein nativer Absturz keine Spur.
- `src/instance.py` — **ein Installationsordner, ein Besitzer (2026-09-27, aus einem Tester-Log).**
  Der Installer wurde gestartet, während Lauf 1 noch torch installierte. Der zweite Bootstrap machte
  `uv venv --clear` auf ein venv, in das der erste noch schrieb (`Lib: directory is not empty`,
  os error 145). Danach hielten die Reste `.venv\Scripts` dauerhaft fest (os error 5, 30 min lang,
  über drei Spielneustarts). `InstanceLock` (`.state/bootstrap.lock`, msvcrt/fcntl; die PID steht in
  einer EIGENEN Datei `bootstrap.pid`, weil ein Windows-Byte-Lock die gesperrten Bytes für alle
  anderen unlesbar macht) wird als ERSTES in `main()` genommen, über `_claim_install_folder` und für
  die ganze Lebenszeit samt Serve gehalten. Das OS gibt ihn beim Tod frei, verwaiste Locks gibt es
  also nicht. **Der neue Lauf ÜBERNIMMT** (`take_over`): er beendet den Halter, dessen
  Kill-on-close-Job dann den ganzen Baum mitnimmt. Danach beendet `_stop_stale_processes` alles, was
  aus `.venv` oder `.uv` läuft, samt Nachfahren (ein venv-`python.exe` ist nur ein Launcher, der
  echte Interpreter ist sein KIND). Das läuft auch zwischen den Retries in `_create_venv`.
  Ausgenommen sind wir selbst und unsere Vorfahren, denn der Host startet uns über
  `.uv\uv.exe run`. **Bewusst NICHT der ganze Wrapper-Ordner**, dort liegt auch `.venv-test`.
  ⚠ Folge: zwei Starter im selben Ordner laufen nicht mehr parallel (auch nicht auf verschiedenen
  Ports). Der zweite beendet den ersten. Nie fatal: Ein fehlgeschlagener Sweep wird nur geloggt.
  Live geprüft: Übernahme eines echten Lock-Halters in 0,25 s.
- **Ein fehlendes ENGINE-Paket wird nachinstalliert, NICHT mit einem venv-Neubau beantwortet
  (2026-09-10, aus einem echten gescheiterten Upgrade).** `_existing_venv_problem` gibt seither
  `(Grund, reparierbar)` zurück: falsches torch/transformers ⇒ Neubau (die Grundlage lässt sich nicht
  flicken), fehlende Engine ⇒ `_install_engines` in das VORHANDENE venv, Marker bleibt. Der erste
  0.0.1.0-Upgrade scheiterte genau hier: das Alt-venv hatte kein MOSS, die Reparatur wollte neu bauen,
  und `uv venv --clear` starb an `Zugriff verweigert (os error 5)` auf `.venv\Scripts` — **mit bereits
  gelöschtem site-packages, also einer kaputten Installation.** Ein 14-MB-Paket hätte gereicht.
- **`_create_venv` wiederholt bei gesperrtem Verzeichnis** (5 Versuche, wachsende Pause). Unter Windows
  lässt sich ein Verzeichnis nicht entfernen, solange eine Datei darin offen ist — und die
  wahrscheinlichsten Halter sind der Server, der eine Sekunde vorher lief, und die
  Verifikations-Subprozesse dieses Schritts selbst. Bleibt es gesperrt, nennt die Meldung die Ursache
  und was zu tun ist, statt eine errno zu zitieren.
- **`_install_engines` ist die gemeinsame Installationsfolge** für Neubau UND Reparatur. Die
  Reihenfolge darin ist tragend (Engines VOR dem Torch-Re-Pin); eine zweite Kopie wäre beim ersten
  Anfassen auseinandergelaufen.
- **Ein Marker heißt „fertig installiert", NICHT „funktioniert noch" (2026-09-07).** `step_deps`
  ruft bei gesetztem `deps.done` erst `_existing_venv_problem` → `_verify_venv` (torch, transformers,
  **f5-tts-Import**) gegen das VORHANDENE venv; nur ein sauberes Ergebnis überspringt den
  Schritt, sonst wird der Marker gelöscht und neu gebaut. Anlass waren zwei Live-Meldungen von
  Installationen, die „erfolgreich" meldeten und danach starben: der Marker stammte aus einer älteren
  Wrapper-Version, also übersprang jeder Neulauf genau den Schritt, der die Reparatur gewesen wäre.
  `_existing_venv_problem` wirft nie — jeder Fehlschlag dort bedeutet „neu bauen", und eine
  abgebrochene Sonde darf nicht den Bootstrap verhindern, der repariert hätte.
- **`config.datasets_constraint` (`datasets>=3.0`) gehört in DIESELBE Auflösung wie der
  transformers-Pin.** f5-tts lässt `datasets` unbeschränkt; alles vor 2.16 erbt von
  `pyarrow.PyExtensionType`, das pyarrow entfernt hat → der Install gelingt und der erste
  `import f5_tts.api` stirbt mit einem AttributeError, dessen Traceback weder das Paket noch den
  Wrapper nennt (live gemeldet). `_verify_f5` importiert genau diesen Pfad vor `deps.done` und fängt
  damit auch die nächste kaputte Auflösung, nicht nur diese.
- **DirectML: das ganze venv folgt `torch-directml`, nicht umgekehrt (2026-09-07).**
  `torch-directml` deklariert hart `torch==2.4.1` und ist seit 2024-09-14 (eine `dev`-Version) nicht
  mehr erschienen; als bloßes Extra installiert hat es torch heruntergezogen, worauf `_verify_torch`
  die Installation **in jeder veröffentlichten Version auf jeder AMD-Windows-Maschine** scheitern
  ließ — DirectML hat also nie funktioniert. `gpu_detect.DML_TORCH_VERSION`/`DML_TORCHAUDIO_VERSION`
  setzen jetzt `Detection.torch_version`/`torchaudio_version`, der Torch-Pin reist mit dem Extra
  (`--extra-index-url`, NICHT `--index-url`: das Extra selbst liegt auf PyPI), und
  **Auf echter Hardware ungetestet** (keine AMD-Karte hier); offen ist besonders, ob
  coqui/numpy auf torch 2.4.1 sauber laufen. Recherche dazu: es gibt **keinen Ersatz** — `torchruntime`
  (gepflegt, Release 2026-09-03) wählt für jede AMD-Karte unter Windows weiterhin DirectML, Microsofts
  Nachfolger ist ONNX-Runtime (kein PyTorch-Backend), ZLUDA ist Alpha und wieder Hobbyprojekt.
- **`bootstrap.step_deps` has two install shapes now:** index-based (`torch==<pin> --index-url …`,
  every other backend) and **wheel-URL-based** (`det.wheel_urls` → ROCm runtime first, then
  `det.torch_wheel_urls`). The venv is created with `det.python_version or config.python_version`
  (AMD's wheels are cp312-only; uv fetches the interpreter itself), and `_verify_torch` takes an
  `expected_version` so the 2.9.1 build is not rejected against the 2.7.0 pin. The re-pin after the
  engine install happens on BOTH shapes — f5-tts/coqui can otherwise pull a stock torch over AMD's
  build. torchcodec stays uninstalled everywhere (`audio_compat` covers 2.9's `load`; coqui's
  import guard for torch ≥ 2.9 without torchcodec is passed by `torch_compat.import_coqui()`, see
  `docs/claude/torch-compat.md`).
- **F5/XTTS-Probes laden `torch_compat` aus DIESEM Wrapper (2026-12-05).** `_compat_statement` setzt
  `WRAPPER_ROOT` vorn auf `sys.path` und ruft `prepare()` (XTTS zusätzlich `import_coqui()`) vor dem
  Import. Grund: die Probe läuft per `py -c` ohne cwd im venv, `src` wäre sonst die dort installierte
  Kopie. Eine ältere ohne `torch_compat` ließe die Probe scheitern und einen funktionierenden
  CUDA-venv neu bauen. Seit 2026-12-30 laufen auch die MOSS-Probes darüber (ausgeblendete GPU); Qwen,
  OmniVoice und Pocket behalten ihre Probe-Befehle unverändert.
- **Ehrliche Fehlermeldung bei Engine-Importen (2026-12-05).** `_verify_import` (F5, XTTS, MOSS, Qwen,
  OmniVoice, Pocket) wirft `FatalError(i18n.t("boot.engine_unloadable", ...))`: installiert, lädt
  aber nicht; ein Neustart installiert dasselbe nochmal → Log schicken. Vorher versprachen die Texte
  „wird beim nächsten Start neu installiert" bzw. „.venv löschen und neu starten", was bei einem
  deterministischen Importfehler (rocm_win) nichts ändert. Die Fundament-Prüfungen (torch,
  transformers) sagen jetzt „wird neu gebaut" statt einer Handanweisung. Ausnahme `_verify_moss_onnx`:
  dort stimmt „reinstalled on the next start" (reparierbares fehlendes Paket).
- `bootstrap/bootstrap.py` — idempotent 6-step install (markers in `.state/`); see below.
  **`_server_env` forwards the WHOLE resolved config** to the server subprocess as `F5W_*`
  (`_config_env` + `_env_value`, the inverse of `config._coerce`). The server is a subprocess that
  re-runs `load_config` from scratch, so a hand-written list of forwarded fields silently drops every
  other CLI flag — that bug cost a live install its fp16 (`--xtts-fp16 true` reached the bootstrap,
  the server read `xtts_fp16: false` from config.json and `/health` honestly reported it off).
  `F5W_PARENT_PID` is set AFTER the bulk pass (it falls back to the bootstrap's own pid; the bulk
  pass would write an empty string). Round-trip-tested in `tests/test_bootstrap_env.py` — including a
  blanket "every field survives" check, so a new config field can't fall out of the handover.
- `bootstrap/install_win.ps1` / `install_linux.sh` — thin starters that fetch `uv` then run bootstrap.
- **Docker-Schalter (2026-12-10):** `--install-only` = Schritte uv/python/detect/deps für die aktive
  Engine, dann Exit 0 (kein Modell, kein Server); der Docker-Build nutzt ihn mit erzwungenem
  `F5W_GPU_BACKEND` (cuda/rocm/cpu, nie auto: ohne GPU im Builder käme sonst CPU-torch).
  `--verify-only` = Fundament + Verifier der aktiven Engine gegen das vorhandene Gruppen-venv, ohne
  Lock, Papierkorb, Erkennungs-Cache und ohne `.state` anzulegen (letzter Build-Schritt im Image;
  braucht dort `F5W_TORCH_VERSION`, sonst prüft rocm gegen 2.7.0). Beide werden in `main()` vor
  `load_config` aus argv entfernt und sind KEINE Config-Felder (`_server_env` reicht jedes Feld weiter).

## Multi-backend (lazy install: only the active engine, 2026-11-12)
- **Lazy install** (Plan `docs/plans/archive/2026-11-12-qwen3-und-lazy-install.md`, Nutzerbeschwerde „Ordner zu groß“:
  vorher ~6,6 GB venv + 11,6 GB Gewichte für jeden): `--tts-backend <f5|xtts|moss>` wählt, was
  installiert UND geladen wird; ein Wechsel ist ein Neustart, der Fehlendes nachinstalliert.
  - **venv-Gruppen** (`EngineSpec.group`): `classic` = f5/xtts/moss/pocket im historischen `.venv` (alte
    Installationen bleiben gültig); andere Gruppen → `.venv-<gruppe>` (Qwen braucht transformers==5.15.1 exakt, OmniVoice
    transformers==5.25.1 → zwei getrennte Gruppen; Pins als Daten in `qwen_install`/`omnivoice_install`,
    beide auf dem globalen torch-Pin 2.7.0). Für `omnivoice` setzt `_server_env` `USE_HUB_KERNELS=0` (aus `EngineSpec.runtime_env`)
    (sonst lädt transformers 5 die liger-Hub-Kernels, die triton brauchen → Laden scheitert unter
    Windows); `omnivoice_steps` steht in keinem Marker, ein Wechsel ist nur ein Neustart.
    Der Server läuft im venv der aktiven Engine (`step_serve`).
  - **`.venv-cpu` + AOTriton auf rocm_win (2026-12-06):** venv immer über `engines.group_for(spec,
    det.backend)`; Details `docs/claude/torch-compat.md` › rocm_win im Bootstrap.
  - **Marker:** `deps-<gruppe>` (venv + Fundament torch/transformers), `engine-<id>` (Paket
    importierbar), `model-<id>` bzw. `model-f5-<sprache>`. `_migrate_legacy_markers` übersetzt das
    alte `deps.done`/`model.done` (alles installiert) beim ersten Start.
  - **`step_deps`:** Fundament kaputt → venv neu (alle Engine-Marker der Gruppe weg); sonst jede als
    installiert markierte Engine prüfen + aktive ergänzen, **in place** nachinstallieren
    (`_install_engines(…, engine_ids)`: torch → Wrapper+transformers-Pin → Engines → torch-Re-Pin →
    torchcodec raus → Extras), danach ALLE Engines der Gruppe verifizieren. Eine (neu)installierte
    Engine verliert ihren Modell-Marker (Download läuft idempotent erneut).
  - Je Engine `ENGINE_INSTALLERS`/`ENGINE_VERIFIERS` im Bootstrap (Test: Schlüssel == KNOWN_BACKENDS).
    `f5-tts` steht NICHT mehr in `pyproject.toml` (sonst zöge jede Installation F5); auch das
    Docker-Image installiert es nur über `_install_f5` (Build über `--install-only`). MOSS braucht transformers, deklariert es aber nicht
    (`--no-deps`) → der transformers-Pin wird im Basisschritt installiert, nicht nur als Constraint.
  - Aufräumen: bis 2026-12-07 nur von Hand (Entscheidung 2026-11-12). Seitdem entfernt
    `POST /engines/{id}/uninstall` eine nicht aktive Engine im laufenden Wrapper; Regeln (Marker zuerst,
    Rename in den Papierkorb, was nie gelöscht wird): `docs/claude/engine-uninstall.md`.
  - Marker-Namen, venv-Ordner je Gruppe, Pfad von `detection.json` und Papierkorb kommen aus
    `src/install_state.py` (auch die Deinstallation liest sie dort); der Bootstrap behält nur dünne
    Wrapper (`_marker`, `_env_dir` …), weil die Tests `STATE_DIR`/`WRAPPER_ROOT` per Monkeypatch setzen.
  - **Ablehnen vor dem ersten Byte:** `step_deps` ruft zuerst `engines.install_refusal` (dieselbe
    Kette nutzt der Docker-Entrypoint über `src/container.py check`): `unsupported_device_reason`
    (Qwen/OmniVoice ohne passende GPU), `omnivoice_steps_reason` (Schrittzahl außerhalb 4..64),
    `rocm_conv_reason` (nur rocm_win) und `unsupported_language_reason` (Engines mit
    `EngineSpec.language_tables`, z. B. Pocket ohne `ja` → `boot.unsupported_language`). Vorher hat
    Pocket+ja die 6,3-GB-`.venv` installiert und erst in `step_model` abgebrochen (E2E B10, 2026-11-26).
  - **`FatalError` mit `i18n.t(...)`** geht über `exc.message` raus, nie `str(exc)`: nur das
    `i18n.Text` trägt den `key` bis ins NDJSON.
- (Historisch) `--tts-backend` (config `tts_backend`, default `f5`) selects the engine. `_default_factory` in `engine.py` picks `F5TTSWorker` vs `XTTSWorker` (XTTS imported
  lazily). Bootstrap forwards the choice via `F5W_TTS_BACKEND`; `/health` reports `tts_backend`.

Deps-Auflösung (torch-Re-Pin, transformers-Pin): `docs/claude/torch-compat.md` › Deps-Auflösung.
