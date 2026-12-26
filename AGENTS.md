# AGENTS.md — Fooocus Forward: Projektzustand für Coding-Agenten (Codex & andere)

Stand: 26. Dezember 2026 (Repo-Audit, Fehlerbehebung und Paket-Härtung;
Speed-Messwerte unverändert aus der Serie vom 15. Dezember).
Dieses Dokument fasst die
Entscheidungen, Messungen, toten Enden und Arbeitsregeln zusammen. Die
ausführliche Messhistorie steht in
`release/SDXL-Test/Fooocus-Forward-Uebergabe.md` (fortlaufend gepflegt).

## Projekt

Fooocus Forward ist ein eigenständiges lokales SDXL-Projekt mit zwei Backends:
Fooocus Classic (PyTorch) und stable-diffusion.cpp (Pin `master-1265-7138cbe`,
offizielle CUDA-12- und Vulkan-Binaries, kein eigener Build).
Ziel war: CPP mindestens so schnell wie Classic (~23 s/Bild warm) bei
erhaltener Bildqualität. Hardware: RTX 4060 (8 GB, SM89), 1152×896,
30 Steps DPM++ 2M SDE GPU/Karras, CFG 4, 2 LoRAs.

## ENDGÜLTIGE ENTSCHEIDUNG (Nutzer, 15. Dezember)

- **Tagesbetrieb: `Start-CPP.bat`** — der Standard-Starter setzt jetzt
  `FOOOCUS_CPP_SPEED=sage-spectrum` als Default (nur wenn die Variable
  undefiniert ist; wer selbst setzt, gewinnt). Modus: SageAttention AUTO +
  Spectrum-Light-Forecasts, batched. Gemessen: **25,45 s
  warm** (0,717 s/Schritt) gegen Classic ~22,9 s (Spanne 21,99–23,87).
- **Starter:** `Start-CPP.bat` (Standard sage-spectrum),
  `Start-CPP-Legacy.bat` (unmodifizierter Pfad, `FOOOCUS_CPP_SPEED=none`;
  Wiederherstellung und Engine-Referenz), `Start-CUDA.bat` (bewusst behaltener
  Kompatibilitätsalias auf `Start-CPP.bat`) und optional `Start-Vulkan.bat`.
  Die früheren 23 Experiment-Starter (Sage, Spectrum, Int8, Medium/Bold,
  Speed, Conv-Off, Linear-I8, UNet-Q8, Unbatch-*, KV, Graphs, Batch, Detail,
  Profile usw.) sind gelöscht. Die Engine-Pfade bleiben über
  `FOOOCUS_CPP_*`-Env erreichbar (siehe `docs/local-backends.md`); Detail-Leiter
  und Messprofil ebenfalls per Env. Der Legacy-Starter reicht `%*` weiter.
- **Qualität ist modellabhängig:** Beide Bausteine sind verlustbehaftete
  Näherungen (quantisierte Attention, 5 von 30 vorhergesagte Schritte). Manche
  Modelle vertragen den Stack schlecht — das ist ein bekannter, akzeptierter
  Trade-off, KEIN Bug. Diagnose pro Modell: Detail-Leiter per Env
  (`set FOOOCUS_CPP_DETAIL_TEST=1` + `set FOOOCUS_CPP_SPEED=none`, dann
  `Start-CPP.bat`, Compare SDXL, fester Seed) rendert die
  Qualitätsleiter (Standard → Spectrum → Sage → Sage+Spectrum →
  INT8 → INT8+Spectrum, plus Schärfefilter mit `forward-detail.dll`). Der erste
  Leitensprung mit Detailverlust nennt den schuldigen Baustein.
- Fällt der Standard bei einem Modell durch: `Start-CPP-Legacy.bat`
  (~34,7 s). Einzelbausteine nur noch per Env (`FOOOCUS_CPP_SPEED=sage`
  bzw. `=spectrum`).

## Ehrliche Engine-Einschätzung (nicht neu diskutieren)

- CPP Standard ist **+41 % pro UNet-Aufruf** über Classic (0,447 vs. 0,318 s,
  beide unbatched, fair gemessen über Compare). Der Stack erreicht seine
  Geschwindigkeit durch **weniger Arbeit** (Forecasts) und **billigere
  Attention** (FP8 statt Flash), nicht durch eine schnellere Engine.
- Die Engine batcht CFG-Zweige **nur bei kompatiblen Prompts** selbstständig
  („batching compatible positive and negative UNet branches"). Bei
  Standard-Flash ist Batched langsamer (1,028 vs. 0,894 s/Schritt), bei
  Sage+Spectrum sind beide Modi äquivalent (~0,70–0,72 s). Kein Hebel, kein
  Bug — die Engine entscheidet.

## Hart begrabene Sackgassen (NICHT wieder aufgraben)

- **CUDA Graphs / PDL / Operator-Fusion**: nicht in der offiziellen DLL
  compiliert (`USE_CUDA_GRAPH` fehlt, string-verifiziert; auch der
  VMM-basierte `ggml_ext_graph_executor_v1`-Pfad hängt am selben Define und
  wird vom Host nie gerufen). Ohne Build-Umgebung unerreichbar.
- **bssrdfs Releases**: purer Upstream-Stand (Sept. 2026, 349 Commits hinter
  unserem Pin, `ahead_by=0`). Seine Optimierungen (FP16-Pipeline, Graphs,
  Fusion, NHWC) existieren nur als Branches ohne Binaries; kein offener
  Upstream-PR. Beobachtungspunkt, kein Aktionspfad.
- **UNet-Q8** (`FOOOCUS_CPP_QUANT`): LoRAs mergen nicht in quantisierte
  Gewichte → `lora_mode=forward` → **+67 % pro Schritt**. Für
  LoRA-Workloads verworfen (Messung dokumentiert).
- **Linear-I8** ohne Q-Gewichte: No-Op (`sd_ggml_requantize_i8_block()`
  mappt nur Q4_0–Q8_K; Workspace-Byte-Beweis).
- **KV-Cache, UCache, erzwungenes CFG-Batching, erzwungenes Unbatch beim
  Speed-Stack** (+1 s, Streuung): alle gemessen und verworfen.
- **ggml-Identität**: upstream master-1247-bb5af6a hat dieselben Kernel wie
  unser Pin — Runtime-Swap bringt keine Kernel-Verbesserung.

## Offene Restposten (klein, optional)

- `FOOOCUS_CPP_CONV_DIRECT=vae-off` (VAE-Decode auf im2col, Workspace
  3,7 GiB → kleiner): ungemessen, Erwartung −0,5 bis −1 s Decode.
- `[CPP stall]`-Marker in `sd_cpp_session.exchange()`: druckt ab 10 s Lücke
  ohne Fortschritt. Stalls traten sporadisch auf (2 von ~10 Warm-Läufen, 35–97
  s, Engine-Timer blieben sauber → Host-Pipe/OS-Ursache, vermutlich
  Virenschutz oder Standby-Trim). Nur bei Reproduktion relevant.
- Upstream beobachten: Falls FP16-Pipeline oder Graphs je in einem offiziellen
  leejet-Release landen → Runtime-Ordner-Swap über `FOOOCUS_CPP_RUNTIME`
  (Ordner `cuda-1265/` als Muster).

## Arbeitsregeln für Agenten

1. **Keine Schrittzahl-/Sampler-/CFG-Änderungen.** 30 Steps, DPM++ 2M SDE
   GPU, Karras, CFG 4 sind unveränderliche Messbedingungen. Qualität hat
   Vorrang vor Geschwindigkeit; der Speed-Standard (`sage-spectrum`) ist die
   bewusste Nutzer-Entscheidung und Default in `Start-CPP.bat`, alles andere
   bleibt Env-only (`Start-CPP-Legacy.bat` opt-out). Die abweichende
   `ddim_uniform`-Sigmafolge bei nicht teilbaren Schrittezahlen ist durch Tests
   und `docs/local-backends.md` dokumentiert; sie darf nicht still an Classic
   angeglichen werden, weil das bestehende CPP-Bilder verändern würde.
2. **Dev-Rechner** hat keine NVIDIA-GPU und keine CUDA-Laufzeit. Vulkan
   erkennt die Intel UHD Graphics. CLI- und DLL-Tests ohne Modell sind für
   1265 und 1307 möglich. Die Vulkan-DLLs beider Builds akzeptierten jeweils
   20 Optionskombinationen aus den fünf Modellpfaden. Der Nutzer
   lehnt Installationen (VS Build Tools, CUDA Toolkit) ab — nicht erneut
   vorschlagen. Python mit numpy/PIL/safetensors:
   `C:\Users\Michael\Desktop\Coding Projects\podsync\.venv\Scripts\python.exe`
   (kein torch).
3. **Testrechner** `G:\__FOOOCUS\` (python_embeded, cuda/, Fooocus/, BATs).
   Updates NUR als ZIP (`release/SDXL-Test/Fooocus-Forward-Komplett-Sync.zip`):
   `Fooocus/<pfad>` für Module/Tools/Doku, BATs + `test_cuda.py`/`test_vulkan.py`
   am ZIP-Root (`Start-CUDA.bat` ist Alias, `Start-Vulkan.bat` optional; BATs
   werden verbindlich auf CRLF normalisiert, `test_cuda.py` ist byteweit =
   `tools/sd_cpp/portable_start.py`). Nach dem Bau Byte-Vergleich aller Einträge
   gegen das erwartete Payload unter Berücksichtigung genau dieser dokumentierten
   Root-/CRLF-Transformationen (0 Mismatches). Keine GitHub-Veröffentlichung;
   Nutzer entpackt selbst.
4. **Tests vorher/nachher:** `python -B -m unittest -b tests.test_module_graph
   tests.test_cpp_loras tests.test_cpp_models tests.test_sd_cpp_detail
   tests.test_detail_report tests.test_cpp_benchmarks tests.test_cpp_profile
   tests.test_cpp_speed tests.test_sd_cpp_session tests.test_release_assets
   tests.test_composition tests.test_portable_start tests.test_convert_fal_lora
   tests.test_convert_ckpt tests.test_cpp_local_workflows tests.test_shared_downloads
   tests.test_worker_queue` — läuft ohne GPU/PyTorch. Die Testzahl nicht hart
   hier pflegen; optionale Abhängigkeiten werden ausdrücklich als Skips/Importfehler
   berichtet und nicht durch Installationen auf dem Dev-Rechner ergänzt.
5. **Benchmark-Konventionen**: Warmwert = zweites Bild einer 2-Bilder-Session
   ("Reusing model context"). Compare misst IMMER Standard (beide Engines,
   gleiche Rezeptur; Speed-Modi sind dort bewusst aus). Schrittzahlen streuen
   promptabhängig (Attention-Größen, ±7 %). Alles landet in
   `Fooocus/outputs/vergleich.jsonl` mit Label.
6. **Speed-Modi** leben in `modules/sd_cpp.py` (`speed_mode`,
   `diffusion_attention`, `spectrum_enabled`, `SPEED_LABELS`/`SPEED_MODES` —
   jeder Modus BRAUCHT ein Label, Regressionstests existieren). Env:
   `FOOOCUS_CPP_SPEED` (none|cfg60|sage|int8|spectrum|int8-spectrum|
   sage-spectrum), geprüft/gelabelt in `tools/sd_cpp/portable_start.py` und
   zur Laufzeit in `modules/sd_cpp.py`. `none` ist der Legacy-Sentinel; ein
   unbekannter Wert wird jetzt mit klarer Fehlermeldung abgelehnt statt still
   auf den Regular Path zurückzufallen. Default setzt nur `Start-CPP.bat` per
   `if not defined`.
7. **Zentrale Module:** `sd_cpp.py` (RenderRequest/CLI), `sd_cpp_session.py`
   (DLL-Host, Kontextschlüssel, Stall-Marker), `sd_cpp_detail.py`
   (Qualitätsleiter), `sd_cpp_sd1.py` (Refiner-Wahl + SD1.5-Brücke),
   `sd_cpp_helper.py` (C-API, Profilzähler), `sd_cpp_profile.py`,
   `async_worker.py` (Pipeline). Doku: `docs/local-backends.md` (Empfehlung +
   Leiste oben in der Experiment-Sektion).

## Maintenance-Leitplanken (24. Dezember 2026)

- DGL-Sonderworkflows reichen nur ausdrücklich erlaubte Kontextoptionen durch
  (`mmap`, Conv, Linear, Quant, Unbatch, Logging). Prompt, Sampler, Attention
  und VAE bleiben im jeweiligen Skript; `render()` protokolliert diese Flags
  anhand des tatsächlichen Kommandos.
- Gleichformatige Referenz-Aliase wie `clip_vision_h.safetensors` brauchen
  Größe **und** SHA-256 des Katalog-Assets. Legacy-.bin-Adapter sind ein
  separater, absichtlich unterstützter Pfad und nicht mit verifizierten
  Safetensors-Aliasen gleichzusetzen.
- LoRA-Dropdowns lesen Verzeichnisse mit `os.scandir` bei jedem Aufruf frisch;
  nur die Pfadvalidierung wird signaturbasiert gecacht. Verzeichnis-Listings
  nicht allein über mtime cachen — gleiche Zeitstempel dürfen neue Dateien nicht
  verstecken. Image-Grids verwenden ihre Header-Handles wieder und schließen sie
  in `finally`.
- `modules/sd_cpp_helper.py` führt `CPP_VERSION`/`CPP_COMMIT` für Workflows;
  packaging und portable Starter verwenden diese Werte mit dokumentiertem
  Standalone-Fallback. Öffentliche versionsabhängige CLI-Optionen bleiben
  kompatible Literale.
- `MERKLISTE.md` bleibt im Repo, ist aber per `export-ignore` und Release-Filter
  aus öffentlichen Archiven ausgeschlossen. BATs werden in Sync/Releases
  unabhängig von `core.autocrlf` auf CRLF normalisiert.
- Das mehrfache Lesen/Hashen in `tools/build_sync.py` ist ein absichtlicher
  Integritätscheck gegen Veränderungen während des Builds, kein bloßer
  Optimierungskandidat.

## Lokale Testoptionen (26. Dezember 2026)

- 1265 bleibt Standard. 1307 (`0a45f1e`) separat per `--install-cpp-1307`
  oder Offline-Sync installieren. `--cpp-1307 --check` prüft die gewählte
  Laufzeit. Getrennte Ordner und Benchmark-Labels beibehalten.
- `--auto-fit` testet die automatische Platzierung bei getrennten Modellen.
  `FOOOCUS_CPP_LORA_REUSE=1` erlaubt Änderungen der Gewichte derselben
  LoRA-Dateien ohne Kontextwechsel. Beide Optionen sind experimentell.
  CUDA-Vergleich und Bildvergleich mit identischem Seed stehen noch aus.
- Mit beiden originalen Laufzeitpaaren und dem Vulkan-Inpaint-Paket erzeugt
  `python -m tools.build_sync --runtime cuda --runtime vulkan --test-runtime cuda --test-runtime vulkan`
  die vier Offline-Updates und den Code-Sync mit derselben Sync-ID.

## Messwerte-Spickzettel (RTX 4060, warm, 1152×896, 30 Steps, 2 LoRAs)

| Modus | s/Schritt | Warm gesamt |
|---|---|---|
| Classic (Referenz) | ~0,77 | 21,99–23,87 s |
| CPP Standard batched | 1,028 | ~34,7 s |
| CPP Standard unbatched | 0,894–0,996 | — |
| Spectrum Light | 0,824 | 28,66 s |
| SageAttention | 0,855–0,950 | 29,4 s |
| INT8+Spectrum | 0,745–0,756 | 26,41 s |
| **Sage+Spectrum (Standard in Start-CPP.bat)** | **0,695–0,723** | **24,81–25,45 s** |

Qualitätsvermögen: Standard/Spectrum = gut; Sage = „ziemlich gut"; All-INT8 =
Detailverlust (Hauttextur) — deshalb ersetzt Sage den INT8-Pfad in der
Empfehlung.
