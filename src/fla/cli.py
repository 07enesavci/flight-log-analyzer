"""fla — komut satırı arayüzü.

Örnekler::

    fla analyze ucus.bin                # terminal özeti + ucus_rapor.html
    fla analyze ucus.bin --pdf --open   # PDF de üret, raporu tarayıcıda aç
    fla analyze loglar/ --json          # klasördeki tüm loglar, JSON çıktı
    fla demo                            # örnek loglar üret ve dene
    fla swarm iha1.bin iha2.bin --min-sep 3 --out filo_raporu.html
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from fla import __version__

app = typer.Typer(
    name="fla",
    help="İHA uçuş log analizcisi — ArduPilot .bin ve PX4 .ulg loglarına otomatik teşhis koyar.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    add_completion=False,
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
ml_app = typer.Typer(help="Makine öğrenmesi: anomali modeli eğitme ve değerlendirme.", no_args_is_help=True)
config_app = typer.Typer(help="Eşik değerleri (thresholds.yaml) yönetimi.", no_args_is_help=True)
cache_app = typer.Typer(help="Parquet önbellek yönetimi.", no_args_is_help=True)
app.add_typer(ml_app, name="ml")
app.add_typer(config_app, name="config")
app.add_typer(cache_app, name="cache")

console = Console(highlight=False)
err = Console(stderr=True, highlight=False)

log = logging.getLogger(__name__)

LOG_SUFFIXES = {".bin", ".ulg", ".log"}
REPORT_SUFFIXES = {".html", ".htm", ".pdf"}
SEV_STYLE = {"critical": "bold red", "warning": "bold yellow", "info": "cyan"}
SEV_TR = {"critical": "KRİTİK", "warning": "UYARI", "info": "BİLGİ"}


def _version_cb(value: bool) -> None:
    if value:
        console.print(f"flight-log-analyzer {__version__}")
        raise typer.Exit()


@app.callback()
def main_cb(
    version: bool = typer.Option(
        False, "--version", "-V", callback=_version_cb, is_eager=True, help="Sürümü göster."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Ayrıntılı günlük (hata ayıklama)."),
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )


# ---------------------------------------------------------------------- yardımcılar
# Dosya adları ve logdan gelen metinler rich işaretlemesi ([red] gibi) içerebilir: ``Text`` olarak yazılırlar.
def _say(label: str, detail: object = "", style: str = "green", to: Console | None = None) -> None:
    """``etiket ayrıntı`` satırı: etiket renkli, ayrıntı düz metin ve satır bölünmeden."""
    (to or console).print(Text.assemble((label, style), f" {detail}" if detail != "" else ""), soft_wrap=True)


def _fail(label: str, detail: object = "") -> typer.Exit:
    """Hata iletisini yazar; ``raise _fail(...)`` komutu izleme dökümü olmadan 1 koduyla bitirir."""
    _say(label, detail, style="red", to=err)
    return typer.Exit(1)


def _row(table: Table, *cells: Any) -> None:
    table.add_row(*(Text(c) if isinstance(c, str) else c for c in cells))


def _reason(exc: Exception, path: Path | None = None) -> str:
    """İstisnanın kullanıcıya gösterilecek kısa açıklaması."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    if isinstance(exc, KeyError) and exc.args:  # str(KeyError) iletiyi tırnak içine alır
        return str(exc.args[0])
    msg = str(exc)
    if path is not None:
        msg = msg.removeprefix(f"{path}: ").removeprefix(f"{path.name}: ")
    return msg


def _print_read_error(path: Path, exc: Exception) -> None:
    if isinstance(exc, (OSError, ValueError)):
        _say(f"{path.name}: okunamadı —", _reason(exc, path), style="red", to=err)
    else:
        log.debug("%s", path, exc_info=exc)
        what = f"{type(exc).__name__}: {exc}"
        _say(f"{path.name}: beklenmeyen hata —", f"{what} (ayrıntı için: fla -v ...)", style="red", to=err)


@contextmanager
def _reading(path: Path) -> Iterator[None]:
    """Tek dosya okuyan komutlar: bozuk veya eksik dosyada izleme dökümü yerine tek satırlık hata."""
    try:
        yield
    except (typer.Exit, typer.Abort):
        raise
    except Exception as exc:
        _print_read_error(path, exc)
        raise typer.Exit(1) from exc


def _load_cfg(config: Path | None, profile: str | None) -> dict[str, Any]:
    import yaml

    from fla.config import load_config, unknown_keys

    try:
        cfg = load_config(config, profile)
        for name, near in unknown_keys(config):
            source = config or os.environ.get("FLA_CONFIG")
            _say(f"{source}:", f"tanınmayan ayar, etkisi yok: {name}" + (f" (geçerli ad: {near})" if near else ""),
                 style="yellow", to=err)  # fmt: skip
        return cfg
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        where = f"{config}: " if config and not isinstance(exc, KeyError) else ""
        raise _fail("Yapılandırma hatası:", where + _reason(exc)) from exc


def collect_logs(paths: list[Path]) -> list[Path]:
    """Klasörleri içlerindeki loglara açar; aynı dosya iki kez verilirse bir kez alınır."""
    out: dict[Path, Path] = {}
    for p in paths:
        if p.is_dir():
            found = sorted(f for f in p.rglob("*") if f.suffix.lower() in LOG_SUFFIXES and f.is_file())
        elif p.exists():
            found = [p]
        else:
            _say("Dosya bulunamadı:", p, style="red", to=err)
            continue
        for f in found:
            out.setdefault(f.resolve(), f)
    return list(out.values())


def _fmt_t(t: float | None) -> str:
    from fla.analyzers.util import fmt_time

    return fmt_time(t) if t is not None else ""


def print_result(result: Any, show_info: bool = True) -> None:
    from fla.narrative import ml_note

    log = result.log
    color = {"İyi": "green", "Dikkat": "yellow", "Kötü": "red"}[result.score_label]
    s = result.summary
    head = Text()
    head.append(f"{Path(log.source_path).name}\n", style="bold")
    head.append(f"{log.vehicle_label} · {log.firmware_version or 'sürüm bilinmiyor'}\n", style="dim")
    head.append("Sağlık skoru: ")
    head.append(f"{result.score}/100 ({result.score_label})", style=f"bold {color}")
    c = result.counts()
    head.append(f"   kritik {c['critical']} · uyarı {c['warning']} · bilgi {c['info']}\n")
    stats = [f"süre {_fmt_t(s.get('total_duration_s'))}", f"havada {_fmt_t(s.get('airborne_s'))}"]
    if s.get("max_alt_m") is not None:
        stats.append(f"maks irtifa {s['max_alt_m']:.0f} m")
    if s.get("max_speed_mps") is not None:
        stats.append(f"maks hız {s['max_speed_mps']:.1f} m/s")
    if s.get("distance_m") is not None:
        stats.append(f"mesafe {s['distance_m']:.0f} m")
    head.append(" · ".join(stats), style="dim")
    console.print(Panel(head, border_style=color, expand=False))

    findings = [f for f in result.findings if show_info or f.severity.value != "info"]
    if findings:
        t = Table(show_lines=False, header_style="bold", expand=True)
        t.add_column("Seviye", no_wrap=True)
        t.add_column("Kod", no_wrap=True, style="dim")
        t.add_column("Bulgu")
        t.add_column("Zaman", no_wrap=True, style="dim")
        for f in findings:
            sev = f.severity.value
            title = f.title if f.category != "security" else f"[güvenlik] {f.title}"
            _row(t, Text(SEV_TR[sev], style=SEV_STYLE[sev]), f.code, title, _fmt_t(f.t_start))
        console.print(t)
    else:
        console.print("[green]Bulgu yok — tüm kontroller geçti.[/]")
    sec = result.security or {}
    if sec and sec.get("warning", 0) + sec.get("critical", 0) > 0:
        console.print(f"[bold]Güvenlik risk seviyesi:[/] {sec['risk_level']} [dim]({sec['note']})[/]")
    if note := ml_note(result):
        console.print(Text(f"ML ({(result.anomaly or {}).get('model', '')}): {note}", style="dim"))
    if result.analyzers_skipped:
        skipped = ", ".join(f"{k} ({v})" for k, v in result.analyzers_skipped.items())
        console.print(Text(f"Atlanan modüller: {skipped}", style="dim"))


def _severity_rank(level: str) -> int:
    return {"info": 0, "warning": 1, "critical": 2}[level]


# ---------------------------------------------------------------------- analyze
@app.command()
def analyze(
    logs: list[Path] = typer.Argument(..., help="Log dosyaları veya klasörler (.bin, .ulg, .log)."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Rapor dosyası (tek log) veya klasörü."),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Sonucu JSON olarak stdout'a yaz (terminal tablosu yerine). Klasör veya birden fazla log verilirse liste.",
    ),
    pdf: bool = typer.Option(False, "--pdf", help="HTML'e ek olarak PDF rapor üret."),
    no_report: bool = typer.Option(False, "--no-report", help="HTML rapor üretme (yalnızca terminal)."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Kendi eşik dosyanız (YAML)."),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Araç profili: small, large, liion..."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Önbelleği kullanma, logu yeniden ayrıştır."),
    ml: bool = typer.Option(False, "--ml", help="ML anomali tespitini de çalıştır."),
    llm: bool = typer.Option(False, "--llm", help="Yerel LLM (Ollama) ile Türkçe özet üret."),
    model: str | None = typer.Option(None, "--model", help="Ollama model adı (ör. qwen2.5:7b)."),
    only: list[str] | None = typer.Option(None, "--only", help="Yalnızca bu modüller (tekrarlanabilir)."),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Bu modülleri atla."),
    hide_info: bool = typer.Option(
        False, "--hide-info", help="Terminalde BİLGİ seviyesindeki bulguları gizle."
    ),
    open_report: bool = typer.Option(False, "--open", help="Raporu tarayıcıda aç."),
    cdn: bool = typer.Option(
        False, "--cdn", help="Plotly'yi CDN'den yükle (daha küçük HTML, internet gerekir)."
    ),
    fail_on: str | None = typer.Option(
        None,
        "--fail-on",
        help="Bu seviyede (veya üstünde) bulgu varsa çıkış kodu 2, okunamayan log varsa 1 (CI için): warning | critical.",
    ),
) -> None:
    """Log(lar)ı analiz eder: terminal özeti + HTML (isteğe bağlı PDF/JSON) rapor."""
    from fla.analyzers import get_analyzers
    from fla.pipeline import analyze_path

    files = collect_logs(logs)
    if not files:
        raise _fail("Analiz edilecek log bulunamadı", "(desteklenen uzantılar: .bin, .log, .ulg).")
    if fail_on and fail_on not in ("warning", "critical"):
        raise _fail("--fail-on yalnızca 'warning' veya 'critical' olabilir.")
    try:
        get_analyzers(only, exclude)
    except KeyError as exc:
        raise _fail("Hata:", _reason(exc)) from exc
    cfg = _load_cfg(config, profile)
    multi = len(files) > 1
    if multi and not no_report and _is_report_file(out):
        raise _fail("Birden fazla log tek rapor dosyasına yazılamaz:", "--out için bir klasör verin.")
    pdf = pdf or (out is not None and _is_report_file(out) and out.suffix.lower() == ".pdf")

    results_json = []
    worst = -1
    unread = unwritten = 0
    for path, html_path in zip(files, _report_paths(files, out), strict=True):
        try:
            with Progress(
                SpinnerColumn(), TextColumn("[bold blue]{task.description}"), BarColumn(), TimeElapsedColumn(),
                console=err, transient=True, disable=json_out or not err.is_terminal,
            ) as prog:  # fmt: skip
                task = prog.add_task(escape(f"{path.name}: okunuyor"), total=1.0)

                def progress(
                    msg: str, frac: float, _task: Any = task, _prog: Any = prog, _p: Path = path
                ) -> None:
                    _prog.update(_task, completed=frac, description=escape(f"{_p.name}: {msg}"))

                result = analyze_path(
                    str(path), config_path=str(config) if config else None, profile=profile,
                    use_cache=not no_cache, ml=ml, only=only or None, exclude=exclude or None, progress=progress,
                )  # fmt: skip
        except Exception as exc:  # bir logun hatası kalan logları durdurmasın
            _print_read_error(path, exc)
            unread += 1
            continue

        llm_text, llm_model = None, None
        if llm:
            llm_text, llm_model = _llm_summary(result, model)

        worst = max([worst, *(_severity_rank(f.severity.value) for f in result.findings)])

        if json_out:
            d = result.to_dict()
            if llm_text:
                d["llm_summary"] = llm_text
            results_json.append(d)
        else:
            print_result(result, show_info=not hide_info)
            if llm_text:
                console.print(
                    Panel(Text(llm_text), title=f"Yapay zekâ özeti ({llm_model})", border_style="blue")
                )
            elif not llm:
                from fla.narrative import build_narrative

                n = build_narrative(result)
                if n["recommendations"] and (result.counts()["critical"] or result.counts()["warning"]):
                    console.print("[bold]Önerilen adımlar:[/]")
                    for i, r in enumerate(n["recommendations"][:4], 1):
                        console.print(f"  {i}. {escape(r)}")

        if not no_report:
            from fla.report.html import write_html

            try:
                write_html(
                    result, html_path, cfg=cfg, llm_summary=llm_text, llm_model=llm_model, offline=not cdn
                )
                if not json_out:
                    _say("HTML rapor:", html_path)
                if pdf:
                    from fla.report.pdf import write_pdf

                    pdf_path = html_path.with_suffix(".pdf")
                    write_pdf(result, pdf_path, cfg=cfg, llm_summary=llm_text)
                    if not json_out:
                        _say("PDF rapor:", pdf_path)
            except OSError as exc:
                hint = "Başka bir konum için --out, raporsuz analiz için --no-report kullanın."
                _say("Rapor yazılamadı:", f"{html_path} ({_reason(exc)}). {hint}", style="red", to=err)
                unwritten += 1
            else:
                if open_report:
                    webbrowser.open(html_path.resolve().as_uri())
        if not json_out and multi:
            console.rule(style="dim")

    if json_out and (results_json or multi):
        # biçim yalnızca isteğe bağlıdır: klasör/çoklu istekte tek log okunabilse de liste
        as_list = len(logs) > 1 or any(p.is_dir() for p in logs)
        payload = results_json if as_list else results_json[0]
        sys.stdout.buffer.write(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    if unread and multi:
        _say(f"{len(files)} logdan {unread} tanesi okunamadı.", style="yellow", to=err)
    if fail_on and worst >= _severity_rank(fail_on):
        raise typer.Exit(2)
    if unwritten or unread == len(files) or (unread and fail_on):
        raise typer.Exit(1)


def _is_report_file(out: Path | None) -> bool:
    """``--out`` bir rapor dosyası mı (yoksa klasör mü)?"""
    return out is not None and out.suffix.lower() in REPORT_SUFFIXES and not out.is_dir()


def _report_paths(files: list[Path], out: Path | None) -> list[Path]:
    """Her log için HTML rapor yolu; hiçbir rapor aynı çalıştırmadaki başka bir raporun üzerine yazılmaz.

    Aynı ada düşen loglar önce klasör adıyla (``--out`` altında ``a/ucus.bin`` ve ``b/ucus.bin``), sonra
    uzantıyla (``ucus.bin`` ve ``ucus.ulg``), gerekirse sıra numarasıyla ayrılır.
    """
    if out is not None and len(files) == 1 and _is_report_file(out):
        return [out.with_suffix(".html") if out.suffix.lower() == ".pdf" else out]
    stems = [f.stem for f in files]

    def clashes() -> list[list[int]]:  # Windows/macOS'ta büyük-küçük harf farkı aynı dosyadır
        groups: dict[str, list[int]] = {}
        for i, f in enumerate(files):
            groups.setdefault(str((out or f.parent) / stems[i]).casefold(), []).append(i)
        return [g for g in groups.values() if len(g) > 1]

    for group in clashes():
        if len({files[i].resolve().parent for i in group}) > 1:
            for i in group:
                stems[i] = f"{files[i].resolve().parent.name}_{stems[i]}"
    for group in clashes():
        for i in group:
            stems[i] += "_" + files[i].suffix[1:]
    while left := clashes():
        for group in left:
            for n, i in enumerate(group[1:], 2):
                stems[i] += f"_{n}"
    return [(out or f.parent) / f"{stem}_rapor.html" for f, stem in zip(files, stems, strict=True)]


def _llm_summary(result: Any, model: str | None) -> tuple[str | None, str | None]:
    from fla.llm.client import LLMUnavailableError, OllamaClient
    from fla.llm.prompts import summarize

    try:
        client = OllamaClient(model=model)
        with console.status("Yerel dil modeli özet yazıyor..."):
            text = summarize(result, client)
        return text, client.model
    except LLMUnavailableError as exc:
        _say("LLM kullanılamadı:", f"{exc} — şablon tabanlı özet kullanılıyor.", style="yellow", to=err)
        return None, None


# ---------------------------------------------------------------------- info / params
@app.command()
def info(
    log: Path = typer.Argument(..., help="Log dosyası."), no_cache: bool = typer.Option(False, "--no-cache")
) -> None:
    """Log hakkında özet bilgi: sürüm, süre, mesaj tipleri, kullanılabilir tablolar."""
    from fla.parsers import load_log
    from fla.summary import flight_summary

    with _reading(log):
        flight = load_log(str(log), use_cache=not no_cache)
        s = flight_summary(flight)
    t = Table(title=Text(log.name), show_header=False, title_style="bold")
    t.add_column(style="bold")
    t.add_column()
    rows = [
        ("Otopilot", flight.autopilot),
        ("Araç tipi", flight.vehicle_type),
        ("Firmware", flight.firmware_version or "-"),
        ("Kart", flight.board or "-"),
        ("Başlangıç (UTC)", str(flight.start_time_utc) if flight.start_time_utc is not None else "-"),
        ("Log süresi", _fmt_t(flight.duration_s)),
        ("Arm'lı süre", _fmt_t(s.get("armed_s"))),
        ("Havada", _fmt_t(s.get("airborne_s"))),
        ("Uçuş sayısı", str(s.get("flights"))),
        ("Parametre", str(len(flight.params))),
        ("Olay", str(len(flight.events))),
        ("Tablolar", ", ".join(flight.available_tables())),
        ("Okuyucu", f"{flight.meta.get('engine', '-')} ({flight.meta.get('parse_s', 0)} sn)"),
    ]
    if flight.meta.get("bad_bytes"):
        rows.append(("Bozuk bayt", str(flight.meta["bad_bytes"])))
    for k, v in rows:
        _row(t, k, v)
    console.print(t)
    counts = flight.meta.get("message_counts") or {}
    if counts:
        mt = Table(title="Mesaj tipleri", header_style="bold")
        mt.add_column("Tip")
        mt.add_column("Adet", justify="right")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:40]:
            _row(mt, k, str(v))
        console.print(mt)
    if s.get("modes"):
        _say("Modlar:", ", ".join(f"{m['mode']} ({_fmt_t(m['duration_s'])})" for m in s["modes"]), style="")


@app.command()
def params(
    log: Path = typer.Argument(..., help="Log dosyası."),
    grep: str | None = typer.Option(None, "--grep", "-g", help="Parametre adında ara (ör. ATC_RAT)."),
    changes: bool = typer.Option(False, "--changes", help="Yalnızca uçuşta değişen parametreler."),
) -> None:
    """Log'daki parametreleri ve uçuş sırasında değişenleri listeler."""
    from fla.parsers import load_log

    with _reading(log):
        flight = load_log(str(log))
    if changes:
        t = Table(title="Uçuşta değişen parametreler", header_style="bold")
        for c in ("Zaman", "Parametre", "Eski", "Yeni"):
            t.add_column(c)
        for p in flight.param_changes:
            _row(t, _fmt_t(p["t"]), p["name"], f"{p['old']:g}", f"{p['new']:g}")
        console.print(t if flight.param_changes else "[dim]Uçuşta parametre değişikliği yok.[/]")
        return
    t = Table(header_style="bold")
    t.add_column("Parametre")
    t.add_column("Değer", justify="right")
    for k in sorted(flight.params):
        if grep and grep.upper() not in k.upper():
            continue
        _row(t, k, f"{flight.params[k]:g}")
    console.print(t)


# ---------------------------------------------------------------------- demo / senaryolar
@app.command()
def demo(
    directory: Path = typer.Argument(Path("demo_logs"), help="Logların yazılacağı klasör."),
    scenario: list[str] | None = typer.Option(
        None, "--scenario", "-s", help="Senaryo adı/no (tekrarlanabilir)."
    ),
    seed: int = typer.Option(0, help="Rastgelelik tohumu."),
    run: bool = typer.Option(True, "--analyze/--no-analyze", help="Üretilen logları analiz et."),
    px4: bool = typer.Option(False, "--px4", help="PX4 ULog (.ulg) formatında da üret."),
    swarm_demo: bool = typer.Option(False, "--swarm", help="3 araçlı sürü demosu da üret (klasör/swarm)."),
) -> None:
    """Etiketli örnek loglar üretir (SITL gerekmez) ve analiz eder — aracı denemenin en hızlı yolu."""
    from fla.sim.scenarios import generate_all, select_scenarios

    try:
        chosen = select_scenarios(scenario)
    except KeyError as exc:
        raise _fail("Hata:", _reason(exc)) from exc
    if swarm_demo:
        from fla.sim.swarm import generate_swarm

        sp = generate_swarm(directory / "swarm", seed=seed)
        _say("Sürü demosu:", f"{sp[0].parent}  →  fla swarm {sp[0].parent} --open")

    paths = generate_all(directory, seed=seed, names=scenario or None)
    if px4:
        from fla.sim.ulog_writer import write_ulg

        for s in chosen:
            p = directory / f"{s.id:02d}_{s.name}.ulg"
            write_ulg(s.simulate(seed), str(p))
            paths.append(p)
    _say(f"{len(paths)} log üretildi:", directory.resolve())
    if not run:
        return
    from fla.pipeline import analyze_path
    from fla.sim.scenarios import SCENARIOS_BY_NAME

    t = Table(title="Demo sonuçları", header_style="bold")
    for c in ("Log", "Skor", "Bulgular (uyarı/kritik)", "Beklenen"):
        t.add_column(c)
    for p in paths:
        r = analyze_path(str(p), use_cache=False)
        name = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
        sc = SCENARIOS_BY_NAME.get(name)
        codes = sorted({f.code for f in r.findings if f.severity.value != "info"})
        exp = sorted((sc.expected | sc.expected_security) if sc else [])
        color = {"İyi": "green", "Dikkat": "yellow", "Kötü": "red"}[r.score_label]
        t.add_row(p.name, Text(str(r.score), style=color), ", ".join(codes) or "-", ", ".join(exp) or "-")
    console.print(t)
    _say("Bir raporu görmek için:", f"fla analyze {paths[0]} --open", style="")


@app.command()
def scenarios() -> None:
    """Test senaryolarını ve beklenen bulgu kodlarını listeler."""
    from fla.sim.scenarios import SCENARIOS

    t = Table(header_style="bold")
    for c in ("No", "Ad", "Açıklama", "Beklenen bulgular"):
        t.add_column(c)
    for s in SCENARIOS:
        t.add_row(str(s.id), s.name, s.title_tr, ", ".join(sorted(s.expected | s.expected_security)) or "-")
    console.print(t)


@app.command()
def dataset(
    directory: Path = typer.Argument(..., help="Veri setinin yazılacağı klasör."),
    seeds: int = typer.Option(3, "--seeds", "-n", min=1, help="Senaryo başına farklı tohum (log) sayısı."),
    scenario: list[str] | None = typer.Option(None, "--scenario", "-s", help="Yalnızca bu senaryolar."),
    px4: bool = typer.Option(False, "--px4", help="Her log için PX4 .ulg kopyası da üret."),
) -> None:
    """Etiketli arıza veri seti dışa aktarır: loglar + labels.json (arıza zaman aralıkları)."""
    from fla.sim.dataset import export_dataset

    try:
        with console.status("Veri seti üretiliyor...") as st:
            man = export_dataset(
                directory, seeds=range(seeds), names=scenario or None, px4=px4,
                progress=lambda m: st.update(f"Veri seti üretiliyor: {m}"),
            )  # fmt: skip
    except KeyError as exc:
        raise _fail("Hata:", _reason(exc)) from exc
    n_files = sum(len(e["files"]) for e in man["entries"])
    _say(f"{n_files} log + labels.json yazıldı:", Path(directory).resolve())


@app.command("analyzers")
def list_analyzers() -> None:
    """Kayıtlı analiz modüllerini listeler."""
    from fla.analyzers import discover

    t = Table(header_style="bold")
    for c in ("Modül", "Başlık", "Kategori", "Gereken veri"):
        t.add_column(c)
    for name, cls in discover().items():
        t.add_row(name, cls.title_tr, cls.category, ", ".join(cls.required) or "-")
    console.print(t)


# ---------------------------------------------------------------------- sürü / karşılaştırma
@app.command()
def swarm(
    logs: list[Path] = typer.Argument(..., help="Sürüdeki her İHA'nın logu."),
    min_sep: float | None = typer.Option(
        None,
        "--min-sep",
        help="Minimum güvenli ayrılma mesafesi (m). Varsayılan: swarm.min_separation_m (3).",
    ),
    out: Path = typer.Option(Path("filo_raporu.html"), "--out", "-o", help="Filo raporu (HTML)."),
    formation: Path | None = typer.Option(
        None, "--formation", help="Hedef formasyon dosyası (JSON, isteğe bağlı)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Sonucu JSON olarak yaz."),
    open_report: bool = typer.Option(False, "--open", help="Raporu tarayıcıda aç."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Kendi eşik dosyanız (YAML)."),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Araç profili: small, large, liion..."),
) -> None:
    """Çoklu İHA (sürü) analizi: zaman senkronizasyonu, araçlar arası mesafe, ayrılma ihlali, filo sağlığı."""
    from fla.swarm.compare import analyze_swarm
    from fla.swarm.report import write_swarm_html

    files = collect_logs(logs)
    if len(files) < 2:
        raise _fail("Sürü analizi için en az 2 farklı log gerekli.")
    cfg = _load_cfg(config, profile)
    try:
        with console.status("Loglar okunuyor ve senkronize ediliyor..."):
            res = analyze_swarm(
                [str(f) for f in files], min_sep=min_sep, cfg=cfg,
                formation_path=str(formation) if formation else None,
            )  # fmt: skip
    except (OSError, ValueError) as exc:
        raise _fail("Sürü analizi yapılamadı:", _reason(exc)) from exc
    if json_out:
        sys.stdout.buffer.write(
            json.dumps(res.to_dict(), ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        )
    else:
        t = Table(title="Filo sağlık tablosu", header_style="bold")
        for c in ("İHA", "Skor", "Kritik", "Uyarı", "Senkron"):
            t.add_column(c)
        for v in res.vehicles:
            _row(t, v["name"], str(v["score"]), str(v["critical"]), str(v["warning"]), v["sync"])
        console.print(t)
        console.print(Text.assemble("En zayıf halka: ", (res.weakest, "bold red")))
        md = res.min_distance
        if md is not None:
            style = "red" if md < res.min_sep else "green"
            console.print(
                Text.assemble("Minimum araçlar arası mesafe: ", (f"{md:.1f} m", style), f" ({res.min_pair})")
            )
        for f in res.findings:
            console.print(
                f"[{SEV_STYLE[f.severity.value]}]{SEV_TR[f.severity.value]}[/] {escape(f.title)}: "
                f"{escape(f.description)}"
            )
    try:
        write_swarm_html(res, out)
    except OSError as exc:
        raise _fail("Rapor yazılamadı:", f"{out} ({_reason(exc)}).") from exc
    if not json_out:
        _say("Filo raporu:", out)
    if open_report:
        webbrowser.open(out.resolve().as_uri())


@app.command()
def compare(
    before: Path = typer.Argument(..., help="Önceki uçuş (ör. PID değişikliği öncesi)."),
    after: Path = typer.Argument(..., help="Sonraki uçuş."),
    json_out: bool = typer.Option(False, "--json", help="Sonucu JSON olarak yaz."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Kendi eşik dosyanız (YAML)."),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Araç profili: small, large, liion..."),
) -> None:
    """İki uçuşu karşılaştırır: skor, metrikler, bulgular ve parametre farkları (öncesi/sonrası)."""
    from fla.compare import compare_results, fmt_value
    from fla.pipeline import analyze_path

    cfg = _load_cfg(config, profile)  # yapılandırma hatası, log hatası gibi görünmesin
    cfg_path = str(config) if config else None
    with _reading(before):
        ra = analyze_path(str(before), config_path=cfg_path, profile=profile)
    with _reading(after):
        rb = analyze_path(str(after), config_path=cfg_path, profile=profile)
    cmp = compare_results(ra, rb, cfg)
    if json_out:
        sys.stdout.buffer.write(json.dumps(cmp, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
        return
    console.print(Panel(f"Skor: {cmp['score_before']} → {cmp['score_after']} ({cmp['score_delta']:+d})",
                        title=Text(f"{before.name} → {after.name}"), expand=False))  # fmt: skip
    for key, label in (("resolved", "[green]Giderilen bulgular:[/]"), ("new", "[red]Yeni bulgular:[/]")):
        if cmp[key]:
            console.print(f"{label} " + "; ".join(escape(f"{cmp['titles'][c]} ({c})") for c in cmp[key]))
    t = Table(title="Metrik değişimleri", header_style="bold")
    for c in ("Metrik", "Önce", "Sonra", "Değişim"):
        t.add_column(c)
    for m in cmp["metrics"]:
        _row(t, m["name"], fmt_value(m["before"]), fmt_value(m["after"]), m["change"])
    console.print(t)
    if cmp["param_diff"]:
        pt = Table(title="Parametre farkları", header_style="bold")
        for c in ("Parametre", "Önce", "Sonra"):
            pt.add_column(c)
        for p in cmp["param_diff"][:40]:
            _row(pt, p["name"], f"{p['before']:g}" if p["before"] is not None else "-",
                 f"{p['after']:g}" if p["after"] is not None else "-")  # fmt: skip
        console.print(pt)


@app.command()
def tlog(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Telemetri logu (.tlog)."),
    json_out: bool = typer.Option(False, "--json", help="Sonucu JSON olarak yaz."),
    show_commands: bool = typer.Option(False, "--commands", "-c", help="Tüm komutları listele."),
    config: Path | None = typer.Option(None, "--config", help="Kendi eşik dosyanız (YAML)."),
) -> None:
    """Telemetri logu (.tlog) güvenlik denetimi: MAVLink imzalama, MAVLink1, komut kaynakları."""
    from fla.security.tlog_audit import audit_tlog

    cfg = _load_cfg(config, None)
    with _reading(path):
        a = audit_tlog(path, cfg)
    if json_out:
        sys.stdout.buffer.write(json.dumps(a.to_dict(), ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
        return
    veh = ", ".join(f"{k} ({v})" for k, v in sorted(a.vehicles.items())) or "-"
    console.print(
        Panel(
            f"Süre {_fmt_t(a.duration_s)} · {a.packets} paket · MAVLink2 %{100 * a.mavlink2 / max(a.packets, 1):.0f} · "
            f"imzalı %{100 * a.signed_fraction:.0f}\nAraçlar: {veh} · GCS: {', '.join(map(str, sorted(a.gcs))) or '-'}",
            title=f"Telemetri denetimi: {escape(path.name)}",
            expand=False,
        )
    )
    st = Table(title="Paket kaynakları (sysid/compid)", header_style="bold")
    for col in ("Kaynak", "Paket", "İmzalı", "MAVLink1", "En sık mesajlar"):
        st.add_column(col)
    for k, v in list(a.sources.items())[:12]:
        st.add_row(
            k,
            str(v["packets"]),
            str(v["signed"]),
            str(v["mavlink1"]),
            escape(", ".join(list(v["types"])[:4])),
        )
    console.print(st)
    if show_commands and a.commands:
        ct = Table(title="Komutlar", header_style="bold")
        for col in ("Zaman", "Kaynak", "Hedef", "Komut", "İmzalı"):
            ct.add_column(col)
        for x in a.commands[:200]:
            ct.add_row(
                _fmt_t(x["t"]),
                x["source"],
                str(x["target"]),
                escape(x["what"]),
                "evet" if x["signed"] else "hayır",
            )
        console.print(ct)
    if not a.findings:
        console.print("[green]Bağlantı güvenliği sorunu bulunmadı.[/]")
    for f in a.findings:
        color = {"critical": "red", "warning": "yellow"}.get(f.severity.value, "cyan")
        console.print(
            f"[{color}]● {escape(f.title)}[/] [dim]({f.code})[/]\n  {escape(f.description)}\n  [dim]→ {escape(f.recommendation)}[/]"
        )
    if any(f.severity.value == "critical" for f in a.findings):
        raise typer.Exit(2)


def _live_panel(mon: Any, connection: str) -> Any:
    from rich.console import Group

    st = mon.state

    def g(k: str, fmt: str = "{}", none: str = "-") -> str:
        v = st.get(k)
        return none if v is None else fmt.format(v)

    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    arm = "[red]ARM[/]" if mon.armed else "[green]disarm[/]"
    t.add_row(
        "Bağlantı",
        f"{escape(connection)} · sysid {g('sysid')} · {g('autopilot')} · {arm} · {g('packets')} paket",
    )
    bat = f"{g('voltage', '{:.2f} V')} · hücre {g('cell_v', '{:.2f} V')} ({g('cells', '{}S')})"
    bat += f" · {g('current', '{:.1f} A')} · %{g('remaining')}"
    t.add_row("Batarya", bat)
    t.add_row("GPS", f"fix {g('gps_fix')} · {g('sats')} uydu · HDOP {g('hdop', '{:.1f}')}")
    vib = st.get("vibe")
    t.add_row(
        "Titreşim", "x/y/z " + ("/".join(f"{v:.1f}" for v in vib) if vib else "-") + f" m/s² · EKF {g('ekf')}"
    )
    t.add_row(
        "Tutum",
        f"roll {g('roll')}° · pitch {g('pitch')}° · irtifa {g('alt_rel', '{:.1f} m')} · Vcc {g('vcc', '{:.2f} V')}",
    )
    if st.get("esc_temp"):
        t.add_row(
            "ESC",
            " · ".join(
                f"{k}: {v}°C/{st.get('esc_rpm', {}).get(k, '-')} rpm"
                for k, v in sorted(st["esc_temp"].items())
            ),
        )
    if st.get("motors"):
        t.add_row("Motor PWM", " ".join(str(v) for v in st["motors"]))
    at = Table(title="Son uyarılar", header_style="bold", expand=True)
    for col in ("Saat", "Seviye", "Uyarı"):
        at.add_column(col)
    for a in mon.alerts[-8:][::-1]:
        color = {"critical": "red", "warning": "yellow"}.get(a.severity.value, "cyan")
        is_clock = 1e9 < a.t < 1e10  # bozuk zaman damgası saate çevrilmez: Windows'ta OSError verir
        at.add_row(time.strftime("%H:%M:%S", time.localtime(a.t)) if is_clock else f"{a.t:.0f}",
                   f"[{color}]{a.severity.value}[/]", escape(a.message))  # fmt: skip
    return Panel(Group(t, at), title="fla live — canlı telemetri (Ctrl+C ile çık)", expand=False)


@app.command()
def live(
    connection: str = typer.Argument(
        ...,
        help="udpin:0.0.0.0:14550, tcp:127.0.0.1:5760, COM5, /dev/ttyUSB0 veya yeniden oynatma için .tlog",
    ),
    baud: int = typer.Option(57600, "--baud", "-b", help="Seri port hızı."),
    duration: float | None = typer.Option(None, "--duration", "-d", help="Bu kadar saniye sonra dur."),
    record: Path | None = typer.Option(None, "--record", "-r", help="Akışı .tlog olarak kaydet."),
    request_hz: int | None = typer.Option(
        None,
        "--request-hz",
        min=1,
        max=50,
        help="Veri akışlarını araçtan bu hızda iste (ArduPilot'a doğrudan bağlanırken; araca paket gönderir).",
    ),
    cells: int | None = typer.Option(
        None, "--cells", min=1, max=24, help="Bataryanın hücre sayısı (ör. 6S için 6); verilmezse bulunur."
    ),
    json_out: bool = typer.Option(
        False, "--json", help="Her uyarıyı bir JSON satırı olarak yaz (panel yok)."
    ),
    config: Path | None = typer.Option(None, "--config", "-c", help="Kendi eşik dosyanız (YAML)."),
    profile: str | None = typer.Option(None, "--profile", "-p", help="Araç profili: small, large, liion..."),
) -> None:
    """Canlı MAVLink telemetrisini izler: titreşim, batarya, GPS, EKF, ESC, doyum, bağlantı kaybı uyarıları."""
    from fla.live import run

    cfg = _load_cfg(config, profile)
    if cells is not None:
        cfg = {**cfg, "battery": {**cfg["battery"], "cells": cells}}
    try:
        mon = _run_live(run, connection, json_out, cfg=cfg, baud=baud, duration_s=duration,
                        record=str(record) if record else None, request_hz=request_hz)  # fmt: skip
    except ImportError as exc:
        raise _fail("Seri bağlantı için pyserial gerekli:", f"pip install pyserial ({exc})") from exc
    except (OSError, ValueError) as exc:
        raise _fail(f"{connection}: bağlantı hatası —", _reason(exc)) from exc
    if not json_out:
        n = {s: sum(a.severity.value == s for a in mon.alerts) for s in ("critical", "warning")}
        console.print(
            f"{mon.state.get('packets', 0)} paket işlendi · {n['critical']} kritik, {n['warning']} uyarı"
        )
        if record:
            _say("Kayıt:", f"{record} (sonra: fla tlog {record})", style="")
    if any(a.severity.value == "critical" for a in mon.alerts):
        raise typer.Exit(2)


def _run_live(run: Any, connection: str, json_out: bool, **options: Any) -> Any:
    if json_out:

        def emit(mon: Any, new: list[Any]) -> None:
            for a in new:
                sys.stdout.buffer.write(json.dumps(a.to_dict(), ensure_ascii=False).encode("utf-8") + b"\n")
                sys.stdout.flush()

        return run(connection, on_update=emit, **options)
    from rich.live import Live

    last = [0.0]
    with Live(console=console, refresh_per_second=4, transient=False) as lv:

        def update(mon: Any, new: list[Any]) -> None:
            now = time.monotonic()
            if new or now - last[0] > 0.25:
                last[0] = now
                lv.update(_live_panel(mon, connection))

        mon = run(connection, on_update=update, **options)
        lv.update(_live_panel(mon, connection))
    return mon


# ---------------------------------------------------------------------- LLM
@app.command()
def ask(
    log: Path = typer.Argument(..., help="Log dosyası."),
    question: str = typer.Argument(..., help="Log hakkında soru (Türkçe)."),
    model: str | None = typer.Option(None, "--model", help="Ollama model adı."),
) -> None:
    """Log hakkında yerel LLM'e soru sorar (yalnızca bulgulara ve özet metriklere dayanır)."""
    from fla.llm.client import LLMUnavailableError, OllamaClient
    from fla.llm.prompts import answer_question
    from fla.pipeline import analyze_path

    with _reading(log):
        result = analyze_path(str(log))
    try:
        client = OllamaClient(model=model)
        with console.status("Yanıt hazırlanıyor..."):
            text = answer_question(result, question, client)
    except LLMUnavailableError as exc:
        _say("LLM kullanılamıyor:", exc, style="red", to=err)
        err.print("Kurulum: https://ollama.com → [bold]ollama pull qwen2.5:7b[/]")
        raise typer.Exit(1) from exc
    console.print(Panel(Text(text), title=f"Yanıt ({client.model})", border_style="blue"))


# ---------------------------------------------------------------------- ML
@ml_app.command("train")
def ml_train(
    logs: list[Path] = typer.Argument(..., help="NORMAL uçuş logları (dosya/klasör)."),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Model dosyası (varsayılan: kullanıcı veri klasörü)."
    ),
    model_type: str = typer.Option(
        "iforest", "--model", help="iforest | ocsvm | autoencoder | lstm (PyTorch)"
    ),
) -> None:
    """Normal uçuşlardan anomali modeli eğitir."""
    from fla.ml.detect import default_model_path, train_from_logs

    files = collect_logs(logs)
    if not files:
        raise _fail("Eğitim için log bulunamadı.")
    try:
        with console.status(escape(f"{len(files)} log ile {model_type} eğitiliyor...")):
            path, info_ = train_from_logs([str(f) for f in files], model_type=model_type, out=out)
    except (ImportError, OSError, ValueError) as exc:
        raise _fail("Model eğitilemedi:", _reason(exc)) from exc
    for name, why in info_["skipped"].items():
        _say(
            f"{Path(name).name}: atlandı —", why.removeprefix(f"{Path(name).name}: "), style="yellow", to=err
        )
    _say("Model kaydedildi:", f"{path}  ({info_['n_windows']} pencere, {info_['n_features']} öznitelik)")
    if out is None:
        _say("Varsayılan model konumu:", default_model_path(model_type), style="dim")


@ml_app.command("evaluate")
def ml_evaluate(
    seeds: int = typer.Option(3, min=1, help="Her senaryo için tohum sayısı."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Sonuçları JSON olarak kaydet."),
    models: str = typer.Option(
        "iforest,autoencoder", "--models", help="Virgülle ayrılmış ML modelleri (ilki hibritte kullanılır)."
    ),
) -> None:
    """Sentetik etiketli senaryolarda kural / ML / hibrit karşılaştırması (precision, recall, F1, gecikme)."""
    from fla.ml.detect import MODEL_TYPES
    from fla.ml.evaluate import evaluate

    mts = tuple(m.strip() for m in models.split(",") if m.strip())
    bad = [m for m in mts if m not in MODEL_TYPES]
    if not mts or bad:
        raise _fail("Bilinmeyen model:", f"{', '.join(bad) or '-'} (seçenekler: {', '.join(MODEL_TYPES)})")
    try:
        with console.status("Senaryolar üretiliyor ve değerlendiriliyor (birkaç dakika sürebilir)..."):
            res = evaluate(n_seeds=seeds, model_types=mts)
    except ImportError as exc:
        raise _fail(str(exc)) from exc
    t = Table(title="Arıza tespiti karşılaştırması", header_style="bold")
    for c in ("Yöntem", "Precision", "Recall", "F1", "Ort. gecikme (s)", "Normal uçuşta yanlış alarm"):
        t.add_column(c)
    for name, m in res["methods"].items():
        lat = m.get("mean_latency_s")
        t.add_row(name, f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['f1']:.2f}",
                  f"{lat:.1f}" if lat is not None else "-", f"%{100 * m['false_alarm_rate']:.1f}")  # fmt: skip
    console.print(t)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        _say("Kaydedildi:", out)


# ---------------------------------------------------------------------- web / api
def _needs_python(what: str, extra: str) -> None:
    """Python gerektirmeyen pakette (PyInstaller) bulunmayan sunucular için açıklama yazıp çıkar."""
    if getattr(sys, "frozen", False):
        err.print(
            f"[yellow]{what} Python gerektirmeyen paket sürümünde yok.[/] Raporlar için [bold]fla analyze LOG --open[/] "
            f'kullanın. {what} için Python ile kurun: pip install -e ".\\[{extra}]"'
        )
        raise typer.Exit(1)


@app.command()
def web(
    port: int = typer.Option(8501, min=1, max=65535, help="Port."),
    host: str = typer.Option("localhost", help="Adres (ağdan erişim için 0.0.0.0)."),
    headless: bool = typer.Option(False, "--headless", help="Tarayıcıyı otomatik açma (sunucu/Docker)."),
) -> None:
    """Web arayüzünü (Streamlit) başlatır."""
    import subprocess

    _needs_python("Web arayüzü", "web")
    try:
        import streamlit  # noqa: F401
    except ImportError as exc:
        err.print('[red]Streamlit kurulu değil:[/] pip install -e ".\\[web]"')
        raise typer.Exit(1) from exc
    _load_cfg(None, None)  # hatalı FLA_CONFIG sayfada değil, başlarken bildirilsin
    app_path = Path(__file__).parent / "web" / "streamlit_app.py"
    console.print(f"Web arayüzü: [bold]http://{host}:{port}[/]  (durdurmak için Ctrl+C)")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port),
           "--server.address", host, "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal",
           "--server.maxUploadSize", "1024", "--server.headless", str(headless).lower()]  # fmt: skip
    if os.name == "posix":
        # Bu sürecin yerini Streamlit alır: durdurma sinyali (docker stop, systemd) doğrudan ona ulaşır. Arada bir
        # üst süreç kalsaydı o kapanınca Streamlit yetim kalır, port dolu görünürdü.
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, cmd)
    elif subprocess.run(cmd, check=False).returncode:  # ör. port dolu
        raise typer.Exit(1)


@app.command()
def api(
    port: int = typer.Option(8000, min=1, max=65535, help="Port."),
    host: str = typer.Option("127.0.0.1", help="Adres."),
) -> None:
    """REST API sunucusunu (FastAPI) başlatır. Belgeler: /docs"""
    _needs_python("REST API", "api")
    try:
        import uvicorn
    except ImportError as exc:
        err.print('[red]FastAPI/uvicorn kurulu değil:[/] pip install -e ".\\[api]"')
        raise typer.Exit(1) from exc
    _load_cfg(None, None)  # FLA_CONFIG hatalıysa her istekte değil, başlarken bildir
    console.print(f"API: [bold]http://{host}:{port}/docs[/]")
    uvicorn.run("fla.web.api.app:app", host=host, port=port)


# ---------------------------------------------------------------------- config / cache
@config_app.command("init")
def config_init(
    path: Path = typer.Argument(Path("thresholds.yaml"), help="Yazılacak dosya."),
    force: bool = typer.Option(False, "--force", help="Var olan dosyanın üzerine yaz."),
) -> None:
    """Varsayılan eşik dosyasını düzenlemeniz için kopyalar."""
    from importlib import resources

    if path.exists() and not force:
        raise _fail(f"{path} zaten var.", "Üzerine yazmak için --force kullanın.")
    text = resources.files("fla.data").joinpath("thresholds.yaml").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _say("Yazıldı:", f"{path}  — kullanmak için: fla analyze log.bin --config {path}")


@config_app.command("show")
def config_show(
    section: str | None = typer.Argument(None, help="Yalnızca bu bölüm (ör. vibration)."),
    config: Path | None = typer.Option(None, "--config", "-c"),
    profile: str | None = typer.Option(None, "--profile", "-p"),
) -> None:
    """Geçerli (birleştirilmiş) eşik değerlerini gösterir."""
    import yaml

    cfg = _load_cfg(config, profile)
    if section and section not in cfg:
        raise _fail("Bölüm bulunamadı:", f"{section}. Mevcut: {', '.join(cfg)}")
    data = cfg[section] if section else cfg
    console.print(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), markup=False)


@cache_app.command("info")
def cache_info() -> None:
    """Önbellek konumu ve boyutu."""
    from fla import cache

    _say("Konum:", f"{cache.cache_dir()}\nBoyut: {cache.size_bytes() / 1e6:.1f} MB", style="")


@cache_app.command("clear")
def cache_clear() -> None:
    """Önbelleği temizler."""
    from fla import cache

    n = cache.clear()
    console.print(f"[green]{n} önbellek kaydı silindi.[/]")


def main() -> None:
    # Windows eski konsollarında Türkçe karakterler için
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.encoding and stream.encoding.lower() not in ("utf-8", "utf8"):
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):  # pragma: no cover
            pass
    try:
        app()
    except OSError as exc:  # yazma izni yok, disk dolu ... (komutların kendi iletisi yoksa)
        log.debug("dosya hatası", exc_info=exc)
        _say("Hata:", f"{_reason(exc)}{f': {exc.filename}' if exc.filename else ''}", style="red", to=err)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
