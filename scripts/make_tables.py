# Genera tablas oficiales en Markdown directamente desde results/metricas_reporte_*.json
# y results/dataset_stats.json para garantizar 100% de trazabilidad entre JSON y docs.
# Uso:
#     python scripts/make_tables.py
#     python scripts/make_tables.py --write-docs

import argparse
import glob
import json
from pathlib import Path
import numpy as np

CLASSES = ["biological", "cardboard", "glass", "metal", "paper", "plastic"]
OOD_ORDER = ["battery", "clothes", "shoes", "trash"]


def load_reports():
    reports = {}
    for f in sorted(glob.glob("results/metricas_reporte_*.json")):
        with open(f, encoding="utf-8") as fp:
            r = json.load(fp)
        reports[(r["model"], r["seed"])] = r
    return reports


def build_markdown_tables(reports: dict, stats: dict) -> str:
    lines = []

    # Tabla 1: Resultados por corrida y semilla
    lines.append(
        "### Tabla 1. Desempeño detallado en prueba In-Distribution (ID-Test, N = 774) por arquitectura y semilla"
    )
    lines.append("")
    lines.append(
        "| Modelo | Semilla | Accuracy ID-Test | Macro-F1 | Umbral τ (Val 95%) | Cobertura ID-Test | Acc. Selectiva (p ≥ τ) | Latencia CPU (p50 / p95) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for model, seed in [
        ("clase", 42),
        ("clase", 123),
        ("clase", 777),
        ("mejorada", 42),
        ("mejorada", 123),
        ("mejorada", 777),
        ("baseline_tl", 42),
    ]:
        r = reports[(model, seed)]
        acc = r["id_test_metrics"]["accuracy"] * 100
        f1 = r["id_test_metrics"]["macro_f1"]
        tau = r["tau_calibrated"]
        cov = r["id_test_coverage_at_tau"] * 100
        sel = r["id_test_selective_accuracy_at_tau"] * 100
        p50 = r["cpu_latency_benchmark"]["median_ms"]
        p95 = r["cpu_latency_benchmark"]["p95_ms"]
        lines.append(
            f"| `{model}` | `{seed}` | {acc:.2f} % | {f1:.4f} | {tau:.4f} | {cov:.2f} % | {sel:.2f} % | {p50:.2f} / {p95:.2f} ms |"
        )
    lines.append("")

    # Tabla 2: Consolidado mu +- sigma
    lines.append(
        "### Tabla 2. Resumen estadístico consolidado en ID-Test (media ± desviación estándar, n = 3 semillas)"
    )
    lines.append("")
    lines.append(
        "| Arquitectura | Enfoque | Accuracy ID-Test | Macro-F1 | Latencia CPU (p50) | Modelo Seleccionado |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
    for model, desc, sel_model in [
        ("clase", "CNN propia (3 bloques, curso)", "`modelo_clase_seed42.keras`"),
        (
            "mejorada",
            "CNN propia (4 bloques, curso)",
            "`modelo_mejorada_seed777.keras`",
        ),
    ]:
        runs = [reports[(model, s)] for s in (42, 123, 777)]
        accs = np.array([r["id_test_metrics"]["accuracy"] * 100 for r in runs])
        f1s = np.array([r["id_test_metrics"]["macro_f1"] for r in runs])
        p50s = np.array([r["cpu_latency_benchmark"]["median_ms"] for r in runs])
        lines.append(
            f"| **`{model}`** | {desc} | **{accs.mean():.2f} ± {accs.std(ddof=1):.2f} %** | **{f1s.mean():.4f} ± {f1s.std(ddof=1):.4f}** | ~{p50s.mean():.1f} ms | {sel_model} |"
        )
    r_tl = reports[("baseline_tl", 42)]
    lines.append(
        f"| **`baseline_tl`** | Transfer Learning (`MobileNetV2`, ref.) | **{r_tl['id_test_metrics']['accuracy'] * 100:.2f} %** *(1 seed)* | **{r_tl['id_test_metrics']['macro_f1']:.4f}** *(1 seed)* | ~{r_tl['cpu_latency_benchmark']['median_ms']:.1f} ms | `modelo_baseline_tl_seed42.keras` |"
    )
    lines.append("")

    # Tabla 3: Desglose por clase
    lines.append(
        "### Tabla 3. Desglose de F1-Score por clase en ID-Test (mejor corrida y media de 3 semillas)"
    )
    lines.append("")
    lines.append(
        "| Clase ID | Soporte | `clase` (seed 42) | `clase` (media 3 seeds) | `mejorada` (seed 777) | `mejorada` (media 3 seeds) | `baseline_tl` (seed 42) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    r_c42 = reports[("clase", 42)]["id_test_metrics"]["per_class"]
    r_m777 = reports[("mejorada", 777)]["id_test_metrics"]["per_class"]
    r_tl_pc = r_tl["id_test_metrics"]["per_class"]
    for cls in CLASSES:
        sup = r_c42[cls]["support"]
        c_mean = np.mean(
            [
                reports[("clase", s)]["id_test_metrics"]["per_class"][cls]["f1_score"]
                for s in (42, 123, 777)
            ]
        )
        m_mean = np.mean(
            [
                reports[("mejorada", s)]["id_test_metrics"]["per_class"][cls][
                    "f1_score"
                ]
                for s in (42, 123, 777)
            ]
        )
        lines.append(
            f"| `{cls}` | {sup} | {r_c42[cls]['f1_score']:.4f} | {c_mean:.4f} | {r_m777[cls]['f1_score']:.4f} | {m_mean:.4f} | {r_tl_pc[cls]['f1_score']:.4f} |"
        )
    lines.append("")

    # Tabla 4: Evaluación OOD
    total_ood = sum(stats["ood_counts"][c] for c in OOD_ORDER)
    lines.append(
        f"### Tabla 4. Evaluación ciega Out-Of-Distribution (OOD, N = {total_ood:,}) con τ calibrado al 95 % de cobertura ID"
    )
    lines.append("")
    lines.append(
        "| Clase OOD | Imágenes (N) | `clase` (seed 42) Rechazo | `clase` (seed 42) Conf. Media | `mejorada` (seed 777) Rechazo | `baseline_tl` (seed 42) Rechazo |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    ood_c42 = reports[("clase", 42)]["ood_blind_evaluation"]
    ood_m777 = reports[("mejorada", 777)]["ood_blind_evaluation"]
    ood_tl = r_tl["ood_blind_evaluation"]
    for cls in OOD_ORDER:
        n = ood_c42[cls]["count"]
        rc = ood_c42[cls]["rejection_rate_tpr_ood"] * 100
        cc = ood_c42[cls]["mean_max_confidence"]
        rm = ood_m777[cls]["rejection_rate_tpr_ood"] * 100
        rtl = ood_tl[cls]["rejection_rate_tpr_ood"] * 100
        lines.append(
            f"| `{cls}` | {n:,} | {rc:.2f} % | {cc:.4f} | {rm:.2f} % | {rtl:.2f} % |"
        )
    lines.append("")

    # Tabla 5: Riesgo battery -> metal
    lines.append(
        "### Tabla 5. Falsa aceptación crítica de pilas (`battery`) clasificadas como `metal`"
    )
    lines.append("")
    lines.append(
        "| Modelo (Semilla) | Umbral τ | `battery` Rechazada | `battery` → `metal` (Conteo / %) |"
    )
    lines.append("| :--- | :---: | :---: | :---: |")
    for model, seed in [
        ("clase", 42),
        ("clase", 123),
        ("clase", 777),
        ("mejorada", 42),
        ("mejorada", 123),
        ("mejorada", 777),
        ("baseline_tl", 42),
    ]:
        r = reports[(model, seed)]
        b = r["ood_blind_evaluation"]["battery"]
        cnt = b["critical_false_accept_as_metal_count"]
        tot = b["count"]
        rate = b["critical_false_accept_as_metal_rate"] * 100
        rej = b["rejection_rate_tpr_ood"] * 100
        lines.append(
            f"| `{model}` (`{seed}`) | {r['tau_calibrated']:.4f} | {rej:.2f} % | {cnt}/{tot} ({rate:.2f} %) |"
        )
    lines.append("")

    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-docs", action="store_true", help="Actualiza docs/tablas-generadas.md"
    )
    args = parser.parse_args()

    reports = load_reports()
    with open("results/dataset_stats.json", encoding="utf-8") as fp:
        stats = json.load(fp)

    md = build_markdown_tables(reports, stats)
    print(md)
    if args.write_docs:
        out = Path("docs/tablas-generadas.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md + "", encoding="utf-8")
        print(f"Tablas exportadas a {out}")


if __name__ == "__main__":
    main()
